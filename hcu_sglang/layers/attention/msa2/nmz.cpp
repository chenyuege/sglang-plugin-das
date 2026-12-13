#include <mflashkv/nmz.hpp>
#include <hip/hip_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace io = mflashkv::nmz;
using namespace mflashkv;

static void check(int rc, const char* name) {
    if (rc) throw std::runtime_error(std::string(name) + ": " + std::strerror(-rc));
}

static void hip_check(hipError_t rc) {
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

class Lane {
    enum class Phase { Empty, Open, Prepared, Ready, InFlight, Failed, Closed };
    Phase phase = Phase::Empty;
    io::IoContext* ctx = nullptr;
    io::IoBuffer buffer;
    io::IoLink link;
    hipStream_t stream = nullptr;
    uint8_t* data = nullptr;
    static constexpr uint32_t limit = io::kQueueDepth;
    struct Metadata {
        IoRequest items[limit];
        IoStatus status[limit];
        uint32_t count;
        IoBatch batch;
    };
    Metadata host{};
    Metadata* gpu = nullptr;
    uint64_t capacity = 0;
    bool writing = false;
    io::LinkStatistics statistics{};
    uint64_t reclaimed = 0;

    void require(Phase expected) {
        if (phase != expected) throw std::logic_error("invalid MFlashKV lane state");
    }

public:
    Lane() = default;
    Lane(const Lane&) = delete;
    ~Lane() {
        try {
            close();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "MFlashKV teardown failed: %s\n", e.what());
        }
    }

    void open(int device, const std::string& hca, int gid) {
        require(Phase::Empty);
        phase = Phase::Failed;
        io::ContextOptions options;
        options.gpu = device;
        options.hca = hca.c_str();
        options.gid_index = gid;
        check(io::create_context(options, &ctx), "create_context");
        hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        hip_check(hipMalloc(reinterpret_cast<void**>(&gpu), sizeof(Metadata)));
        hip_check(hipMalloc(reinterpret_cast<void**>(&data), limit * kBlockBytes));
        check(io::register_buffer(ctx, data, limit * kBlockBytes, &buffer), "register_buffer");
        phase = Phase::Open;
    }

    py::bytes prepare(const std::string& target, uint64_t first, uint64_t count) {
        require(Phase::Open);
        io::LinkOptions options;
        if (!count || target.size() != sizeof(options.endpoint))
            throw std::invalid_argument("invalid target or empty reserved range");
        std::memcpy(&options.endpoint, target.data(), target.size());
        options.first_block = first;
        options.block_count = capacity = count;
        mflashkv_endpoint peer{};
        phase = Phase::Failed;
        check(io::prepare_link(ctx, options, &link, &peer), "prepare_link");
        phase = Phase::Prepared;
        return py::bytes(reinterpret_cast<char*>(&peer), sizeof(peer));
    }

    void activate() {
        require(Phase::Prepared);
        phase = Phase::Failed;
        check(io::activate_link(&link), "activate_link");
        phase = Phase::Ready;
    }

    void submit(const std::vector<uint64_t>& ids, uintptr_t source) {
        require(Phase::Ready);
        if (ids.empty() || ids.size() > limit)
            throw std::invalid_argument("invalid batch size");
        host.count = ids.size();
        for (uint32_t i = 0; i < host.count; ++i) {
            if (ids[i] >= capacity) throw std::out_of_range("page outside reserved range");
            host.items[i] = {ids[i], data + i * kBlockBytes, buffer.view.lkey};
            host.status[i] = {};
        }
        host.batch = {link.device, {gpu->items, &gpu->count, limit}, gpu->status};
        phase = Phase::Failed;
        writing = source != 0;
        if (writing) {
            hip_check(hipMemcpyAsync(data, reinterpret_cast<void*>(source),
                                     host.count * kBlockBytes, hipMemcpyDeviceToDevice, stream));
            hip_check(hipStreamSynchronize(stream));
        }
        hip_check(hipMemcpyAsync(gpu, &host, sizeof(host), hipMemcpyHostToDevice, stream));
        auto op = writing ? Operation::Write : Operation::Read;
        check(io::submit_batches(&gpu->batch, 1, stream, op), "submit_batches");
        phase = Phase::InFlight;
    }

    void finish(uintptr_t dest) {
        require(Phase::InFlight);
        if (writing != (dest == 0)) throw std::invalid_argument("invalid destination");
        phase = Phase::Failed;
        check(io::finish_batches(&gpu->batch, 1, stream), "finish_batches");
        io::DeviceLink completion{};
        hip_check(hipMemcpyAsync(host.status, gpu->status, host.count * sizeof(IoStatus),
                                 hipMemcpyDeviceToHost, stream));
        hip_check(hipMemcpyAsync(&completion, link.device, sizeof(completion),
                                 hipMemcpyDeviceToHost, stream));
        hip_check(hipStreamSynchronize(stream));
        statistics = completion.statistics;
        reclaimed = completion.state.nic.sq_reclaim_index;
        if (completion.state.fault) {
            auto& state = completion.state;
            auto& stats = completion.statistics;
            nvme::Completion first{};
            hip_check(hipMemcpy(&first, link.local.storage->nvme_cq_snapshot,
                                sizeof(first), hipMemcpyDeviceToHost));
            throw std::runtime_error("MFlashKV link fault: CQ reads=" +
                std::to_string(stats.cq_reads) + " RDMA ops=" + std::to_string(stats.rdma_ops) +
                " reclaim=" + std::to_string(state.nic.sq_reclaim_index) +
                " pending=" + std::to_string(state.nic.sq_pending_blocks) +
                " cqe=" + std::to_string(first.sq_head) + "/" + std::to_string(first.sq_id) +
                "/" + std::to_string(first.cid) + "/" + std::to_string(first.status));
        }
        for (uint32_t i = 0; i < host.count; ++i) {
            const auto& result = host.status[i];
            if (result.code != IoCode::Success)
                throw std::runtime_error("MFlashKV request " + std::to_string(i) +
                    " code=" + std::to_string(static_cast<unsigned>(result.code)) +
                    " SCT=" + std::to_string(result.nvme_sct) +
                    " SC=" + std::to_string(result.nvme_sc));
        }
        if (dest) {
            hip_check(hipMemcpyAsync(reinterpret_cast<void*>(dest), data,
                                     host.count * kBlockBytes, hipMemcpyDeviceToDevice, stream));
            hip_check(hipStreamSynchronize(stream));
        }
        phase = Phase::Ready;
    }

    py::dict counters() const {
        py::dict out;
        out["requests"] = statistics.nvme_submitted;
        out["batches"] = statistics.batches;
        out["rdma_ops"] = statistics.rdma_ops;
        out["retired_wqebb"] = reclaimed;
        out["cq_reads"] = statistics.cq_reads;
        out["failures"] = statistics.failures;
        return out;
    }

    void close() {
        if (ctx) check(io::close_context(&ctx), "close_context");
        if (stream) {
            hip_check(hipStreamDestroy(stream));
            stream = nullptr;
        }
        if (gpu) {
            hip_check(hipFree(gpu));
            gpu = nullptr;
        }
        if (data) {
            hip_check(hipFree(data));
            data = nullptr;
        }
        phase = Phase::Closed;
    }
};

PYBIND11_MODULE(_msa2_nmz, m) {
    m.attr("batch_limit") = io::kQueueDepth;
    m.attr("page_size") = kBlockBytes;
    py::class_<Lane>(m, "Lane")
        .def(py::init<>())
        .def("open", &Lane::open)
        .def("prepare", &Lane::prepare)
        .def("activate", &Lane::activate)
        .def("submit", &Lane::submit)
        .def("finish", &Lane::finish)
        .def("counters", &Lane::counters)
        .def("close", &Lane::close);
}
