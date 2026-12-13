import os
import tempfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import torch

from .ops import BLOCK, DIM, PAGE, pack


class FileTransport:
    def __init__(self, directory):
        with ExitStack() as stack:
            self.file = stack.enter_context(tempfile.TemporaryFile(dir=directory))
            self.worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            self._resources = stack.pop_all()

    def write(self, ids, pages):
        data = pages.contiguous().cpu().numpy()
        for offset, page in zip(ids, data, strict=True):
            if os.pwrite(self.file.fileno(), page, offset * PAGE) != PAGE:
                raise OSError("short page write")
        os.fdatasync(self.file.fileno())

    def submit(self, ids):
        return self.worker.submit(self._read, ids)

    def _read(self, ids):
        data = bytearray()
        for offset in ids:
            chunk = os.pread(self.file.fileno(), PAGE, offset * PAGE)
            if len(chunk) != PAGE:
                raise OSError("short page read")
            data.extend(chunk)
        return data

    def finish(self, ticket, device):
        result = torch.frombuffer(ticket.result(), dtype=torch.uint8)
        return result.view(-1, BLOCK, DIM).to(device)

    def close(self):
        self._resources.close()


class PagePool:
    def __init__(self, transport, capacity):
        if capacity <= 0 or capacity > getattr(transport, "capacity", capacity):
            raise ValueError("invalid page pool capacity")
        self.transport = transport
        self.capacity = capacity
        self.next_id = 0
        self.free = []
        self.stats = Counter()

    def write(self, pages):
        if len(pages) > len(self.free) + self.capacity - self.next_id:
            raise MemoryError("MSA2 page capacity exceeded")
        reuse = min(len(pages), len(self.free))
        ids = [self.free.pop() for _ in range(reuse)]
        new = len(pages) - reuse
        ids.extend(range(self.next_id, self.next_id + new))
        self.next_id += new
        try:
            self.transport.write(ids, pages)
        except Exception:
            self.free.extend(ids)
            raise
        self.stats["written"] += len(ids)
        return ids


class LayerPages:
    def __init__(self, config, pool):
        self.config = config
        self.pool = pool
        self.offsets = []
        self.hot = OrderedDict()
        self.tail = None
        self.pending = None

    def prefetch(self, selected):
        if self.pending is not None:
            raise RuntimeError("unfinished prefetch")
        history = set(selected.flatten().tolist())
        history = sorted(b for b in history if 0 <= b < len(self.offsets))
        hits = {b: self.hot[b] for b in history if b in self.hot}
        missing = [b for b in history if b not in hits]
        self.pool.stats.update(hits=len(hits), misses=len(missing))
        ticket = None
        if missing:
            ticket = self.pool.transport.submit([self.offsets[b] for b in missing])
            self.pool.stats["submitted"] += 1
        self.pending = hits, missing, ticket

    def _finish(self, device):
        pages, missing, ticket = self.pending
        self.pending = None
        if missing:
            reads = self.pool.transport.finish(ticket, device)
            self.pool.stats["finished"] += 1
            pages.update(zip(missing, reads, strict=True))
        return pages

    def consume(self, k, selected):
        pages = self._finish(k.device)
        fresh = pack(k)
        if self.tail is not None:
            fresh = torch.cat((self.tail, fresh))
        sealed = len(fresh) // BLOCK
        start = len(self.offsets)
        if sealed:
            full = fresh[: sealed * BLOCK].view(-1, BLOCK, DIM)
            self.offsets.extend(self.pool.write(full))
            pages.update(enumerate(full, start))
        self.tail = None
        if len(fresh) % BLOCK:
            self.tail = fresh[sealed * BLOCK :].clone()
            pages[start + sealed] = torch.nn.functional.pad(
                self.tail, (0, 0, 0, BLOCK - len(self.tail))
            )
        self._warm(pages, selected, start)
        ids = sorted(pages)
        return torch.stack([pages[i] for i in ids]), selected.new_tensor(ids)

    def _warm(self, pages, selected, start):
        newest = len(self.offsets) - 1
        pinned = {0, *range(max(0, newest - self.config.local + 1), newest + 1)}
        priority = [b for b in selected[-1].tolist() if b >= 0]
        candidates = self.hot.copy()
        for b in [*range(start, newest + 1), *reversed(priority)]:
            if b > newest:
                continue
            candidates[b] = pages[b]
            candidates.move_to_end(b)
        excess = len(candidates) - self.config.hot
        for b in list(candidates):
            if excess <= 0:
                break
            if b not in pinned:
                del candidates[b]
                excess -= 1
        self.pool.stats["evicted"] += len(self.hot.keys() - candidates.keys())
        self.hot = OrderedDict(
            (b, self.hot[b] if b in self.hot else page.clone())
            for b, page in candidates.items()
        )

    def release(self, device):
        try:
            if self.pending is not None:
                self._finish(device)
        finally:
            self.pool.free.extend(self.offsets)
            self.offsets.clear()
            self.hot.clear()
            self.tail = None
