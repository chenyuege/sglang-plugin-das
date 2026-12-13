from dataclasses import dataclass

import torch

from .ops import BLOCK, DIM, PAGE


@dataclass
class _Read:
    pages: torch.Tensor
    done: bool = False


class NMZTransport:
    def __init__(self, device, hca, gid, target, first_block, block_count, connect):
        import _msa2_nmz as native

        if native.page_size != PAGE:
            raise ValueError("incompatible MFlashKV page size")
        self.device = torch.device("cuda", device)
        self.limit = native.batch_limit
        self.capacity = block_count
        self.active = None
        self.lane = native.Lane()
        try:
            with torch.cuda.device(self.device):
                self.lane.open(device, hca, gid)
                peer = self.lane.prepare(target, first_block, block_count)
                if connect(peer) is not True:
                    raise ConnectionError("target did not acknowledge peer")
                self.lane.activate()
        except BaseException:
            self.close()
            raise

    def _drain(self):
        if self.active is not None:
            ticket, start = self.active
            self.lane.finish(ticket.pages[start:].data_ptr())
            self.active = None

    def write(self, ids, pages):
        if pages.shape != (len(ids), BLOCK, DIM) or pages.dtype != torch.uint8:
            raise ValueError("expected packed FP8 pages")
        if pages.device != self.device or not pages.is_contiguous():
            raise ValueError("expected contiguous local pages")
        with torch.cuda.device(self.device):
            self._drain()
            torch.cuda.current_stream().synchronize()
            for i in range(0, len(ids), self.limit):
                self.lane.submit(ids[i : i + self.limit], pages[i:].data_ptr())
                self.lane.finish(0)

    def submit(self, ids):
        with torch.cuda.device(self.device):
            pages = torch.empty(
                (len(ids), BLOCK, DIM), device=self.device, dtype=torch.uint8
            )
            ticket = _Read(pages)
            for i in range(0, len(ids), self.limit):
                self._drain()
                self.lane.submit(ids[i : i + self.limit], 0)
                self.active = ticket, i
            return ticket

    def finish(self, ticket, device):
        if ticket.done or device != self.device:
            raise ValueError("invalid MFlashKV ticket")
        with torch.cuda.device(self.device):
            if self.active is not None and self.active[0] is ticket:
                self._drain()
            ticket.done = True
            return ticket.pages

    def close(self):
        with torch.cuda.device(self.device):
            self.lane.close()
            self.active = None
