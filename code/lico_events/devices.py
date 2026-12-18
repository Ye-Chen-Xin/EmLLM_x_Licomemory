"""Small deterministic device checks. A passing probe cannot guarantee future transfers."""

import torch


def mismatches(i, j):
    bad = 0
    for n in (8192, 65536, 65537):
        cpu = torch.arange(n, dtype=torch.int64) * (1009 + i) + j + 17
        src = cpu.to(f"cuda:{i}")
        dst = src.to(f"cuda:{j}")
        bad += int((dst.cpu() != cpu).sum())
    return bad
