"""Evaluate upstream native search on contiguous 2-D communities, preserving FP32 reductions."""

from contextlib import contextmanager
from unittest.mock import patch

import torch


def adjacent(A, first, last, metric):
    # The official function indexes with Python lists of consecutive integers. Slicing then
    # copying yields the same row-major tensors for torch's sums without complement scans.
    first, last = int(first), int(last)
    assert A.ndim == 2 and A.dtype == torch.float32 and 0 <= first <= last <= len(A)
    mod = metric == "modularity"
    cond = metric == "conductance"
    assert mod or cond or metric == "intra_inter_sim"
    if mod:
        m = A.sum(dim=(-2, -1)) / 2
        expected = torch.einsum("i,j->ij", A.sum(dim=-2), A.sum(dim=-1)) / (2 * m)
        residual = (A - expected).contiguous()
    elif cond:
        total = A.sum(dim=(-2, -1))
    values = torch.empty(last - first, dtype=A.dtype)
    for i in range(first, last):
        if mod:
            left = residual[:i, :i].contiguous().sum(dim=(-2, -1))
            right = residual[i:, i:].contiguous().sum(dim=(-2, -1))
            value = (left + right) / (4 * m)
        else:
            ll, lr, rr, rl = (
                A[:i, :i].contiguous(),
                A[:i, i:].contiguous(),
                A[i:, i:].contiguous(),
                A[i:, :i].contiguous(),
            )
            if cond:
                volume = torch.stack([ll.sum(dim=(-2, -1)), rr.sum(dim=(-2, -1))])
                denom = torch.minimum(volume, total - volume)
                denom[denom == 0] = 1e-15
                value = (torch.stack([lr.sum(dim=(-2, -1)), rl.sum(dim=(-2, -1))]) / denom).min()
            else:
                left = ll.mean(dim=(-2, -1)) / lr.mean(dim=(-2, -1))
                right = rr.mean(dim=(-2, -1)) / rl.mean(dim=(-2, -1))
                value = torch.stack([left, right]).mean(dim=0)
        values[i - first] = value
    return values


@contextmanager
def contiguous_scoring(segment):
    """Only replace the inner CPU loop. Graph construction and the search remain native."""
    original = segment.refine

    def refine(lib, keys, points, offset, metric, minimum):
        def calc(A, first, last, sim_func):
            return adjacent(A, first, last, metric)

        with patch.object(lib, "calc_adjacent_similarity_with_offset", calc):
            return original(lib, keys, points, offset, metric, minimum)

    with patch.object(segment, "refine", refine):
        yield
