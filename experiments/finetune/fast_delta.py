"""The Gated DeltaNet rule's triangular solve without torch.linalg.solve_triangular, which is slow on ROCm. import fast_delta; fast_delta.install().

The rule solves one 64 x 64 unit lower triangular system per chunk, twice. Here it is inverted once by 2 x 2 blocks, all blocks of a level in one
matmul, so 6 levels. Forward substitution, not powers of the matrix: real entries are near 1, where a power series cancels terms up to 1e18.
"""
import torch

_solve = torch.linalg.solve_triangular
_last = (None, None)


def unit_lower_inverse(a):
    n = a.shape[-1]
    if n == 1:
        return torch.ones_like(a)
    h = n // 2
    top, low = unit_lower_inverse(torch.stack([a[..., :h, :h], a[..., h:, h:]]))
    off = -(low @ a[..., h:, :h] @ top)
    return torch.cat([torch.cat([top, torch.zeros_like(off)], -1), torch.cat([off, low], -1)], -2)


def solve(a, b, *, upper, left=True, unitriangular=False, out=None):
    global _last
    n = a.shape[-1]
    if upper or not left or not unitriangular or out is not None or n & (n - 1):
        return _solve(a, b, upper=upper, left=left, unitriangular=unitriangular, out=out)
    if _last[0] is not a:   # the rule solves against the same matrix twice in a row
        _last = (a, unit_lower_inverse(a))
    return _last[1] @ b


def install():
    torch.linalg.solve_triangular = solve


def uninstall():
    global _last
    torch.linalg.solve_triangular = _solve
    _last = (None, None)
