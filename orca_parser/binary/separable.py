"""Evaluate solid Gaussian orbitals using a separable Cartesian expansion."""

from collections import defaultdict
from functools import lru_cache
from numbers import Real
import numpy as np
from .harmonics import solid
from .gbw import require


class _Poly(dict):
    """Tiny polynomial algebra used once to expand the same harmonics as the reader."""

    def __add__(self, other):
        terms = _Poly(self)
        for powers, value in other.items():
            terms[powers] = terms.get(powers, 0.0) + value
        return terms

    def __sub__(self, other):
        return self + other * -1.0

    def __mul__(self, other):
        if isinstance(other, Real):
            return _Poly({key: value * other for key, value in self.items()})
        result = defaultdict(float)
        for i, u in self.items():
            for j, v in other.items():
                result[tuple(a + b for a, b in zip(i, j))] += u * v
        return _Poly(result)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        return self * (1.0 / scalar)


@lru_cache(maxsize=1)
def cartesian():
    """Per l, return exponents of x,y,z and matrix [monomial, real harmonic]."""
    x, y, z = (_Poly({key: 1.0}) for key in [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    # solid() creates ones_like for s. Supply its polynomial explicitly.
    result = [(np.zeros((1, 3), dtype=int), np.ones((1, 1)))]
    for angular in solid(x, y, z)[1:]:
        keys = sorted(set().union(*angular))
        matrix = np.array([[term.get(key, 0.0) for term in angular] for key in keys])
        result.append((np.asarray(keys), matrix))
    return tuple(result)


def validate(g, ids, axes, channel):
    """Check distinct zero-based MO indices, channel and three finite axes in bohr."""
    require(len(set(ids)) == len(ids) > 0 and min(ids) >= 0 and max(ids) < g.n, "bad MO indices")
    require(0 <= channel < len(g.C), "bad spin channel")
    if getattr(g, "kind", None) == "nto":
        g.columns(ids, channel, nonzero=True)
    require(
        len(axes) == 3 and all(np.ndim(v) == 1 and len(v) > 0 and np.isfinite(v).all() for v in axes),
        "expected three finite coordinate axes",
    )


def factors(g, ids, axes, channel):
    """Each primitive × Cartesian monomial is a product X(x) Y(y) Z(z) C[mo]."""
    expansions = cartesian()
    count = sum(len(sh.exp) * len(expansions[sh.l][0]) for sh in g.shells)
    weights = np.empty((count, len(ids)))
    exponents = np.empty(count)
    atoms = np.empty(count, dtype=int)
    powers = np.empty((count, 3), dtype=int)
    coeff = np.ascontiguousarray(g.C[channel][:, ids])
    start = 0
    for sh in g.shells:
        deg, transform = expansions[sh.l]
        first = sh.first
        coef = transform @ coeff[first : first + 2 * sh.l + 1]
        stop = start + len(sh.exp) * len(deg)
        block = slice(start, stop)
        weights[block].reshape(len(sh.exp), len(deg), len(ids))[:] = (sh.coef * sh.scale)[
            :, None, None
        ] * coef[None, :, :]
        powers[block].reshape(-1, len(deg), 3)[:] = deg
        exponents[block].reshape(-1, len(deg))[:] = sh.exp[:, None]
        atoms[block] = sh.atom
        start = stop
    # Never screen small amplitudes. Only remove terms with identically zero weight.
    pick = np.any(weights != 0.0, axis=1)
    weights, exponents, atoms, powers = weights[pick], exponents[pick], atoms[pick], powers[pick]
    fact = []
    for k, axis in enumerate(axes):
        delta = np.asarray(axis, dtype=np.float64)[None, :] - g.xyz[atoms, k, None]
        gauss = np.exp(-exponents[:, None] * np.square(delta))
        for power in range(1, 5):
            idx = powers[:, k] == power
            gauss[idx] *= delta[idx] ** power
        fact.append(gauss)
    return (*fact, weights)


def slabs(g, ids, axes, channel=0):
    """Yield (slice, float64 MO values). Temporary arrays span a few x planes."""
    nx, ny, nz = map(len, axes)
    nm = len(ids)
    x, y, z, w = factors(g, ids, axes, channel)
    # Put the contraction index last in the left operand and first in the right.
    rank = len(w)
    right = (z[:, :, None] * w[:, None, :]).reshape(rank, nz * nm)
    x, y = np.ascontiguousarray(x.T), np.ascontiguousarray(y.T)
    size = max(1, min(nx, 16_000_000 // (8 * ny * (rank + nz * nm))))
    for start in range(0, nx, size):
        sl = slice(start, min(start + size, nx))
        n = sl.stop - start
        left = (x[sl, None, :] * y[None, :, :]).reshape(n * ny, rank)
        values = (left @ right).reshape(n, ny, nz, nm)
        require(np.isfinite(values).all(), "non-finite grid")
        yield sl, values
