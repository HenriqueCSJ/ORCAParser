"""Compiled bounded numerical kernels; float64, no fast-math or AO cutoffs."""
import math
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def accumulate_density(orbitals, occupations, sums, corrections):
    """Neumaier summation of signed orbital populations across spin channels."""
    for point in range(len(orbitals)):
        total, correction = sums[point], corrections[point]
        for orbital in range(len(occupations)):
            value = occupations[orbital] * orbitals[point, orbital] * orbitals[point, orbital]
            updated = total + value
            if abs(total) >= abs(value):
                correction += (total - updated) + value
            else:
                correction += (value - updated) + total
            total = updated
        sums[point], corrections[point] = total, correction


@njit(cache=True, nogil=True)
def overlap_shell_rows(first, last, centers, angular, primitive_starts, exponents, radial,
                       ao_starts, term_counts, powers, factors, output):
    """Analytical Gaussian overlaps via Cartesian moment recurrence."""
    for sa in range(first, last):
        for sb in range(sa + 1):
            distance2 = 0.0
            for axis in range(3):
                distance2 += (centers[sa, axis] - centers[sb, axis]) ** 2
            if distance2 == 0.0:
                if angular[sa] != angular[sb]:
                    continue
                value = 0.0
                ell = angular[sa]
                for ia in range(primitive_starts[sa], primitive_starts[sa + 1]):
                    for ib in range(primitive_starts[sb], primitive_starts[sb + 1]):
                        value += radial[ia] * radial[ib] * math.gamma(ell + 1.5) / (2 * (exponents[ia] + exponents[ib]) ** (ell + 1.5))
                for component in range(2 * ell + 1):
                    a, b = ao_starts[sa] + component, ao_starts[sb] + component
                    output[a, b] = output[b, a] = value
                continue
            for ia in range(primitive_starts[sa], primitive_starts[sa + 1]):
                for ib in range(primitive_starts[sb], primitive_starts[sb + 1]):
                    alpha, beta = exponents[ia], exponents[ib]
                    p = alpha + beta
                    prefactor = radial[ia] * radial[ib] * math.exp(-alpha * beta / p * distance2)
                    moments = np.zeros((3, 5, 5), dtype=np.float64)
                    for axis in range(3):
                        pa = beta / p * (centers[sb, axis] - centers[sa, axis])
                        pb = -alpha / p * (centers[sb, axis] - centers[sa, axis])
                        moments[axis, 0, 0] = math.sqrt(math.pi / p)
                        for j in range(1, angular[sb] + 1):
                            moments[axis, 0, j] = pb * moments[axis, 0, j - 1]
                            if j > 1:
                                moments[axis, 0, j] += (j - 1) / (2 * p) * moments[axis, 0, j - 2]
                        for i in range(1, angular[sa] + 1):
                            for j in range(angular[sb] + 1):
                                value = pa * moments[axis, i - 1, j]
                                if i > 1:
                                    value += (i - 1) / (2 * p) * moments[axis, i - 2, j]
                                if j > 0:
                                    value += j / (2 * p) * moments[axis, i - 1, j - 1]
                                moments[axis, i, j] = value
                    for a in range(ao_starts[sa], ao_starts[sa + 1]):
                        for b in range(ao_starts[sb], ao_starts[sb + 1]):
                            value = 0.0
                            for ta in range(term_counts[a]):
                                for tb in range(term_counts[b]):
                                    term = factors[a, ta] * factors[b, tb]
                                    for axis in range(3):
                                        term *= moments[axis, powers[a, ta, axis], powers[b, tb, axis]]
                                    value += term
                            output[a, b] += prefactor * value
            for a in range(ao_starts[sa], ao_starts[sa + 1]):
                for b in range(ao_starts[sb], ao_starts[sb + 1]):
                    output[b, a] = output[a, b]


@njit(cache=True, nogil=True)
def evaluate_aos(points_bohr, centers, primitive_starts, exponents, radial,
                 ao_starts, term_counts, powers, factors):
    values = np.empty((len(points_bohr), ao_starts[-1]), dtype=np.float64)
    for point in range(len(points_bohr)):
        for shell in range(len(centers)):
            x = points_bohr[point, 0] - centers[shell, 0]
            y = points_bohr[point, 1] - centers[shell, 1]
            z = points_bohr[point, 2] - centers[shell, 2]
            r2 = x * x + y * y + z * z
            contraction = 0.0
            for primitive in range(primitive_starts[shell], primitive_starts[shell + 1]):
                contraction += radial[primitive] * math.exp(-exponents[primitive] * r2)
            for ao in range(ao_starts[shell], ao_starts[shell + 1]):
                angular = 0.0
                for term in range(term_counts[ao]):
                    angular += factors[ao, term] * x ** powers[ao, term, 0] * y ** powers[ao, term, 1] * z ** powers[ao, term, 2]
                values[point, ao] = angular * contraction
    return values
