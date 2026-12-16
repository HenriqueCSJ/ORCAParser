"""Evaluate real solid harmonics through g functions in the ORCA AO convention."""

import numpy as np
from math import sqrt


def solid(x, y, z):
    """Real Racah solid harmonics as 0,+1,-1,+2,-2,..., with ORCA phases."""
    xx, yy, zz = x * x, y * y, z * z
    r2 = xx + yy + zz
    c2, s2 = xx - yy, 2 * x * y
    c3, s3 = x * (xx - 3 * yy), y * (3 * xx - yy)
    c4, s4 = c2 * c2 - s2 * s2, 2 * c2 * s2
    return (
        (np.ones_like(x),),
        (z, x, y),
        ((3 * zz - r2) * 0.5, sqrt(3) * x * z, sqrt(3) * y * z, sqrt(3) / 2 * c2, sqrt(3) / 2 * s2),
        (
            z * (5 * zz - 3 * r2) * 0.5,
            sqrt(6) / 4 * x * (5 * zz - r2),
            sqrt(6) / 4 * y * (5 * zz - r2),
            sqrt(15) / 2 * z * c2,
            sqrt(15) / 2 * z * s2,
            -sqrt(10) / 4 * c3,
            -sqrt(10) / 4 * s3,
        ),
        (
            (35 * zz * zz - 30 * zz * r2 + 3 * r2 * r2) / 8,
            sqrt(10) / 4 * x * z * (7 * zz - 3 * r2),
            sqrt(10) / 4 * y * z * (7 * zz - 3 * r2),
            sqrt(5) / 4 * (7 * zz - r2) * c2,
            sqrt(5) / 4 * (7 * zz - r2) * s2,
            -sqrt(70) / 4 * z * c3,
            -sqrt(70) / 4 * z * s3,
            -sqrt(35) / 8 * c4,
            -sqrt(35) / 8 * s4,
        ),
    )
