"""ORCA real spherical harmonics, in its native order and phase, through g.

The angular polynomials integrate to one over the unit sphere. Definitions:
https://www.faccts.de/docs/orca/6.1/manual/contents/utilitiesvisualization/orca_2json.html
No source text is parsed here.
"""
from math import pi, sqrt


def _scale(poly, factor):
    return {power: value * factor for power, value in poly.items() if value}


def _add(*polys):
    result = {}
    for poly in polys:
        for power, value in poly.items():
            result[power] = result.get(power, 0.0) + value
    return {power: value for power, value in result.items() if value}


def _mul(a, b):
    result = {}
    for ap, av in a.items():
        for bp, bv in b.items():
            power = tuple(x + y for x, y in zip(ap, bp))
            result[power] = result.get(power, 0.0) + av * bv
    return {power: value for power, value in result.items() if value}


_x, _y, _z = ({(1, 0, 0): 1.0}, {(0, 1, 0): 1.0}, {(0, 0, 1): 1.0})
_x2, _y2, _z2 = (_mul(v, v) for v in (_x, _y, _z))
_r2 = _add(_x2, _y2, _z2)
_xy, _xz, _yz = _mul(_x, _y), _mul(_x, _z), _mul(_y, _z)
_x2_y2 = _add(_x2, _scale(_y2, -1))
_f3x = _mul(_x, _add(_x2, _scale(_y2, -3)))
_f3y = _mul(_y, _add(_scale(_x2, 3), _scale(_y2, -1)))
_np, _nd, _nf, _ng = sqrt(3 / pi) / 2, sqrt(15 / pi) / 2, sqrt(105 / pi) / 2, 3 * sqrt(35 / pi) / 2

HARMONICS = {
    0: [{(0, 0, 0): 1 / (2 * sqrt(pi))}],
    1: [_scale(p, _np) for p in (_z, _x, _y)],
    2: [
        _scale(_add(_scale(_z2, 3), _scale(_r2, -1)), _nd * sqrt(3) / 6),
        _scale(_xz, _nd), _scale(_yz, _nd), _scale(_x2_y2, _nd / 2), _scale(_xy, _nd),
    ],
    3: [
        _scale(_mul(_z, _add(_scale(_z2, 5), _scale(_r2, -3))), _nf * sqrt(15) / 30),
        _scale(_mul(_x, _add(_scale(_z2, 5), _scale(_r2, -1))), _nf * sqrt(10) / 20),
        _scale(_mul(_y, _add(_scale(_z2, 5), _scale(_r2, -1))), _nf * sqrt(10) / 20),
        _scale(_mul(_x2_y2, _z), _nf / 2), _scale(_mul(_xy, _z), _nf),
        _scale(_f3x, -_nf * sqrt(6) / 12), _scale(_f3y, -_nf * sqrt(6) / 12),
    ],
    4: [
        _scale(_add(_scale(_mul(_z2, _z2), 35), _scale(_mul(_z2, _r2), -30), _scale(_mul(_r2, _r2), 3)), _ng * sqrt(35) / 280),
        _scale(_mul(_xz, _add(_scale(_z2, 7), _scale(_r2, -3))), _ng * sqrt(14) / 28),
        _scale(_mul(_yz, _add(_scale(_z2, 7), _scale(_r2, -3))), _ng * sqrt(14) / 28),
        _scale(_mul(_x2_y2, _add(_scale(_z2, 7), _scale(_r2, -1))), _ng * sqrt(7) / 28),
        _scale(_mul(_xy, _add(_scale(_z2, 7), _scale(_r2, -1))), _ng * sqrt(7) / 14),
        _scale(_mul(_f3x, _z), -_ng * sqrt(2) / 4),
        _scale(_mul(_f3y, _z), -_ng * sqrt(2) / 4),
        _scale(_add(_mul(_x2, _x2), _scale(_mul(_x2, _y2), -6), _mul(_y2, _y2)), -_ng / 8),
        _scale(_mul(_xy, _x2_y2), -_ng / 2),
    ],
}
