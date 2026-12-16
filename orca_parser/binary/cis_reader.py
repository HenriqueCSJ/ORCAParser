"""Read the ORCA restricted singlet .cis profile observed for real TDA vectors.

Only one normalized vector per state is supported. Do not interpret this
layout as an unrestricted, complex or paired full-response calculation.
State numbers match ORCA's printed STATE labels. Orbital numbers are zero-based.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np
from .orca_io import stable_open, atomic_output, ChangedInput

_HEADER = struct.Struct("<9i")
# Last eight bytes are opaque and varied between observed files.
_RECORD = struct.Struct("<6id8x")
_PROFILE = "restricted-singlet-single-vector"
_MAX_STATES = 100_000
_MAX_VALUES = 32_000_000  # one vector, 256 MB plus bounded scan scratch
_MAX_TEXT = 32 << 20  # one printed final section


def _read(f, n):
    data = f.read(n)
    if len(data) != n:
        raise ChangedInput("short read in CIS binary")
    return data


@dataclass(frozen=True)
class State:
    """One-based singlet label, excitation energy in hartree and vector byte offset."""
    number: int
    energy_Eh: float
    offset: int


@dataclass(frozen=True)
class CISIndex:
    """Immutable index of a restricted singlet TDA file.

    The occupied and virtual orbital windows use zero-based inclusive
    endpoints. The index keeps no open descriptor. Each ``state`` request
    independently checks file identity and reads a single vector.
    """

    source: Path
    stamp: tuple
    occupied: tuple[int, int]
    virtual: tuple[int, int]
    states: tuple[State, ...]

    @property
    def shape(self):
        """Return (occupied count, virtual count) for one amplitude matrix."""
        return (self.occupied[1] - self.occupied[0] + 1, self.virtual[1] - self.virtual[0] + 1)

    def _entry(self, number, mult):
        if mult != 1 or not 1 <= number <= len(self.states):
            raise ValueError("unknown CIS state or multiplicity")
        return self.states[number - 1]

    def state(self, number, mult=1):
        """Return read-only float64 amplitudes [occupied, virtual] for one state.

        Use a one-based state number and ``mult=1``. Invalid labels, nonfinite
        coefficients or a squared norm differing from one by more than 1e-6
        raise ValueError. A detected file replacement raises ChangedInput.
        """
        entry = self._entry(number, mult)
        with stable_open(self.source, self.stamp) as (f, _, _):
            return _vector(f, self, entry)[0]


def _index(f, path, stamp):
    if stamp[2] < _HEADER.size:
        raise ValueError("short CIS header")
    count, lo, hi, va, vb, *beta = _HEADER.unpack(_read(f, _HEADER.size))
    if beta != [-1] * 4:
        raise ValueError("only restricted CIS orbital windows are supported")
    if not (1 <= count <= _MAX_STATES and 0 <= lo <= hi < va <= vb):
        raise ValueError("invalid CIS orbital window or state count")
    n = (hi - lo + 1) * (vb - va + 1)
    stride = _RECORD.size + 8 * n
    if n > _MAX_VALUES or count > n or _HEADER.size + count * stride != stamp[2]:
        raise ValueError("unsupported CIS dimensions, size or truncation")
    states = []
    for j in range(count):
        start = _HEADER.size + j * stride
        f.seek(start)
        fields = _RECORD.unpack(_read(f, _RECORD.size))
        if fields[:6] != (n, 0, 1, 0, j, 0):
            raise ValueError(f"unsupported CIS record {j}: expected one ordered singlet vector")
        if not math.isfinite(fields[6]):
            raise ValueError(f"non-finite excitation energy at state {j + 1}")
        states.append(State(j + 1, fields[6], start + _RECORD.size))
    return CISIndex(path, stamp, (lo, hi), (va, vb), tuple(states))


def read_cis(path):
    """Validate state headers and return a CISIndex without loading vectors.

    Only the real restricted singlet TDA profile with one vector per state
    is supported. Unknown layouts and inconsistent file sizes raise ValueError.
    Use ``index.state(1)`` for the first vector or ``inspect_cis`` to check all.
    """
    path = Path(path).absolute()
    with stable_open(path) as (f, stamp, _):
        return _index(f, path, stamp)


def _vector(f, idx, entry):
    f.seek(entry.offset)
    v = np.frombuffer(_read(f, 8 * math.prod(idx.shape)), dtype="<f8")
    norm = 0.0
    peak, which = -1.0, 0
    for pos in range(0, v.size, 131072):
        block = v[pos : pos + 131072]
        ab = np.abs(block)
        k = int(ab.argmax())
        value = float(ab[k])
        if not math.isfinite(value) or value > 1.000001:
            raise ValueError(f"invalid CIS amplitude at state {entry.number}")
        norm += float(np.einsum("i,i->", block, block))
        if value > peak:
            peak, which = value, pos + k
    if abs(norm - 1.0) > 1.0e-6:
        raise ValueError(f"unsupported CIS vector norm at state {entry.number}: {norm}")
    i, a = divmod(which, idx.shape[1])
    stats = dict(
        norm2=norm,
        dominant_occupied=idx.occupied[0] + i,
        dominant_virtual=idx.virtual[0] + a,
        coefficient=float(v[which]),
        weight=peak * peak,
    )
    return v.reshape(idx.shape), stats


_TITLE = b"TD-DFT/TDA EXCITED STATES (SINGLETS)"
_STATE = re.compile(rb"STATE\s+(\d+):\s+E=\s*([-+]?\d+\.\d{6})\s+au\b.*\bMult\s+1$")
_PAIR = re.compile(rb"(\d+)a\s*->\s*(\d+)a\s*:\s*(\d+\.\d{6})\s+\(c=\s*([-+]?\d+\.\d{8})\)")
_THRESHOLD = re.compile(rb"if larger than\s+(\d+\.\d+[Ee][+-]?\d+)$")


def _reference(f, size, nstates):
    # Optimization outputs often contain dozens of earlier sections.
    end = size
    while end > 0:
        begin = max(0, end - (1 << 20))
        f.seek(begin)
        part = _read(f, end - begin)
        hit = part.rfind(_TITLE)
        if hit >= 0:
            f.seek(begin + hit + len(_TITLE))
            break
        if begin == 0:
            raise ValueError("missing restricted TD-DFT/TDA singlet output section")
        end = begin + len(_TITLE) - 1
    rows = []
    limit = f.tell() + _MAX_TEXT
    threshold = None
    while f.tell() < limit:
        raw = f.readline(8193)
        if not raw:
            break
        if len(raw) > 8192:
            raise ValueError("oversized CIS reference line")
        line = raw.strip()
        if not line:
            continue
        match = _STATE.fullmatch(line)
        if match:
            if int(match[1]) != len(rows) + 1 or len(rows) >= nstates:
                raise ValueError("CIS reference state sequence mismatch")
            rows.append((float(match[2]), {}))
            continue
        if line.startswith(b"STATE "):
            raise ValueError("unsupported CIS state line")
        if not rows:
            printed = _THRESHOLD.search(line)
            if printed:
                threshold = float(printed[1])
            continue
        pair = _PAIR.fullmatch(line)
        if pair:
            index = (int(pair[1]), int(pair[2]))
            if index in rows[-1][1]:
                raise ValueError("duplicate CIS transition")
            rows[-1][1][index] = (float(pair[3]), float(pair[4]))
            continue
        if b"->" in line:
            raise ValueError("unsupported CIS excitation line")
        break
    else:
        raise ValueError("CIS output section exceeds size bound")
    if len(rows) != nstates or threshold is None or not 0 < threshold < 1:
        raise ValueError("CIS reference state count or print threshold mismatch")
    return rows, threshold


def _compare(idx, state, vector, reference):
    rows, threshold = reference
    energy, values = rows[state.number - 1]
    de = abs(state.energy_Eh - energy)
    dc = dw = 0.0
    active = 0
    for (i, a), (weight, coeff) in values.items():
        if not (idx.occupied[0] <= i <= idx.occupied[1] and idx.virtual[0] <= a <= idx.virtual[1]):
            raise ValueError("CIS reference orbitals outside active windows")
        x = float(vector[i - idx.occupied[0], a - idx.virtual[0]])
        dw = max(dw, abs(x * x - weight))
        dc = max(dc, abs(x - coeff))
        active += x * x > threshold + 1.0e-12
        if x * x < threshold - 1.0e-12:
            raise ValueError("CIS reference weight below print threshold")
    flat = vector.reshape(-1)
    expected = sum(
        np.count_nonzero(np.square(flat[j : j + 131072]) > threshold + 1.0e-12)
        for j in range(0, flat.size, 131072)
    )
    if active != expected or de > 5.001e-7 or dw > 5.001e-7 or dc > 5.001e-9:
        raise ValueError(f"CIS reference mismatch at state {state.number}")
    return dict(printed_pairs=len(values), energy_error_Eh=de, max_weight_error=dw, max_coefficient_error=dc)


def inspect_cis(path, check=True, *, state=None, mult=1, reference=None, export=None):
    """Return JSON-compatible CIS metadata for all singlets or one one-based state.

    By default validate normalized vectors one at a time and report their
    dominant transitions. Energies are in hartree and MO indices are zero-based.
    ``reference`` checks the final printed singlet TDA section. ``export`` writes
    one selected state to a new NPZ file. Both require ``check=True``.
    Invalid labels, unsupported profiles or inconsistent references raise ValueError.
    """
    from contextlib import ExitStack

    if mult != 1 or (not check and (reference is not None or export is not None)):
        raise ValueError("only mult=1 supported, reference/export require full vector checks")
    if export is not None and state is None:
        raise ValueError("select one state for NPZ export")
    path = Path(path).absolute()
    with ExitStack() as stack:
        f, stamp, verify = stack.enter_context(stable_open(path))
        idx = _index(f, path, stamp)
        reference_data = None
        if reference is not None:
            ref, info, verify_ref = stack.enter_context(stable_open(reference))
            reference_data = _reference(ref, info[2], len(idx.states))
        selected = idx.states if state is None else (idx._entry(state, mult),)
        summaries = []
        for entry in selected:
            row = dict(state=entry.number, mult=1, energy_Eh=entry.energy_Eh)
            if check:
                vector, stats = _vector(f, idx, entry)
                row.update(stats)
                if reference_data is not None:
                    row["comparison"] = _compare(idx, entry, vector, reference_data)
                if export is not None:

                    def validate():
                        verify()
                        if reference_data is not None:
                            verify_ref()

                    with atomic_output(export, validate=validate) as output:
                        np.savez(
                            output,
                            source=str(path),
                            profile=_PROFILE,
                            occupied=idx.occupied,
                            virtual=idx.virtual,
                            state=entry.number,
                            mult=1,
                            energy_Eh=entry.energy_Eh,
                            coefficients=vector,
                        )
                del vector
            summaries.append(row)
        result = dict(
            source=str(path),
            kind="cis",
            profile=_PROFILE,
            nstates=len(idx.states),
            occupied=list(idx.occupied),
            virtual=list(idx.virtual),
            multiplicities=[1],
            states=summaries,
            full_coefficient_scan=bool(check and len(selected) == len(idx.states)),
        )
        if reference is not None:
            result["reference"] = str(Path(reference).absolute())
        return result


def main():
    """Print CIS metadata as JSON and optionally export a single transition vector."""
    p = argparse.ArgumentParser(
        prog="python -m orca_parser.binary.cis_reader",
        description="Inspect restricted singlet TDA data with one real normalized vector per state.\n"
        "JSON reports use ORCA state labels, zero-based orbital indices and energies in hartree.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example\n  %(prog)s run.cis --state 1 --reference run.out --export state1.npz",
    )
    p.add_argument("path", type=Path, help="Saved .cis file from the calculation.")
    p.add_argument("--state", type=int, help="Select a one-based ORCA STATE number (default all).")
    p.add_argument(
        "--mult", type=int, default=1, help="Spin multiplicity. This profile accepts only 1 (singlet)."
    )
    p.add_argument(
        "--headers-only",
        action="store_true",
        help="Skip coefficient and normalization checks. Excludes --reference and --export.",
    )
    p.add_argument(
        "--reference",
        type=Path,
        help="Compare vectors and energies with the last singlet TDA section in this .out.",
    )
    p.add_argument(
        "--export",
        type=Path,
        help="Write coefficients and orbital ranges to a new .npz file. Requires --state.",
    )
    a = p.parse_args()
    data = inspect_cis(
        a.path, check=not a.headers_only, state=a.state, mult=a.mult, export=a.export, reference=a.reference
    )
    print(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit("CIS: " + str(exc))
