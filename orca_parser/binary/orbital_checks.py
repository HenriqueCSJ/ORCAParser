"""Semantic checks against ORCA text and related binary files. No repair by guessing."""

from pathlib import Path
import mmap
import re
import numpy as np
from .gbw import require
from .orca_io import stable_open


def output_for(path):
    """Derive a same-job .out path, accounting for state-specific NTO and NATORBS names."""
    p = Path(path)
    return p.with_name(
        re.sub(r"(?i)(?:\.[st]\d+\.nto|\.mult\.\d+\.iroot\.\d+\..*?\.natorbs|\.[^.]+)$", ".out", p.name)
    )


def _basename(s):
    return re.split(r"[\\/]", s.strip().strip('"'))[-1]


def _once(table, key, data):
    require(key not in table, f"ambiguous duplicate record for {key}")
    table[key] = data


_PAIR = re.compile(
    r"(?im)^[ \t]*(\d+)([ab])[ \t]*->[ \t]*(\d+)([ab])\s*:\s*n=\s*([+-]?\d+\.\d+(?:[eE][+-]?\d+)?)"
)
_RANGE = re.compile(rb"(?m)^[ \t]*Active[ \t]+(\d+)[ \t]*-[ \t]*(\d+)[ \t]*\([ \t]*(\d+) orbitals?\)")
_STATE = re.compile(r"(?i)NATURAL TRANSITION ORBITALS FOR STATE\s+(\d+)")
_QRO = re.compile(r"(?m)^[ \t]*(\d+)\(\s*(\d+)\)\s*:\s*(-?\d+\.\d+) a\.u\.")
_ROOT = re.compile(r"(?is)Root\s+(\d+)\s*:\s*N\(occ\)\s*=\s*([0-9 .+\r\n\t-]+?)\s*--->\s*stored as\s*$")
_NAME = re.compile(r"(?i)\.mult\.(\d+)\.iroot\.(\d+)\..*?\.natorbs$")


def _active_range(mm):
    # Seek the literal first. Still examine every matching line, so
    # conflicting orbital windows anywhere in the output remain fatal.
    ranges = set()
    pos = 0
    while True:
        hit = mm.find(b"Active", pos)
        if hit < 0:
            break
        line = mm.rfind(b"\n", 0, hit) + 1
        match = _RANGE.match(mm, line)
        if match:
            ranges.add(tuple(map(int, match.groups())))
        pos = hit + 6
    require(len(ranges) == 1, "need one unambiguous active orbital range")
    first, last, n = ranges.pop()
    require(last - first + 1 == n and n > 0, "inconsistent active orbital range")
    return first, last, n


def active_range(path):
    """Read one unambiguous zero-based, inclusive MO range from the output.

    Missing, inconsistent or conflicting printed ranges raise ValueError.
    """
    with stable_open(path) as (f, _, _), mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return _active_range(data)[:2]


def parse_output(path, kind):
    """Index a single output once. Match full filenames, never just root numbers."""
    require(kind in ("nto", "qro", "natorbs"), "text checks implemented for NTO, QRO and QD-NEVPT2 .natorbs")
    entries = {}
    with stable_open(path) as (f, stamp, validate), mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if kind == "natorbs":
            first, last, n = _active_range(mm)
        anchor = {
            "nto": b"Natural Transition Orbitals were saved in ",
            "qro": b"Quasi-Restricted Orbitals were saved in ",
            "natorbs": b"---> stored as ",
        }[kind]
        pos = 0
        while True:
            i = mm.find(anchor, pos)
            if i < 0:
                break
            j = mm.find(b"\n", i)
            require(j >= 0, "truncated orbital filename in output")
            pos = j + 1
            name = _basename(mm[i + len(anchor) : j].decode("utf8", "replace").rstrip("\r *"))
            if kind == "nto":
                before = mm[max(0, i - 4096) : i].decode("latin1")
                state = _STATE.findall(before)
                require(state, "missing NTO state in output")
                s = re.search(r"(?i)\.[st](\d+)\.nto$", name)
                require(not s or int(s[1]) == int(state[-1]), "NTO state and filename disagree")
                stop = mm.find(b"NATURAL TRANSITION ORBITALS FOR STATE", pos)
                if stop == -1:
                    stop = len(mm)
                body = mm[pos : min(stop, pos + 2_000_000)].decode("latin1")
                block = re.split(r"\r?\n[ \t]*\r?\n", body)
                # The printed pairs are contiguous after the state energy.
                groups = [section for section in block if _PAIR.search(section)]
                require(len(groups) <= 1, "ambiguous NTO pair list")
                lines = groups[0] if groups else ""
                pairs = _PAIR.findall(lines)
                require(
                    sum("->" in line for line in lines.splitlines()) == len(pairs), "unrecognized NTO pairing"
                )
                ev = re.search(r"([+-]?\d+\.\d+)\s+eV", body[:512])
                _once(
                    entries,
                    name,
                    dict(state=int(state[-1]), energy_eV_printed=float(ev[1]) if ev else None, rows=pairs),
                )
            elif kind == "qro":
                # Parse sequentially to avoid accepting an incomplete printed table.
                j0 = mm.find(b"Orbital Energies of Quasi-Restricted", pos, pos + 1024)
                require(j0 != -1, "no QRO energies after save record")
                mm.seek(j0)
                mm.readline()
                rows = []
                while True:
                    line = mm.readline().decode("latin1")
                    hit = _QRO.match(line)
                    if not hit:
                        break
                    rows.append((int(hit[1]), float(hit[2]), float(hit[3])))
                _once(entries, name, dict(rows=rows))
            else:
                filename = _NAME.search(name)
                if not filename:
                    continue
                before = mm[max(0, i - 32768) : i + len(anchor)].decode("latin1")
                block = _ROOT.search(before)
                if not block:
                    continue
                mult, root = map(int, filename.groups())
                require(int(block[1]) == root, "N(occ) root and filename disagree")
                tag = mm.rfind(b"BLOCK ", 0, i)
                m = re.search(rb"Multiplicity\s+(\d+)", mm[tag : tag + 128]) if tag >= 0 else None
                require(m and int(m[1]) == mult, "N(occ) multiplicity and filename disagree")
                occ = [float(x) for x in block[2].split()]
                require(len(occ) == n, "output N(occ) count differs from active orbital range")
                _once(entries, name, dict(first=first, last=last, mult=mult, root=root, values=occ))
    require(entries, f"no supported {kind} records found in {Path(path).name}")
    return entries


def check_record(g, entry):
    """Check printed values without ever mutating the stored vectors."""
    report = dict(kind=g.kind, source=g.source.name)
    if g.kind == "nto":
        rows, seen, err = [], set(), 0.0
        for i, si, j, sj, weight in entry["rows"]:
            i, j = int(i), int(j)
            spin = ord(si.lower()) - ord("a")
            require(
                si.lower() == sj.lower() and 0 <= spin < len(g.C),
                "unsupported cross-channel NTO or unknown channel",
            )
            require(
                0 <= i < j < g.n and (spin, i) not in seen and (spin, j) not in seen,
                "bad or repeated NTO pair indices",
            )
            seen.update(((spin, i), (spin, j)))
            left, right = map(float, g.occ[spin, [i, j]])
            diff = max(abs(left - float(weight)), abs(right - float(weight)))
            err = max(err, diff)
            g.columns([i, j], spin, nonzero=True)
            rows.append(
                dict(
                    pair=len(rows) + 1,
                    channel=spin,
                    hole=i,
                    particle=j,
                    weight=left,
                    particle_weight=right,
                    printed=float(weight),
                )
            )
        require(rows, "no printed NTO pairs for this state")
        report.update(
            state=entry["state"],
            energy_eV_printed=entry["energy_eV_printed"],
            source_of_pairs="ORCA output",
            pairs=rows,
            max_abs_error=err,
            ok=err <= 5.01e-9,
        )
    elif g.kind == "qro":
        require(
            len(g.C) == 1 and [r[0] for r in entry["rows"]] == list(range(g.n)),
            "incomplete or misnumbered QRO table",
        )
        ref = np.asarray(entry["rows"])
        de = float(np.max(abs(g.energy[0] - ref[:, 2])))
        dn = float(np.max(abs(g.occ[0] - ref[:, 1])))
        report.update(
            orbitals=g.n, max_energy_error_Eh=de, max_occupation_error=dn, ok=dn <= 1.0e-7 and de <= 5.01e-7
        )
    elif g.kind == "natorbs":
        start, end = entry["first"], entry["last"]
        require(len(g.C) == 1 and 0 <= start <= end < g.n, "bad active orbital range or channel count")
        values = g.occ[0, start : end + 1]
        errors = np.abs(values - np.array(entry["values"]))
        bad = [int(i) + start for i in np.flatnonzero(errors > 5.01e-6)]
        report.update(
            mult=entry["mult"],
            root=entry["root"],
            first=start,
            last=end,
            raw_vector1=values.tolist(),
            printed_Nocc=entry["values"],
            max_abs_error=float(errors.max()),
            mismatched_indices=bad,
            ok=not bad,
        )
    else:
        raise ValueError("unsupported text reference")
    return report


def check_output(g, path=None):
    """Check an orbital record against its exact filename in a matching ORCA output.

    For NTO, QRO or QD NATORBS records, return comparison details and
    ``ok``. Missing and ambiguous references raise ValueError.
    """
    p = output_for(g.source) if path is None else Path(path)
    entries = parse_output(p, g.kind)
    require(g.source.name in entries, "no matching orbital filename in ORCA output")
    check = check_record(g, entries[g.source.name])
    return dict(check, output=p.name)


def paired_weights(g, first_particle, channel=0, threshold=0.001):
    """Match mirrored NTO weights around a supplied zero-based particle boundary.

    Use a zero-based channel and a positive weight threshold. Returned
    pair numbers start at one. The check preserves stored orbital order
    and makes no unique assignment within degenerate spaces.
    """
    require(g.kind == "nto" and 0 <= channel < len(g.C), "expected an NTO and valid channel")
    require(
        0 < first_particle < g.n and np.isfinite(threshold) and threshold > 0,
        "invalid first particle index or threshold",
    )
    vec = g.occ[channel]
    l = np.arange(first_particle - 1, -1, -1)
    r = np.arange(first_particle, g.n)
    n = min(len(l), len(r))
    require(
        np.max(np.abs(vec[l[n:]]), initial=0) < 1e-7 and np.max(np.abs(vec[r[n:]]), initial=0) < 1e-7,
        "unmatched NTO weights outside boundary",
    )
    left, right = vec[l[:n]], vec[r[:n]]
    require(
        np.allclose(left, right, atol=1.0e-8, rtol=1.0e-7)
        and np.min(left) >= -1e-7
        and np.max(np.diff(left), initial=0) <= 1.0e-7,
        "weights disagree at supplied boundary or ordering is unsupported",
    )
    pairs = []
    for k in np.flatnonzero(left >= threshold):
        i, j = int(l[k]), int(r[k])
        g.columns([i, j], channel, nonzero=True)
        pairs.append(
            dict(
                pair=len(pairs) + 1,
                channel=channel,
                hole=i,
                particle=j,
                weight=float(left[k]),
                particle_weight=float(right[k]),
            )
        )
    require(pairs, "no pairs above the requested threshold")
    return dict(
        source=g.source.name,
        kind=g.kind,
        ok=True,
        source_of_pairs="explicit boundary, mirrored weights",
        first_particle=first_particle,
        threshold=threshold,
        pairs=pairs,
    )


def check_parent(g, parent):
    """Independent coefficient check relative to the original MO metric, not a phase test."""
    require(
        parent.kind == "gbw"
        and parent.n == g.n
        and np.array_equal(g.Z, parent.Z)
        and np.array_equal(g.charge, parent.charge)
        and np.allclose(g.xyz, parent.xyz, atol=1.0e-9, rtol=0),
        "parent geometry, charges or dimension mismatch",
    )
    require(
        len(g.shells) == len(parent.shells)
        and all(
            (a.atom, a.l, a.first) == (b.atom, b.l, b.first)
            and np.array_equal(a.exp, b.exp)
            and np.array_equal(a.coef, b.coef)
            for a, b in zip(g.shells, parent.shells)
        ),
        "parent basis mismatch",
    )
    S = parent.overlap()
    errors = []
    zero = []
    for j, C in enumerate(g.C):
        active = np.any(C, axis=0)
        require(np.any(active), "no populated coefficient columns")
        require(
            active.all() or (g.kind == "nto" and np.max(np.abs(g.occ[j, ~active])) <= 1.0e-8),
            "missing coefficients for an expected orbital",
        )
        err = C.T @ S @ C
        err.flat[:: g.n + 1] -= active
        errors.append(float(np.max(np.abs(err))))
        zero.append(int((~active).sum()))
    ans = dict(
        parent=parent.source.name, empty_columns=zero, max_metric_error=max(errors), ok=max(errors) < 1.0e-6
    )
    if g.kind in ("uno", "unso") and len(parent.C) == 2 and len(g.C) == 1:

        def density(i):
            c = parent.C[i]
            return (c * parent.occ[i]) @ c.T

        reference = density(0) + (1 if g.kind == "uno" else -1) * density(1)
        density_error = float(np.max(abs((g.C[0] * g.occ[0]) @ g.C[0].T - reference)))
        ans.update(max_density_error=density_error, ok=ans["ok"] and density_error < 1.0e-6)
    return ans
