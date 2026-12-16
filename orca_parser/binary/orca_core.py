"""Reader constants and argument checks usable without importing NumPy."""

import argparse

__version__ = "3.4"
KINDS = ("gbw", "qro", "uno", "unso", "nto", "natorbs", "loc", "mp2nat", "uco", "generic")


def require(test, message):
    if not test:
        raise ValueError(message)


def ids(value):
    indices = []
    for term in value.split(","):
        if ":" in term:
            l, h = map(int, term.split(":"))
            if l < 0 or h < l or h - l + 1 + len(indices) > 1000000:
                raise argparse.ArgumentTypeError("invalid orbital range")
            indices.extend(range(l, h + 1))
        else:
            indices.append(int(term))
    if not indices or len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("empty or duplicate indices")
    return indices
