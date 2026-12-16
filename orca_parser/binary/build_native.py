"""Build the optional CPU validation backend. Does not download any dependencies."""

import argparse
import platform
import os
import shutil
import subprocess
import sys
from pathlib import Path
from .orca_io import staged
from .orca_kernels import LIBRARY


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc", help="path to GCC, Clang or Zig")
    args = p.parse_args()
    cc = args.cc or shutil.which("gcc") or shutil.which("clang") or shutil.which("zig")
    if not cc:
        p.error("install a compiler or use NumPy")
    cmd = [cc]
    if Path(cc).stem.lower() == "zig":
        cmd += ["cc"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        cmd += ["-march=x86_64" if Path(cc).stem.lower() == "zig" else "-march=x86-64"]
    if sys.platform == "darwin":
        cmd += ["-dynamiclib"]
    else:
        cmd += ["-shared"]
    if os.name != "nt":
        cmd += ["-fPIC"]
    LIBRARY.parent.mkdir(exist_ok=True, parents=True)
    with staged(LIBRARY) as tmp:
        subprocess.run(
            cmd
            + [
                "-std=c11",
                "-O3",
                "-fno-fast-math",
                "-ffp-contract=off",
                str(Path(__file__).resolve().with_name("orca_native.c")),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        # A child process unloads the candidate DLL before publication on Windows.
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from orca_parser.binary.orca_kernels import _load;import sys;_load(sys.argv[1])",
                str(tmp),
            ],
            check=True,
        )
    print(LIBRARY)


if __name__ == "__main__":
    main()
