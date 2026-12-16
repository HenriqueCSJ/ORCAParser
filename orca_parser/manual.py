"""Read the packaged Markdown manuals without a network connection or NumPy."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def _catalog() -> dict[str, Path]:
    package = Path(__file__).resolve().parent
    root = package / "_manuals"
    if not root.is_dir() and (package.parent / "setup.py").is_file():
        root = package.parent  # Editable install or source checkout.
    if not (root / "docs/BINARY_READER.md").is_file():
        raise FileNotFoundError("Manuals are missing. Reinstall the complete ORCA Parser package.")

    modules = root / "orca_workbench/web/src/workbenchModules"
    guides = {
        "readme": root / "README.md",
        "workbench": root / "orca_workbench/PROPERTY_VISUALIZATION_STANDARD.md",
        "modules": modules / "README.md",
        "plugins": modules / "plugins/README.md",
    }
    for path in (root / "docs").glob("*.md"):
        guides[path.stem.lower().replace("_", "-")] = path
    return guides


def main(argv: list[str] | None = None) -> None:
    """List available topics, print a guide or show the local path for a Markdown viewer."""
    parser = argparse.ArgumentParser(
        prog="python -m orca_parser.manual",
        description=__doc__,
        epilog="Example: python -m orca_parser.manual binary --path",
    )
    parser.add_argument("topic", nargs="?", help="guide name, e.g. binary, native-fields or readme")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--list", action="store_true", help="list all guides (default without a topic)")
    actions.add_argument("--path", action="store_true", help="print the selected guide's absolute path")
    args = parser.parse_args(argv)
    if args.path and not args.topic:
        parser.error("--path requires a topic")
    if args.list and args.topic:
        parser.error("use --list without a topic")

    try:
        guides = _catalog()
        if args.topic is None:
            print("Run python -m orca_parser.manual TOPIC to read a guide.")
            for key, path in sorted(guides.items()):
                with path.open(encoding="utf-8-sig") as handle:
                    title = handle.readline().lstrip("# ").strip()
                print(f"{key:42} {title}")
            return
        key = args.topic.lower().removesuffix(".md").replace("_", "-")
        path = guides.get("binary-reader" if key == "binary" else key)
        if path is None:
            parser.error(f"unknown guide {args.topic!r}. Use --list to see the available topics.")
        if args.path:
            print(path)
        else:
            print(path.read_text(encoding="utf-8-sig"), end="")
    except OSError as exc:
        parser.exit(1, f"Cannot read the offline manual. {exc}\n")


if __name__ == "__main__":
    if sys.stdout is not None and not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
