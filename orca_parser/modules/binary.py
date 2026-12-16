"""Lazy registration of the independent binary library."""
from ..binary.orca_core import __version__
from ..plugin_bundle import PluginBundle, PluginMetadata


def _open(**options):
    from ..binary import BinaryReader
    return BinaryReader(**options)


PLUGIN_BUNDLE = PluginBundle(
    metadata=PluginMetadata(
        key="binary",
        name="ORCA binary and companion files",
        version=__version__,
        short_help="Read archived orbitals, densities, CIS and companion files directly.",
        docs_path="docs/BINARY_READER.md",
        examples=(
            "python -m orca_parser.binary files job.gbw job.cis",
            "python -m orca_parser.binary states --help",
            "python -m orca_parser.manual binary",
        ),
    ),
    reader_factory=_open,
)
