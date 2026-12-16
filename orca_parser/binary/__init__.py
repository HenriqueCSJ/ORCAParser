"""Read completed ORCA files directly through the Parser binary plugin.

Use ``orca_parser.open_reader("binary")`` for cached interactive access.
Use ``read_many``, ``density_map`` and ``state_map`` for ordered batches, or
``open_matrices`` and ``open_states`` for scoped random access. A file may
remain mapped while a returned NumPy view is alive. Importing the plugin
and replaying cached CLI summaries do not require NumPy.
"""

from importlib import import_module

from .orca_core import KINDS, __version__

_EXPORTS = {
    "ChangedInput": ("orca_io", "ChangedInput"),
    "SummaryIndex": ("orca_index", "SummaryIndex"),
    "BinaryReader": ("reader", "BinaryReader"),
    "checked_read": ("orca_batch", "checked_read"),
    "read_many": ("orca_batch", "read_many"),
    "open_states": ("orca_batch", "open_states"),
    "open_matrices": ("orca_batch", "open_matrices"),
    "state_map": ("orca_batch", "state_map"),
    "density_map": ("orca_batch", "density_map"),
    "read": ("gbw", "read"),
    "read_container": ("density_reader", "read_container"),
    "read_cis": ("cis_reader", "read_cis"),
    "inspect_cis": ("cis_reader", "inspect_cis"),
    "read_companion": ("companion_reader", "read"),
}
__all__ = ["KINDS", "__version__", *_EXPORTS]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(f".{module}", __name__), attribute)
    globals()[name] = value
    return value
