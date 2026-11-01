"""Read-only projections of one published parser result for Workbench clients.

The catalog describes data already owned by parser plugins. It does not derive
scientific quantities, copy matrices, or introduce method-specific viewers.
Table identities follow the existing browser collector's complete traversal.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import weakref
from typing import Any


def parsed_property_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Return top-level parsed properties suitable for Workbench visualization."""

    hidden = {
        "source_file",
        "context",
        "plugin_options",
        "molecular_orbitals",
        "basis_definitions",
    }
    priority = {
        "job_snapshot": 0,
        "final_snapshot": 1,
        "job_series": 2,
        "metadata": 3,
        "scf": 4,
        "geometry": 5,
        "geom_opt": 6,
        "surface_scan": 7,
        "goat": 8,
        "orbital_energies": 9,
        "dipole": 10,
        "solvation": 11,
        "vibrations": 12,
        "tddft": 13,
        "casscf": 14,
        "coupled_cluster": 15,
        "eom_steom": 16,
        "density_analysis": 17,
        "nbo": 18,
        "mulliken": 19,
        "loewdin": 20,
        "mayer": 21,
        "hirshfeld": 22,
        "mbis": 23,
        "chelpg": 24,
    }
    entries: list[tuple[str, Any]] = []
    for key, value in data.items():
        if key in hidden or key.endswith("_parse_error"):
            continue
        if value in (None, {}, []):
            continue
        entries.append((key, value))
    entries.sort(key=lambda item: (priority.get(item[0], 100), item[0]))
    return {
        "property_keys": [key for key, _value in entries],
        "properties": {key: value for key, value in entries},
        "retained_backend_sections": [key for key in ("molecular_orbitals", "basis_definitions") if data.get(key)],
        "retained_backend_note": "Full printed MO matrices and basis primitives remain in the parser result and requested scientific exports. The wavefunction source endpoint supplies lightweight choices for internal field generation.",
    }


def _json_key(key: Any) -> str:
    """Use JSON object-key spelling, including integer plugin keys."""

    if isinstance(key, str):
        return key
    # Let the standard encoder reject keys that the full JSON response rejects.
    return next(iter(json.loads(json.dumps({key: None}))))


def _array_index(key: str) -> int | None:
    # Object.keys enumerates canonical uint32 indices before other keys; the
    # largest uint32 value itself is not an array index. Avoid accepting 01/-0.
    if not key or len(key) > 10 or not key.isascii() or not key.isdecimal():
        return None
    number = int(key)
    return number if number < 2**32 - 1 and str(number) == key else None


def _json_members(value: dict[Any, Any]) -> list[tuple[str, Any]]:
    """Match JSON.parse followed by Object.entries, without encoding values."""

    normalized = {_json_key(key): item for key, item in value.items()}
    return sorted(normalized.items(), key=lambda item: (
        (0, index) if (index := _array_index(item[0])) is not None else (1, 0)
    ))


def _kind(value: Any) -> str:
    if isinstance(value, dict):
        return "object"
    if isinstance(value, (list, tuple)):
        return "array"
    return "scalar"


@dataclass(frozen=True)
class _TableLocation:
    descriptor: dict[str, Any]
    # None is the common all-records case: no extra per-row index is needed.
    record_positions: tuple[int, ...] | None


class PropertyViewIndex:
    """One immutable result's compact catalog and stable table locations.

    Published parser data must not be mutated in place. The owning StoredJob
    invalidates this index when it publishes a new result. Metadata contains no
    row records; pages/scopes reference original values until HTTP encoding.
    """

    def __init__(self, payload: dict[str, Any], revision: int, job: dict[str, Any], *, shared: PropertyViewIndex | None = None):
        from .table_queries import QUERY_SCHEMA, TableQueryIndex
        self.revision = revision
        self._payload = payload
        self._shared_layout = shared
        if shared is not None:
            if (payload["property_keys"] != shared._payload["property_keys"]
                    or any(value is not shared._payload["properties"][key] for key, value in payload["properties"].items())):
                raise ValueError("Shared table layouts require the same immutable source values.")
            self._tables = shared._tables
        else:
            self._tables: dict[str, _TableLocation] = {}
            named_roots = []
            for key in payload["property_keys"]:
                self._walk(payload["properties"][key], key, (), set(), named_roots)
            # Append block-owned tables after the legacy traversal. Existing IDs
            # remain stable; named bundles are independent of a scientific method.
            # Candidate roots come from the existing record scan: do not walk the
            # complete property tree a second time just to look for named bundles.
            for row, key, segments, ancestors in named_roots:
                block = {"key": row["key"], "title": row["title"], "segments": list(segments)}
                self._walk_named_blocks(row, key, segments, ancestors, block)
        self.catalog = {
            "schema": "orca-workbench/property-catalog.v1",
            "revision": revision,
            "job": job,
            "property_keys": payload["property_keys"],
            "sections": [{
                "key": key,
                "kind": _kind(value),
                "fields": [name for name, _ in _json_members(value)] if isinstance(value, dict) else [],
            } for key, value in payload["properties"].items()],
            "tables": [location.descriptor for location in self._tables.values()],
            "table_queries": {"schema": QUERY_SCHEMA, "max_page_size": 10000},
            "property_fields": {"schema": "orca-workbench/property-fields.v1"},
            **self._retained(),
        }
        if shared is not None:
            self._queries = shared._queries
        else:
            owner = weakref.ref(self)
            def resolve(table_id):
                index = owner()
                if index is None:
                    raise RuntimeError("The owning property catalog has been released.")
                return index._resolve_table(table_id)
            # A bound resolver would form an index/query/data retention cycle.
            self._queries = TableQueryIndex(resolve)

    def _retained(self) -> dict[str, Any]:
        return {key: self._payload[key] for key in ("retained_backend_sections", "retained_backend_note")}

    def _walk(self, value: Any, key: str, segments: tuple[str, ...], ancestors: set[int], named_roots: list) -> None:
        if isinstance(value, (list, tuple)):
            for position, row in self._add_table(value, key, segments):
                named_roots.append((row, key, (*segments, str(position)), ancestors | {id(value)}))
            return
        if not isinstance(value, dict) or id(value) in ancestors:
            return
        ancestors.add(id(value))
        for name, nested in _json_members(value):
            self._walk(nested, key, (*segments, name), ancestors, named_roots)
        ancestors.remove(id(value))

    def _add_table(self, value: list | tuple, key: str, segments: tuple[str, ...], block: dict[str, Any] | None = None) -> list[tuple[int, dict]]:
        positions = []
        named = []
        columns: dict[str, None] = {}
        for position, row in enumerate(value):
            if isinstance(row, dict):
                positions.append(position)
                if (isinstance(row.get("key"), str) and row["key"].strip()
                        and isinstance(row.get("title"), str) and row["title"].strip()):
                    named.append((position, row))
                for column, _ in _json_members(row):
                    columns.setdefault(column, None)
        if not positions or not columns:
            return named
        path = ".".join((key, *segments))
        table_id = f"{key}:{path}:{len(self._tables)}"
        self._tables[table_id] = _TableLocation({
            "id": table_id, "propertyKey": key, "path": path,
            "segments": list(segments), "columns": list(columns),
            "row_count": len(positions), "all_rows_are_objects": len(positions) == len(value),
            **({"block": block} if block is not None else {}),
        }, None if len(positions) == len(value) else tuple(positions))
        return named

    def _walk_named_blocks(self, value: Any, key: str, segments: tuple[str, ...], ancestors: set[int], block: dict[str, Any] | None = None) -> None:
        if not isinstance(value, (dict, list, tuple)) or id(value) in ancestors:
            return
        ancestors = ancestors | {id(value)}
        if isinstance(value, (list, tuple)):
            named = self._add_table(value, key, segments, block)
            # Named records declare a bundle of tables. Ordinary atomic rows,
            # vectors and matrices retain their existing table/raw semantics.
            for index, row in named:
                child_segments = (*segments, str(index))
                child = {"key": row["key"], "title": row["title"], "segments": list(child_segments)}
                self._walk_named_blocks(row, key, child_segments, ancestors, child)
            return
        for name, nested in _json_members(value):
            self._walk_named_blocks(nested, key, (*segments, name), ancestors, block)

    def scope(self, keys: list[str] | None = None) -> dict[str, Any]:
        """Project complete requested sections in canonical property order."""

        requested = set(self._payload["property_keys"] if keys is None else keys)
        unknown = requested.difference(self._payload["properties"])
        if unknown:
            raise KeyError(f"Unknown or unavailable properties: {', '.join(sorted(unknown))}")
        ordered = [key for key in self._payload["property_keys"] if key in requested]
        return {
            "schema": "orca-workbench/property-scope.v1",
            "revision": self.revision,
            "property_keys": ordered,
            "properties": {key: self._payload["properties"][key] for key in ordered},
            **self._retained(),
        }

    def fields(self, property_key: str, fields: list[str]) -> dict[str, Any]:
        """Project complete object members, without method-specific extraction."""
        value = self._payload["properties"][property_key]
        if not isinstance(value, dict):
            raise ValueError("Field projection requires an object property.")
        members = dict(_json_members(value))
        requested = set(fields)
        if requested.difference(members):
            raise KeyError("Unknown or unavailable property fields.")
        selected = {key: item for key, item in members.items() if key in requested}
        return {"schema": "orca-workbench/property-fields.v1", "revision": self.revision,
                "property_key": property_key, "field_names": list(selected), "fields": selected}

    def table(self, table_id: str, offset: int = 0, limit: int = 200) -> dict[str, Any]:
        """Return unmodified records, preserving filtered and source row indices."""

        if offset < 0 or not 1 <= limit <= 10000:
            raise ValueError("Table offset must be nonnegative and limit must be 1..10000.")
        location, value = self._resolve_table(table_id)
        descriptor = location.descriptor
        end = min(offset + limit, descriptor["row_count"])
        positions = (list(range(offset, end)) if location.record_positions is None
                     else list(location.record_positions[offset:end]))
        return {
            "schema": "orca-workbench/property-table.v1",
            "revision": self.revision,
            "table": descriptor,
            "offset": offset,
            "limit": limit,
            "total_rows": descriptor["row_count"],
            "source_rows": positions,
            "rows": [value[position] for position in positions],
        }

    def _resolve_table(self, table_id):
        location = self._tables[table_id]
        descriptor = location.descriptor
        value = self._payload["properties"][descriptor["propertyKey"]]
        for name in descriptor["segments"]:
            value = value[int(name)] if isinstance(value, (list, tuple)) else dict(_json_members(value))[name]
        return location, value

    def query_table(self, table_id, offset=0, limit=200, query="", sort=None, descending=False):
        page = self._queries.page(table_id, offset, limit, query, sort, descending)
        page["revision"] = self.revision
        return page
