"""Read-only global table queries; pages never substitute for complete searches."""
from __future__ import annotations

from array import array
from collections import OrderedDict
from decimal import Decimal
from functools import cmp_to_key
import json
import math
import re
import threading


QUERY_SCHEMA = "orca-workbench/table-query.v1"
_digits = re.compile(r"([0-9]+)")
_trim = " \t\n\r\v\f\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"


def _number_text(value):
    """Use browser number spelling for JSON-native printed numeric fields."""
    number = float(value)
    if not math.isfinite(number):
        return "null"
    if number == 0:
        return "0"
    decimal = Decimal(repr(number))
    if 1e-6 <= abs(number) < 1e21:
        text = format(decimal, "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    sign, digits, exponent = decimal.as_tuple()
    text = "".join(map(str, digits)).rstrip("0")
    power = exponent + len(digits) - 1
    mantissa = text[0] + ("." + text[1:] if len(text) > 1 else "")
    return ("-" if sign else "") + mantissa + "e" + ("+" if power >= 0 else "") + str(power)


def search_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _number_text(value)
    return _json_text(value)


def _json_text(value):
    # Share the catalog's JSON key normalization/numeric-key enumeration.
    from .property_views import _json_members
    if value is None:
        return "null"
    if isinstance(value, dict):
        return "{" + ",".join(json.dumps(key, ensure_ascii=False) + ":" + _json_text(item)
                              for key, item in _json_members(value)) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_json_text(item) for item in value) + "]"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return search_text(value)


def _label_text(value):
    if isinstance(value, dict):
        return "[object Object]"
    if isinstance(value, (list, tuple)):
        return ",".join("" if item is None else _label_text(item) for item in value)
    return search_text(value)


def compare_cells(left, right):
    """Stable natural labels; numerical values first, missing values last.

    This portable contract replaces host-locale-dependent string ordering in
    both the local grid and server query path. Equal values keep source order.
    """
    if left is None or right is None:
        return (left is None) - (right is None)
    numeric_left = isinstance(left, (int, float)) and not isinstance(left, bool)
    numeric_right = isinstance(right, (int, float)) and not isinstance(right, bool)
    if numeric_left and numeric_right:
        a, b = float(left), float(right)
        return (a > b) - (a < b)
    if numeric_left != numeric_right:
        return -1 if numeric_left else 1
    a, b = _digits.split(_label_text(left).lower()), _digits.split(_label_text(right).lower())
    for x, y in zip(a, b):
        if x.isascii() and x.isdigit() and y.isascii() and y.isdigit():
            x, y = x.lstrip("0") or "0", y.lstrip("0") or "0"
            if len(x) != len(y):
                return (len(x) > len(y)) - (len(x) < len(y))
        x, y = x.encode("utf-16-be", "surrogatepass"), y.encode("utf-16-be", "surrogatepass")
        if x != y:
            return (x > y) - (x < y)
    return (len(a) > len(b)) - (len(a) < len(b))


class TableQueryIndex:
    """Bounded index of source positions, never copies of scientific records.

    One result owns this cache. The build lock deduplicates concurrent matching
    queries while result publication/progress retain their independent locks.
    """
    def __init__(self, resolve, *, max_queries=8, max_positions=250000):
        self.resolve = resolve
        self.max_queries, self.max_positions = max_queries, max_positions
        self._lock = threading.Lock()
        self._build_lock = threading.Lock()
        self._cache = OrderedDict()
        self._positions = 0

    def page(self, table_id, offset=0, limit=200, query="", sort=None, descending=False):
        if offset < 0 or not 1 <= limit <= 10000:
            raise ValueError("Invalid table page range.")
        location, rows = self.resolve(table_id)
        descriptor = location.descriptor
        if sort is not None and sort not in descriptor["columns"]:
            raise ValueError("Unknown table sort column.")
        if descending and sort is None:
            raise ValueError("Choose a column before descending sort.")
        term = query.strip(_trim).lower()
        if len(term) > 1000:
            raise ValueError("Table search is too long.")
        key = (table_id, term, sort, descending)
        if not term and sort is None:
            matched = descriptor["row_count"]
            end = min(offset + limit, matched)
            positions = (list(range(offset, end)) if location.record_positions is None
                         else list(location.record_positions[offset:end]))
        else:
            positions = self._query_positions(key, descriptor, location, rows, term, sort, descending)
            matched = len(positions)
            positions = list(positions[offset:offset + limit])
        return {"schema": "orca-workbench/property-table-query.v1", "revision": None,
                "table": descriptor, "query": {"schema": QUERY_SCHEMA, "text": term, "sort": sort, "descending": descending},
                "offset": offset, "limit": limit, "total_rows": descriptor["row_count"], "matched_rows": matched,
                "source_rows": positions, "rows": [rows[position] for position in positions]}

    def _cached(self, key):
        with self._lock:
            positions = self._cache.get(key)
            if positions is not None:
                self._cache.move_to_end(key)
            return positions

    def _query_positions(self, key, descriptor, location, rows, term, sort, descending):
        positions = self._cached(key)
        if positions is not None:
            return positions
        # A costly new query must not block already prepared pages. Only cold
        # builds serialize; the cache lock is held briefly for lookup/publication.
        with self._build_lock:
            positions = self._cached(key)
            if positions is not None:
                return positions
            positions = array("Q", (position for position in (
                range(len(rows)) if location.record_positions is None else location.record_positions)
                if not term or any(term in search_text(rows[position].get(column)).lower()
                                   for column in descriptor["columns"])))
            if sort is not None:
                def compare(i, j):
                    a, b = rows[i].get(sort), rows[j].get(sort)
                    order = compare_cells(a, b)
                    return -order if descending and a is not None and b is not None else order
                positions = array("Q", sorted(positions, key=cmp_to_key(compare)))
            if len(positions) <= self.max_positions:
                with self._lock:
                    while self._cache and (len(self._cache) >= self.max_queries
                                            or self._positions + len(positions) > self.max_positions):
                        _, previous = self._cache.popitem(last=False)
                        self._positions -= len(previous)
                    self._cache[key] = positions
                    self._positions += len(positions)
            return positions
