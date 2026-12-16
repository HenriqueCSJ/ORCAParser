"""Registry for parser-section plugins and aliases.

This module is the parser-side counterpart to the newer normalization and
family-registry seams. Historically, ``parser.py`` owned three separate
hard-coded concerns:

* which parser modules exist
* which sections are always included
* which aliases expand to which section groups

That made new parser sections expensive to add because every new section had
to edit central parser globals before it could participate in normal CLI/API
flows. The registry below moves those choices behind a small plugin-like
contract so the parser can discover sections instead of naming them by hand.
"""

from __future__ import annotations

from functools import wraps
import threading
from typing import Optional

from .parser_section_plugin import ParserSectionAlias, ParserSectionPlugin


_PARSER_SECTION_PLUGINS: list[ParserSectionPlugin] = []
_PARSER_SECTION_ALIASES: list[ParserSectionAlias] = []
_REGISTRY_LOCK = threading.RLock()
_REGISTRY_REVISION = 0


def _registration(function):
    @wraps(function)
    def call(*args, **kwargs):
        global _REGISTRY_REVISION
        with _REGISTRY_LOCK:
            result = function(*args, **kwargs)
            _REGISTRY_REVISION += 1
            return result
    return call


def get_parser_registry_revision() -> int:
    with _REGISTRY_LOCK:
        return _REGISTRY_REVISION


def _normalize_section_token(value: object) -> str:
    """Normalize parser section and alias names for case-insensitive lookup."""

    return str(value).strip().lower()


@_registration
def register_parser_section_plugin(
    plugin: ParserSectionPlugin,
    *,
    replace: bool = False,
) -> None:
    """Register a parser section plugin.

    ``replace=True`` exists for the same reason as the family registry's
    replacement mode: it lets tests or downstream extensions swap behavior
    without editing parser internals.
    """

    global _PARSER_SECTION_PLUGINS
    normalized_key = _normalize_section_token(plugin.key)

    if replace:
        _PARSER_SECTION_PLUGINS = [
            existing
            for existing in _PARSER_SECTION_PLUGINS
            if _normalize_section_token(existing.key) != normalized_key
        ]
    elif any(
        _normalize_section_token(existing.key) == normalized_key
        for existing in _PARSER_SECTION_PLUGINS
    ):
        raise ValueError(f"Parser section already registered: {plugin.key}")

    _PARSER_SECTION_PLUGINS.append(plugin)


@_registration
def register_parser_section_alias(
    alias: ParserSectionAlias,
    *,
    replace: bool = False,
) -> None:
    """Register a parser-section alias."""

    global _PARSER_SECTION_ALIASES
    normalized_name = _normalize_section_token(alias.name)

    if replace:
        _PARSER_SECTION_ALIASES = [
            existing
            for existing in _PARSER_SECTION_ALIASES
            if _normalize_section_token(existing.name) != normalized_name
        ]
    elif any(
        _normalize_section_token(existing.name) == normalized_name
        for existing in _PARSER_SECTION_ALIASES
    ):
        raise ValueError(f"Parser section alias already registered: {alias.name}")

    _PARSER_SECTION_ALIASES.append(alias)


def get_registered_parser_section_plugins() -> tuple[ParserSectionPlugin, ...]:
    """Return parser section plugins in parse order."""

    with _REGISTRY_LOCK:
        return tuple(_PARSER_SECTION_PLUGINS)


def get_registered_parser_section_aliases() -> tuple[ParserSectionAlias, ...]:
    """Return registered parser-section aliases."""

    with _REGISTRY_LOCK:
        return tuple(_PARSER_SECTION_ALIASES)


def get_core_parser_section_keys() -> set[str]:
    """Return section keys that are always included."""

    return {
        _normalize_section_token(plugin.key)
        for plugin in get_registered_parser_section_plugins()
        if plugin.always_include
    }


def get_parser_section_alias_map() -> dict[str, list[str]]:
    """Return the current alias expansion map.

    ``all`` is generated dynamically so it always reflects the current
    registry contents.
    """

    alias_map = {
        _normalize_section_token(alias.name): [
            _normalize_section_token(section_key)
            for section_key in alias.section_keys
        ]
        for alias in get_registered_parser_section_aliases()
    }
    alias_map["all"] = [
        _normalize_section_token(plugin.key)
        for plugin in get_registered_parser_section_plugins()
    ]
    return alias_map


def resolve_requested_parser_sections(sections) -> Optional[set[str]]:
    """Expand aliases and return the set of section keys to run.

    ``None`` means "run everything", matching the parser's long-standing API.
    Core sections are always added for explicit section requests.
    """

    if sections is None:
        return None
    if isinstance(sections, str):
        sections = [sections]

    alias_map = get_parser_section_alias_map()
    requested: set[str] = set()
    for token in sections:
        normalized = _normalize_section_token(token)
        if normalized == "all":
            return None
        if normalized in alias_map:
            requested.update(alias_map[normalized])
        else:
            requested.add(normalized)

    requested.update(get_core_parser_section_keys())
    return requested


def iter_active_parser_section_plugins(
    active_sections: Optional[set[str]],
) -> tuple[ParserSectionPlugin, ...]:
    """Return parser section plugins active for this parse call."""

    plugins = get_registered_parser_section_plugins()
    if active_sections is None:
        return plugins
    normalized_active_sections = {
        _normalize_section_token(section)
        for section in active_sections
    }
    return tuple(
        plugin
        for plugin in plugins
        if _normalize_section_token(plugin.key) in normalized_active_sections
    )

