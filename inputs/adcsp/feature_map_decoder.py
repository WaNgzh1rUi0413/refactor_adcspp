"""Decode feature indices back to real values using featuremap.

The featuremap is a JSON dict with entries like:
  "feature_name,real_value": index
or:
  "feature_name_real_value": index

This decoder builds reverse mappings for feature values and converts encoded
non-numeric fields (scalars and sequences) back to their original values.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def _to_index(value: Any) -> int | None:
    """Convert an index-like scalar to int, returning None for non-indices."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            return None
    return None


def _split_featuremap_key(key: str, sorted_feature_names: Sequence[str]) -> tuple[str, str] | None:
    """Split a featuremap key into (feature_name, real_value)."""
    if "," in key:
        name, value = key.split(",", 1)
        return name, value
    if sorted_feature_names:
        for feature_name in sorted_feature_names:
            prefix = f"{feature_name}_"
            if key.startswith(prefix):
                return feature_name, key[len(prefix):]
    if "_" in key:
        name, value = key.rsplit("_", 1)
        return name, value
    return None


def _normalize_aliases(aliases: str | Sequence[str] | None) -> tuple[str, ...]:
    if not aliases:
        return ()
    if isinstance(aliases, str):
        return (aliases,)
    return tuple(str(name) for name in aliases if name)


class FeatureMapDecoder:
    """Reverse-map feature indices to (feature_name, real_value) tuples."""

    def __init__(
        self,
        featuremap: Mapping[str, int] | None = None,
        known_feature_names: Iterable[str] | None = None,
        only_feature_names: Iterable[str] | None = None,
        *,
        build_global_reverse_map: bool = True,
    ):
        """Initialize decoder with a featuremap dict or None (no-op mode).

        Args:
            featuremap: Dict mapping "feature_name,real_value" or
                       "feature_name_real_value" strings to indices.
                       If None, decode operations return indices unchanged.
            known_feature_names: Optional collection of feature names used to
                       unambiguously split underscore-delimited keys whose real
                       values also contain underscores.
            only_feature_names: Optional whitelist of feature names to index.
                       When set, entries belonging to other features are skipped
                       to keep memory usage small and loading fast.
            build_global_reverse_map: If False, skips building the global
                       ``reverse_map`` dict (saving ~50% RAM when all lookups
                       are feature-scoped via ``reverse_map_by_feature``).
        """
        only_set = {str(name) for name in (only_feature_names or ()) if name} if only_feature_names is not None else None
        # Do not retain a duplicate copy of the raw input dict; reverse maps
        # hold everything required for decoding and halve memory usage.
        self.reverse_map: dict[int, tuple[str, str]] = {}
        self.reverse_map_by_feature: dict[str, dict[int, str]] = {}
        all_known = set(str(name) for name in (known_feature_names or ()) if name)
        if only_set:
            all_known.update(only_set)
        sorted_names = sorted(all_known, key=len, reverse=True)
        only_prefixes = tuple(f"{name}," for name in only_set) + tuple(f"{name}_" for name in only_set) if only_set else ()

        for key, idx in (featuremap or {}).items():
            key_str = str(key)
            if only_set is not None and not key_str.startswith(only_prefixes):
                continue
            parsed = _split_featuremap_key(key_str, sorted_names)
            if parsed is None:
                continue
            name, value = parsed
            if only_set is not None and name not in only_set:
                continue
            idx_int = _to_index(idx)
            if idx_int is None:
                continue
            if build_global_reverse_map:
                self.reverse_map[idx_int] = (name, value)
            self.reverse_map_by_feature.setdefault(name, {})[idx_int] = value

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        known_feature_names: Iterable[str] | None = None,
        only_feature_names: Iterable[str] | None = None,
        *,
        build_global_reverse_map: bool = True,
    ) -> FeatureMapDecoder:
        """Load featuremap from a JSON file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            data,
            known_feature_names=known_feature_names,
            only_feature_names=only_feature_names,
            build_global_reverse_map=build_global_reverse_map,
        )

    def decode_index(self, index: int | float | str) -> tuple[str, str] | None:
        """Decode a single index to (feature_name, real_value), or None if unmapped."""
        idx_int = _to_index(index)
        if idx_int is None:
            return None
        return self.reverse_map.get(idx_int)

    def _lookup_feature(
        self,
        idx_int: int,
        feature_name: str | None = None,
        fallback_feature_names: Sequence[str] | None = None,
        allow_global_fallback: bool = True,
    ) -> str | None:
        candidate_names: list[str] = []
        if feature_name:
            candidate_names.append(feature_name)
        for fallback in fallback_feature_names or ():
            if fallback and fallback not in candidate_names:
                candidate_names.append(fallback)

        has_scoped_map = False
        for name in candidate_names:
            feature_map = self.reverse_map_by_feature.get(name)
            if feature_map is not None:
                has_scoped_map = True
                if idx_int in feature_map:
                    return feature_map[idx_int]

        if allow_global_fallback and not has_scoped_map:
            decoded = self.reverse_map.get(idx_int)
            if decoded is not None:
                return decoded[1]
        return None

    def decode_list(
        self,
        indices: Sequence[Any],
        feature_name: str | None = None,
        *,
        fallback_feature_names: Sequence[str] | None = None,
        preserve_unmapped: bool = False,
        element_source_features: Sequence[str | None] | None = None,
    ) -> list[Any]:
        """Decode a sequence of indices using feature-scoped maps when available.

        When ``preserve_unmapped`` is False (default), unmapped items become
        ``None`` for backward compatibility. When True, unmapped or non-index
        values (e.g., dynamically appended timestamps or ``"unknown"``) are kept
        unchanged.

        When ``element_source_features`` is provided, each entry specifies the
        source feature vocabulary for the corresponding element (e.g.,
        ``"slot_id"`` for a dynamically inserted slot index, or ``"__raw__"``
        for an already-decoded raw value such as a formatted timestamp).
        """
        result = []
        for idx, item in enumerate(indices):
            source_name = (
                element_source_features[idx]
                if element_source_features is not None and idx < len(element_source_features)
                else None
            )
            if source_name == "__raw__":
                result.append(item)
                continue
            idx_int = _to_index(item)
            if idx_int is None:
                result.append(item if preserve_unmapped else None)
                continue
            if source_name is not None:
                decoded_value = self._lookup_feature(
                    idx_int,
                    feature_name=source_name,
                    fallback_feature_names=None,
                    allow_global_fallback=False,
                )
            elif feature_name is not None or fallback_feature_names:
                decoded_value = self._lookup_feature(
                    idx_int,
                    feature_name=feature_name,
                    fallback_feature_names=fallback_feature_names,
                    allow_global_fallback=True,
                )
            else:
                decoded = self.reverse_map.get(idx_int)
                decoded_value = decoded[1] if decoded is not None else None
            if decoded_value is not None:
                result.append(decoded_value)
            else:
                result.append(item if preserve_unmapped else None)
        return result

    def decode_feature_value(
        self,
        feature_name: str,
        value: Any,
        *,
        fallback_feature_names: Sequence[str] | None = None,
    ) -> Any:
        """Decode one scalar while preserving values absent from the map."""
        idx_int = _to_index(value)
        if idx_int is None:
            return value
        decoded = self._lookup_feature(
            idx_int,
            feature_name=feature_name,
            fallback_feature_names=fallback_feature_names,
            allow_global_fallback=False,
        )
        return value if decoded is None else decoded

    def decode_row(
        self,
        row: dict[str, Any],
        sequence_feature_names: set[str] | None = None,
        scalar_feature_names: set[str] | None = None,
        *,
        feature_aliases: Mapping[str, str | Sequence[str]] | None = None,
        exclude_feature_names: set[str] | None = None,
        preserve_unmapped: bool = False,
    ) -> dict[str, Any]:
        """Decode encoded sequence and scalar features in a row in-place.

        Args:
            row: Traffic row dict potentially containing encoded indices.
            sequence_feature_names: Names of sequence features to decode. If
                ``None``, all non-excluded list/tuple values are decoded.
            scalar_feature_names: Names of scalar features to decode. If
                ``None`` and ``exclude_feature_names`` is provided, all
                non-excluded scalar values are decoded.
            feature_aliases: Optional mapping from row field name to fallback
                feature name(s) in the featuremap (e.g., ``last_exposure_slot``
                -> ``slot_id``).
            exclude_feature_names: Optional set of feature names (such as
                numeric features and model-generated counters/labels) that must
                never be decoded.
            preserve_unmapped: If True, keep unmapped sequence elements as-is
                instead of replacing them with ``None``.

        Returns:
            Modified row with decoded values.
        """
        excluded = set(exclude_feature_names or ())
        aliases_map = feature_aliases or {}
        seq_sources = row.pop("__seq_sources__", None)
        seq_sources_map = seq_sources if isinstance(seq_sources, Mapping) else {}
        for key, value in list(row.items()):
            if key in excluded:
                continue
            fallback_names = _normalize_aliases(aliases_map.get(key))
            if isinstance(value, (list, tuple)):
                if sequence_feature_names is not None and key not in sequence_feature_names:
                    continue
                element_sources = seq_sources_map.get(key)
                row[key] = self.decode_list(
                    value,
                    feature_name=key,
                    fallback_feature_names=fallback_names,
                    preserve_unmapped=preserve_unmapped,
                    element_source_features=element_sources if isinstance(element_sources, (list, tuple)) else None,
                )
            elif scalar_feature_names is not None:
                if key in scalar_feature_names:
                    row[key] = self.decode_feature_value(
                        key,
                        value,
                        fallback_feature_names=fallback_names,
                    )
            elif exclude_feature_names is not None:
                row[key] = self.decode_feature_value(
                    key,
                    value,
                    fallback_feature_names=fallback_names,
                )
        return row
