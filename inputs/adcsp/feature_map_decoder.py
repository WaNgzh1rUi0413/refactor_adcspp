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
import os
import re
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# Minimum file size (bytes) to use streaming byte-chunk extraction when
# ``only_feature_names`` is provided (avoids loading multi-GB JSON into RAM).
_STREAMING_THRESHOLD_BYTES = 4 * 1024 * 1024
_STREAMING_CHUNK_BYTES = 16 * 1024 * 1024

# Process-level decoder cache keyed by (abs_path, mtime_ns, size).
# Each value is a list of (loaded_only_set_or_None, has_global_map, decoder).
_CACHE_LOCK = threading.Lock()
_DECODER_CACHE: dict[tuple[str, int, int], list[tuple[frozenset[str] | None, bool, FeatureMapDecoder]]] = {}
_MAX_CACHED_FILES = 4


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
        self._forward_map_cache: dict[str, dict[str, list[int]]] = {}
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
    def clear_cache(cls) -> None:
        """Clear the process-level FeatureMapDecoder file cache."""
        with _CACHE_LOCK:
            _DECODER_CACHE.clear()

    @classmethod
    def _from_file_streaming(
        cls,
        path: str | Path,
        only_set: frozenset[str],
        *,
        known_feature_names: Iterable[str] | None = None,
        build_global_reverse_map: bool = True,
    ) -> FeatureMapDecoder:
        """Stream-scan a large flat JSON featuremap for a whitelist of features.

        Avoids allocating a giant forward dict for multi-GB featuremap files by
        scanning 16 MB binary chunks and populating ``reverse_map_by_feature``
        directly on the fly.
        """
        decoder = cls(None, known_feature_names=known_feature_names, build_global_reverse_map=build_global_reverse_map)
        if not only_set:
            return decoder

        sorted_only = sorted(only_set, key=len, reverse=True)
        prefix_alt = b"|".join(re.escape(name.encode("utf-8")) for name in sorted_only)
        # Match JSON key-value pairs inside a flat object:
        #   "feat,val": 123   or   "feat_val": 123
        pattern = re.compile(
            rb'(?:(?<=[\{\,\s])|^)"((?:' + prefix_alt + rb')(?:,|_)[^"\\]*(?:\\.[^"\\]*)*)"\s*:\s*(-?\d+)'
        )

        all_known = set(str(name) for name in (known_feature_names or ()) if name)
        all_known.update(only_set)
        sorted_names = sorted(all_known, key=len, reverse=True)

        reverse_by_feat = decoder.reverse_map_by_feature
        reverse_global = decoder.reverse_map

        carry = b""
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(_STREAMING_CHUNK_BYTES)
                if not chunk:
                    buf = carry
                    carry = b""
                else:
                    buf = carry + chunk
                    # Split at the last comma/brace near the end so no key-value
                    # entry is ever torn across chunk boundaries.
                    split_pos = buf.rfind(b",")
                    if split_pos != -1:
                        carry = buf[split_pos:]
                        buf = buf[: split_pos + 1]
                    elif len(buf) > 65536:
                        carry = buf[-65536:]
                        buf = buf[:-65536]
                    else:
                        carry = buf
                        continue

                for match in pattern.finditer(buf):
                    raw_key = match.group(1)
                    if b"\\" in raw_key:
                        try:
                            key_str = json.loads(b'"' + raw_key + b'"')
                        except Exception:
                            key_str = raw_key.decode("utf-8", errors="ignore")
                    else:
                        key_str = raw_key.decode("utf-8", errors="ignore")
                    parsed = _split_featuremap_key(key_str, sorted_names)
                    if parsed is None:
                        continue
                    name, value = parsed
                    if name not in only_set:
                        continue
                    idx_int = int(match.group(2))
                    if build_global_reverse_map:
                        reverse_global[idx_int] = (name, value)
                    fmap = reverse_by_feat.get(name)
                    if fmap is None:
                        reverse_by_feat[name] = {idx_int: value}
                    else:
                        fmap[idx_int] = value

                if not chunk:
                    break
        return decoder

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        known_feature_names: Iterable[str] | None = None,
        only_feature_names: Iterable[str] | None = None,
        *,
        build_global_reverse_map: bool = True,
        use_cache: bool = True,
    ) -> FeatureMapDecoder:
        """Load featuremap from a JSON file, using in-process cache and streaming when applicable."""
        resolved = Path(path).resolve()
        stat = os.stat(resolved)
        cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
        req_only = (
            frozenset(str(name) for name in only_feature_names if name)
            if only_feature_names is not None
            else None
        )

        if use_cache:
            with _CACHE_LOCK:
                entries = _DECODER_CACHE.get(cache_key, ())
                for loaded_only, has_global, cached_decoder in entries:
                    if build_global_reverse_map and not has_global:
                        continue
                    if loaded_only is None or (req_only is not None and req_only.issubset(loaded_only)):
                        return cached_decoder

        if req_only is not None and stat.st_size >= _STREAMING_THRESHOLD_BYTES:
            decoder = cls._from_file_streaming(
                resolved,
                req_only,
                known_feature_names=known_feature_names,
                build_global_reverse_map=build_global_reverse_map,
            )
        else:
            with open(resolved, encoding="utf-8") as f:
                data = json.load(f)
            decoder = cls(
                data,
                known_feature_names=known_feature_names,
                only_feature_names=req_only,
                build_global_reverse_map=build_global_reverse_map,
            )

        if use_cache:
            with _CACHE_LOCK:
                if cache_key not in _DECODER_CACHE and len(_DECODER_CACHE) >= _MAX_CACHED_FILES:
                    # Evict oldest cached file entry.
                    oldest_key = next(iter(_DECODER_CACHE))
                    _DECODER_CACHE.pop(oldest_key, None)
                existing = _DECODER_CACHE.get(cache_key, [])
                # Drop entries strictly subsumed by the newly loaded decoder to save RAM.
                kept = []
                for loaded_only, has_global, prev_dec in existing:
                    subsumed_global = (not has_global) or build_global_reverse_map
                    subsumed_feats = (req_only is None) or (loaded_only is not None and loaded_only.issubset(req_only))
                    if not (subsumed_global and subsumed_feats):
                        kept.append((loaded_only, has_global, prev_dec))
                kept.append((req_only, build_global_reverse_map, decoder))
                _DECODER_CACHE[cache_key] = kept

        return decoder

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

    def encode_feature_values(self, feature_name: str, raw_value: Any) -> list[str]:
        """Forward-encode a human-readable value into matching FeatureMap index string(s).

        Lazily builds the forward index only for ``feature_name`` on first call.
        Returns all matching encoded index strings (and preserves ``str(raw_value)``
        if no reverse entry matches or if ``raw_value`` is already a valid index).
        """
        raw_str = str(raw_value)
        fmap = self.reverse_map_by_feature.get(feature_name)
        if not fmap:
            return [raw_str]
        fwd = self._forward_map_cache.get(feature_name)
        if fwd is None:
            fwd = {}
            for idx_int, val_str in fmap.items():
                fwd.setdefault(str(val_str), []).append(idx_int)
            self._forward_map_cache[feature_name] = fwd

        matched: list[str] = []
        if raw_str in fwd:
            matched.extend(str(i) for i in fwd[raw_str])
        # Also accept already-encoded integer indices directly.
        idx_int = _to_index(raw_value)
        if idx_int is not None and idx_int in fmap:
            idx_s = str(idx_int)
            if idx_s not in matched:
                matched.append(idx_s)
        return matched if matched else [raw_str]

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

    def compile_row_decoder(
        self,
        *,
        sequence_feature_names: set[str] | None = None,
        scalar_feature_names: set[str] | None = None,
        feature_aliases: Mapping[str, str | Sequence[str]] | None = None,
        exclude_feature_names: set[str] | None = None,
        preserve_unmapped: bool = True,
    ) -> CompiledRowDecoder:
        """Pre-bind feature lookup tables for high-throughput row decoding (1M+ rows)."""
        return CompiledRowDecoder(
            self,
            sequence_feature_names=sequence_feature_names,
            scalar_feature_names=scalar_feature_names,
            feature_aliases=feature_aliases,
            exclude_feature_names=exclude_feature_names,
            preserve_unmapped=preserve_unmapped,
        )


class CompiledRowDecoder:
    """Fast pre-bound row decoder avoiding per-row set/list allocations."""

    def __init__(
        self,
        decoder: FeatureMapDecoder,
        *,
        sequence_feature_names: set[str] | None = None,
        scalar_feature_names: set[str] | None = None,
        feature_aliases: Mapping[str, str | Sequence[str]] | None = None,
        exclude_feature_names: set[str] | None = None,
        preserve_unmapped: bool = True,
    ):
        self._by_feature = decoder.reverse_map_by_feature
        self._global_map = decoder.reverse_map
        self._has_global = bool(decoder.reverse_map)
        self._excluded = frozenset(exclude_feature_names or ())
        self._seq_allow = frozenset(sequence_feature_names) if sequence_feature_names is not None else None
        self._scalar_allow = frozenset(scalar_feature_names) if scalar_feature_names is not None else None
        self._decode_all_scalars = scalar_feature_names is None and exclude_feature_names is not None
        self._aliases: dict[str, tuple[str, ...]] = {
            str(k): _normalize_aliases(v) for k, v in (feature_aliases or {}).items()
        }
        self._preserve_unmapped = bool(preserve_unmapped)
        # Memoized (maps_tuple, has_scoped_map) per field key
        self._field_maps_cache: dict[str, tuple[tuple[dict[int, str], ...], bool]] = {}

    def _get_field_maps(self, key: str) -> tuple[tuple[dict[int, str], ...], bool]:
        cached = self._field_maps_cache.get(key)
        if cached is not None:
            return cached
        by_feat = self._by_feature
        maps: list[dict[int, str]] = []
        primary = by_feat.get(key)
        if primary is not None:
            maps.append(primary)
        for alias in self._aliases.get(key, ()):
            if alias != key:
                amap = by_feat.get(alias)
                if amap is not None:
                    maps.append(amap)
        result = (tuple(maps), bool(maps))
        self._field_maps_cache[key] = result
        return result

    def _decode_seq_fast(
        self,
        key: str,
        seq: Sequence[Any],
        element_sources: Sequence[str | None] | None,
    ) -> list[Any]:
        maps, has_scoped = self._get_field_maps(key)
        by_feat = self._by_feature
        global_map = self._global_map
        has_global = self._has_global
        preserve = self._preserve_unmapped
        n_maps = len(maps)
        m0 = maps[0] if n_maps >= 1 else None
        m1 = maps[1] if n_maps >= 2 else None
        out: list[Any] = []
        append = out.append

        if element_sources is None:
            if n_maps == 1:
                m0_get = m0.get
                for item in seq:
                    t = type(item)
                    if t is int:
                        idx_int = item
                    elif t is str:
                        try:
                            idx_int = int(item)
                        except ValueError:
                            append(item if preserve else None)
                            continue
                    else:
                        idx_int = _to_index(item)
                        if idx_int is None:
                            append(item if preserve else None)
                            continue
                    val = m0_get(idx_int)
                    append(val if val is not None else (item if preserve else None))
                return out

            for item in seq:
                t = type(item)
                if t is int:
                    idx_int = item
                elif t is str:
                    try:
                        idx_int = int(item)
                    except ValueError:
                        append(item if preserve else None)
                        continue
                else:
                    idx_int = _to_index(item)
                    if idx_int is None:
                        append(item if preserve else None)
                        continue
                val = None
                if has_scoped:
                    if m0 is not None:
                        val = m0.get(idx_int)
                    if val is None and m1 is not None:
                        val = m1.get(idx_int)
                    if val is None and n_maps > 2:
                        for fm in maps[2:]:
                            val = fm.get(idx_int)
                            if val is not None:
                                break
                elif has_global:
                    rec = global_map.get(idx_int)
                    if rec is not None:
                        val = rec[1]
                append(val if val is not None else (item if preserve else None))
            return out

        # Element-level source override path (for dynamically prepended items)
        n_src = len(element_sources)
        for idx, item in enumerate(seq):
            src_name = element_sources[idx] if idx < n_src else None
            if src_name == "__raw__":
                append(item)
                continue
            t = type(item)
            if t is int:
                idx_int = item
            elif t is str:
                try:
                    idx_int = int(item)
                except ValueError:
                    append(item if preserve else None)
                    continue
            else:
                idx_int = _to_index(item)
                if idx_int is None:
                    append(item if preserve else None)
                    continue
            val = None
            if src_name is not None:
                smap = by_feat.get(src_name)
                if smap is not None:
                    val = smap.get(idx_int)
            elif has_scoped:
                if m0 is not None:
                    val = m0.get(idx_int)
                if val is None and m1 is not None:
                    val = m1.get(idx_int)
                if val is None and n_maps > 2:
                    for fm in maps[2:]:
                        val = fm.get(idx_int)
                        if val is not None:
                            break
            elif has_global:
                rec = global_map.get(idx_int)
                if rec is not None:
                    val = rec[1]
            append(val if val is not None else (item if preserve else None))
        return out

    def decode_row(self, row: dict[str, Any]) -> dict[str, Any]:
        excluded = self._excluded
        seq_allow = self._seq_allow
        scalar_allow = self._scalar_allow
        decode_all_scalars = self._decode_all_scalars
        seq_sources = row.pop("__seq_sources__", None)
        seq_sources_map = seq_sources if isinstance(seq_sources, Mapping) else None

        for key, value in row.items():
            if key in excluded or value is None:
                continue
            vtype = type(value)
            if vtype is list or vtype is tuple:
                if seq_allow is not None and key not in seq_allow:
                    continue
                if not value:
                    continue
                el_src = seq_sources_map.get(key) if seq_sources_map is not None else None
                row[key] = self._decode_seq_fast(
                    key,
                    value,
                    el_src if isinstance(el_src, (list, tuple)) else None,
                )
            elif scalar_allow is not None or decode_all_scalars:
                if scalar_allow is not None and key not in scalar_allow:
                    continue
                maps, has_scoped = self._get_field_maps(key)
                if not has_scoped:
                    continue
                if vtype is int:
                    idx_int = value
                elif vtype is str:
                    try:
                        idx_int = int(value)
                    except ValueError:
                        continue
                else:
                    idx_int = _to_index(value)
                    if idx_int is None:
                        continue
                val = maps[0].get(idx_int)
                if val is None and len(maps) > 1:
                    for fm in maps[1:]:
                        val = fm.get(idx_int)
                        if val is not None:
                            break
                if val is not None:
                    row[key] = val
        return row
