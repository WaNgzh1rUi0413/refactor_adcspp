"""Decode feature indices back to real values using featuremap.

The featuremap is a JSON dict with entries like:
  "feature_name,real_value": index

This decoder builds reverse mappings for feature values and converts encoded
categorical fields back to their original values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence


class FeatureMapDecoder:
    """Reverse-map feature indices to (feature_name, real_value) tuples."""

    def __init__(self, featuremap: Mapping[str, int] | None = None):
        """Initialize decoder with a featuremap dict or None (no-op mode).

        Args:
            featuremap: Dict mapping "feature_name,real_value" strings to indices.
                       If None, decode operations return indices unchanged.
        """
        self.featuremap = dict(featuremap) if featuremap else {}
        self.reverse_map: dict[int, tuple[str, str]] = {}
        self.reverse_map_by_feature: dict[str, dict[int, str]] = {}
        for key, idx in self.featuremap.items():
            if "," in key:
                name, value = key.rsplit(",", 1)
            elif "_" in key:
                name, value = key.rsplit("_", 1)
            else:
                continue
            try:
                idx_int = int(idx) if isinstance(idx, (str, int)) else idx
            except (TypeError, ValueError):
                continue
            self.reverse_map[idx_int] = (name, value)
            self.reverse_map_by_feature.setdefault(name, {})[idx_int] = value

    @classmethod
    def from_file(cls, path: str | Path) -> FeatureMapDecoder:
        """Load featuremap from a JSON file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data)

    def decode_index(self, index: int | float | str) -> tuple[str, str] | None:
        """Decode a single index to (feature_name, real_value), or None if unmapped."""
        idx_int = int(index) if isinstance(index, (str, float)) else index
        return self.reverse_map.get(idx_int)

    def decode_list(self, indices: Sequence[int | float | str]) -> list[str | None]:
        """Decode a list of indices; unmapped indices become None.

        Returns a list of real values (strings) or None for unmapped indices.
        Only the values are returned (feature_name is assumed to be constant
        across the list).
        """
        result = []
        for idx in indices:
            decoded = self.decode_index(idx)
            if decoded:
                _, value = decoded
                result.append(value)
            else:
                result.append(None)
        return result

    def decode_feature_value(self, feature_name: str, value: int | float | str) -> Any:
        """Decode one scalar while preserving values absent from the map."""
        try:
            decoded = self.reverse_map_by_feature.get(feature_name, {}).get(int(value))
        except (TypeError, ValueError):
            decoded = None
        return value if decoded is None else decoded

    def decode_row(
        self,
        row: dict[str, Any],
        sequence_feature_names: set[str] | None = None,
        scalar_feature_names: set[str] | None = None,
    ) -> dict[str, Any]:
        """Decode all list features in a row in-place.

        Args:
            row: Traffic row dict potentially containing list features with indices.
            sequence_feature_names: Names of features known to be sequences.
                                   If None, tries to decode any list-typed values.

        Returns:
            Modified row with decoded sequences.
        """
        for key, value in list(row.items()):
            if isinstance(value, (list, tuple)):
                if sequence_feature_names and key not in sequence_feature_names:
                    continue
                decoded = self.decode_list(value)
                row[key] = decoded
            elif scalar_feature_names and key in scalar_feature_names:
                row[key] = self.decode_feature_value(key, value)
        return row
