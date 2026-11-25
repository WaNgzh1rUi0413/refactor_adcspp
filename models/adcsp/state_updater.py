"""Explicit dynamic feature updater for AdCSPP user state.

The updater is the single observable-state mutation point.  The latent
transition remains trainable in ``AdCSPPModel``; this class owns sequence
append operations, counters, and last-event fields so an event cannot be
counted twice by different call sites.
"""

from __future__ import annotations

from typing import Any

from inputs.adcsp.schema import ExposureContext, UserState


class DynamicStateUpdater:
    def __init__(self, max_sequence_length: int = 20):
        self.max_sequence_length = int(max_sequence_length)

    def _prepend(self, state: UserState, name: str, value: Any, source_feature: str | None = None) -> None:
        """Insert newest event at index 0 (matching reverse-chronological log sequences)."""
        values = list(state.sequence_features.get(name, []))
        sources = list(state.sequence_value_sources.get(name, []))
        if len(sources) < len(values):
            sources.extend([None] * (len(values) - len(sources)))
        elif len(sources) > len(values):
            sources = sources[:len(values)]
        values.insert(0, value)
        sources.insert(0, source_feature)
        state.sequence_features[name] = values[:self.max_sequence_length]
        state.sequence_value_sources[name] = sources[:self.max_sequence_length]

    def apply_exposure(self, state: UserState, context: ExposureContext) -> None:
        dynamic = state.dynamic_features
        dynamic["exposure_count"] = int(dynamic.get("exposure_count", 0)) + 1
        dynamic["last_exposure_slot"] = context.slot_id
        dynamic["last_exposure_timestamp"] = int(context.event_timestamp)

    def apply_click(self, state: UserState, context: ExposureContext) -> None:
        self._prepend(state, "auid_hwdsp_clk_slotid_seq_time_365d", context.slot_id, source_feature="slot_id")
        self._prepend(
            state,
            "auid_hwdsp_clk_ts_seq_time_365d",
            str(int(context.event_timestamp)),
            source_feature="__raw__",
        )
        dynamic = state.dynamic_features
        dynamic["click_count"] = int(dynamic.get("click_count", 0)) + 1
        dynamic["last_click_slot"] = context.slot_id
        dynamic["last_click_timestamp"] = int(context.event_timestamp)

    def apply_no_click(self, state: UserState, context: ExposureContext) -> None:
        if "indu_name" in context.features:
            category = context.features["indu_name"]
            source = "indu_name"
        else:
            category = "unknown"
            source = "__raw__"
        self._prepend(state, "rt_auid_hwdsp_imp_unclk_3rd_indid_seq_time_12h", category, source_feature=source)

    def apply_conversion(self, state: UserState, context: ExposureContext) -> None:
        if "promotion_target" in context.features:
            target = context.features["promotion_target"]
            target_source = "promotion_target"
        else:
            target = "unknown"
            target_source = "__raw__"
        if "crtvid_conversion_target" in context.features:
            event_type = context.features["crtvid_conversion_target"]
            event_source = "crtvid_conversion_target"
        else:
            event_type = target
            event_source = target_source
        self._prepend(state, "auid_hwdsp_conv_slotid_seq_time_365d", context.slot_id, source_feature="slot_id")
        self._prepend(
            state,
            "auid_hwdsp_conv_ts_seq_time_365d",
            str(int(context.event_timestamp)),
            source_feature="__raw__",
        )
        self._prepend(state, "auid_hwdsp_conv_evttyp_seq_time_365d", event_type, source_feature=event_source)
        self._prepend(state, "auid_hwdsp_conv_ocpx_trgt_seq_time_365d", target, source_feature=target_source)
        dynamic = state.dynamic_features
        dynamic["conversion_count"] = int(dynamic.get("conversion_count", 0)) + 1
        dynamic["last_conversion_timestamp"] = int(context.event_timestamp)

    def apply_outcome(
        self,
        state: UserState,
        context: ExposureContext,
        is_click: int,
        is_conversion: int,
        click_timestamp: int | None = None,
        conversion_timestamp: int | None = None,
    ) -> UserState:
        """Apply one exposure and its observed outcome exactly once."""
        self.apply_exposure(state, context)
        if is_click:
            click_context = context if click_timestamp is None else ExposureContext(
                impression_id=context.impression_id,
                event_timestamp=int(click_timestamp),
                slot_id=context.slot_id,
                features=dict(context.features),
            )
            self.apply_click(state, click_context)
        else:
            self.apply_no_click(state, context)
        if is_conversion and is_click:
            conversion_context = context if conversion_timestamp is None else ExposureContext(
                impression_id=context.impression_id,
                event_timestamp=int(conversion_timestamp),
                slot_id=context.slot_id,
                features=dict(context.features),
            )
            self.apply_conversion(state, conversion_context)
        return state

