"""Unified timestamp-ordered event scheduling engine for V1 and V2 trajectories."""

from __future__ import annotations

import heapq
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from inputs.adcsp.schema import ExposureContext, UserState
from .event_generator import HierarchicalEventGenerator
from .fsm import FiniteStateMachine
from .runtime_utils import CandidateMasker, sample_exposure_wait
from .state_updater import DynamicStateUpdater


@dataclass(order=True)
class ScheduledEvent:
    timestamp: int
    sequence: int
    event_type: str = field(compare=False)
    impression_id: str | None = field(default=None, compare=False)
    payload: Any = field(default=None, compare=False)


class JointEventScheduler:
    """Stable queue for exposure, click, conversion, and expiry events."""

    def __init__(self):
        self._queue: list[ScheduledEvent] = []
        self._sequence = 0

    def schedule(self, event_type: str, timestamp: int, payload=None, impression_id: str | None = None) -> ScheduledEvent:
        event = ScheduledEvent(int(timestamp), self._sequence, str(event_type), impression_id, payload)
        self._sequence += 1
        heapq.heappush(self._queue, event)
        return event

    def has_pending(self) -> bool:
        return bool(self._queue)

    def peek(self) -> ScheduledEvent:
        if not self._queue:
            raise IndexError("event scheduler is empty")
        return self._queue[0]

    def pop(self) -> ScheduledEvent:
        if not self._queue:
            raise IndexError("event scheduler is empty")
        return heapq.heappop(self._queue)

    def run_until(self, end_timestamp: int, handler: Callable[[ScheduledEvent], Any]) -> list[Any]:
        results = []
        while self._queue and self._queue[0].timestamp <= int(end_timestamp):
            results.append(handler(self.pop()))
        return results


@dataclass(frozen=True)
class GeneratedStep:
    user_id: str
    timestamp: int
    context: ExposureContext
    click_probability: float
    conversion_probability: float
    is_click: int
    is_conversion: int
    state_before: UserState
    state_after: UserState
    events: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return an in-memory platform-neutral result; no file serialization."""
        return {
            "user_id": self.user_id,
            "timestamp": self.timestamp,
            "context": self.context.to_dict(),
            "click_probability": self.click_probability,
            "conversion_probability": self.conversion_probability,
            "is_click": self.is_click,
            "is_conversion": self.is_conversion,
            "state_before": self.state_before,
            "state_after": self.state_after,
            "events": self.events,
        }


@dataclass(frozen=True)
class JointGeneratedEvent:
    user_id: str
    event_type: str
    timestamp: int
    impression_id: str
    click_id: str | None = None
    slot_id: str | None = None
    ad_id: str | None = None
    click_probability: float | None = None
    conversion_probability: float | None = None
    selected_candidate_index: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimulationResult:
    """Unified output emitted by ``UnifiedEventEngine`` for both V1 and V2."""

    steps: List[GeneratedStep]
    events: List[dict]
    final_state: UserState
    fsm: FiniteStateMachine


def _candidate_context(candidate, timestamp: int, impression_id: str) -> ExposureContext:
    if isinstance(candidate, ExposureContext):
        return replace(candidate, impression_id=impression_id, event_timestamp=int(timestamp))
    if isinstance(candidate, Mapping):
        values = dict(candidate)
        features = dict(values.get("features", {}) or {})
        features.update(
            {
                key: value
                for key, value in values.items()
                if key not in {"features", "impression_id", "event_timestamp", "slot_id"}
            }
        )
        return ExposureContext(
            impression_id=impression_id,
            event_timestamp=int(timestamp),
            slot_id=str(values.get("slot_id", features.get("slot_id", "unknown"))),
            features=features,
        )
    raise TypeError("candidate must be ExposureContext or mapping")


def _truncate_histories(state: UserState, max_len: int) -> None:
    for name, values in list(state.sequence_features.items()):
        if isinstance(values, list):
            state.sequence_features[name] = values[:max_len]
    for name, sources in list(state.sequence_value_sources.items()):
        if isinstance(sources, list):
            state.sequence_value_sources[name] = sources[:max_len]


class PlannedExposureSource:
    """V1 exposure source: pre-schedules externally supplied or prior-sampled contexts."""

    def __init__(self, contexts: Iterable[ExposureContext], horizon_timestamp: Optional[int] = None):
        self.contexts = list(contexts)
        self.horizon_timestamp = int(horizon_timestamp) if horizon_timestamp is not None else None

    def initialize(self, scheduler: JointEventScheduler) -> None:
        for context in self.contexts:
            scheduler.schedule(
                "EXPOSURE",
                int(context.event_timestamp),
                payload=context,
                impression_id=str(context.impression_id),
            )


class AutonomousExposureSource:
    """V2 exposure source: autonomously schedules opportunities and selects ads."""

    def __init__(
        self,
        candidates: Sequence,
        start_timestamp: int,
        horizon_seconds: int,
        *,
        policy_embedding=None,
        valid_mask=None,
        mask_constraints: Optional[Mapping[str, Any]] = None,
        masker: Optional[CandidateMasker] = None,
    ):
        self.candidates = list(candidates)
        if not self.candidates:
            raise ValueError("joint generation requires a non-empty candidate pool")
        if int(horizon_seconds) <= 0:
            raise ValueError("horizon_seconds must be positive")
        self.start_timestamp = int(start_timestamp)
        self.horizon_timestamp = self.start_timestamp + int(horizon_seconds)
        self.policy_embedding = policy_embedding
        self.valid_mask = valid_mask
        self.mask_constraints = dict(mask_constraints) if mask_constraints else None
        self.masker = masker or CandidateMasker()
        self._opportunity_index = 0

    def initialize(self, scheduler: JointEventScheduler) -> None:
        scheduler.schedule("EXPOSURE_OPPORTUNITY", self.start_timestamp)

    def resolve_opportunity(
        self,
        model,
        state: UserState,
        timestamp: int,
    ) -> tuple[ExposureContext, int]:
        mask = self.valid_mask
        if mask is None:
            if self.mask_constraints:
                mask = self.masker.mask(self.candidates, **self.mask_constraints)
            else:
                mask = np.ones((len(self.candidates),), dtype=bool)
        selected_index, _, _ = model.select_candidate(
            state,
            self.candidates,
            policy_embedding=self.policy_embedding,
            valid_mask=mask,
        )
        impression_id = f"joint:{state.user_id}:{self._opportunity_index}"
        self._opportunity_index += 1
        context = _candidate_context(self.candidates[selected_index], timestamp, impression_id)
        return context, int(selected_index)

    def schedule_next_opportunity(
        self,
        scheduler: JointEventScheduler,
        model,
        state: UserState,
        context: ExposureContext,
        timestamp: int,
        rng: np.random.Generator,
    ) -> None:
        rate = model.exposure_opportunity_rate(state, context, policy_embedding=self.policy_embedding)
        remaining = max(1, self.horizon_timestamp - int(timestamp))
        next_timestamp = int(timestamp) + sample_exposure_wait(rate, rng, max_wait_seconds=remaining)
        if next_timestamp <= self.horizon_timestamp:
            scheduler.schedule("EXPOSURE_OPPORTUNITY", next_timestamp)


@dataclass
class _PendingStep:
    user_id: str
    timestamp: int
    context: ExposureContext
    click_probability: float
    conversion_probability: float
    is_click: int
    is_conversion: int
    state_before: UserState
    state_after: UserState
    events: List[dict] = field(default_factory=list)

    def finalize(self) -> GeneratedStep:
        return GeneratedStep(
            user_id=self.user_id,
            timestamp=self.timestamp,
            context=self.context,
            click_probability=self.click_probability,
            conversion_probability=self.conversion_probability,
            is_click=self.is_click,
            is_conversion=self.is_conversion,
            state_before=self.state_before,
            state_after=self.state_after,
            events=list(self.events),
        )


class UnifiedEventEngine:
    """Single concurrent event-time simulation engine shared by V1 and V2.

    Both conditional path rollout (``PlannedExposureSource``) and autonomous
    joint traffic generation (``AutonomousExposureSource``) run through the
    same priority queue (``JointEventScheduler``), FSM enforcement, per-event
    state transition, and trajectory/event recording.
    """

    def __init__(
        self,
        model,
        click_window_seconds: int = 30,
        conversion_window_seconds: int = 3600,
        max_sequence_length: int = 20,
        seed: int = 42,
    ):
        self.model = model
        self.click_window_seconds = int(click_window_seconds)
        self.conversion_window_seconds = int(conversion_window_seconds)
        self.max_sequence_length = int(max_sequence_length)
        self.rng = np.random.default_rng(seed)
        self.event_generator = HierarchicalEventGenerator(
            model, self.click_window_seconds, self.conversion_window_seconds, seed=seed
        )
        self._fallback_updater = DynamicStateUpdater(max_sequence_length=self.max_sequence_length)

    def _transition_event(
        self,
        state: UserState,
        context: ExposureContext,
        event_type: str,
        timestamp: int,
    ) -> UserState:
        if hasattr(self.model, "transition_event"):
            next_state = self.model.transition_event(state, context, event_type, timestamp)
        else:
            # Backward-compatible per-event update for lightweight models or
            # test doubles that only implement the legacy transition_state API.
            next_state = state.clone()
            event_upper = str(event_type).upper()
            if event_upper == "EXPOSURE":
                self._fallback_updater.apply_exposure(next_state, context)
            elif event_upper == "CLICK":
                self._fallback_updater.apply_click(next_state, context)
            elif event_upper == "CONVERSION":
                self._fallback_updater.apply_conversion(next_state, context)
            elif event_upper == "NO_CLICK_EXPIRED":
                self._fallback_updater.apply_no_click(next_state, context)
            next_state.last_update_timestamp = int(timestamp)
        _truncate_histories(next_state, self.max_sequence_length)
        return next_state

    @staticmethod
    def _ad_id(context: ExposureContext) -> str:
        return str(context.features.get("ad_id", context.features.get("adid", "unknown")))

    def run(
        self,
        state: UserState,
        exposure_source: PlannedExposureSource | AutonomousExposureSource,
        *,
        sample: bool = True,
        rng: Optional[np.random.Generator] = None,
        max_events: Optional[int] = None,
    ) -> SimulationResult:
        current = state.clone()
        if hasattr(self.model, "clear_caches"):
            self.model.clear_caches()
        random = rng or self.rng
        scheduler = JointEventScheduler()
        exposure_source.initialize(scheduler)
        fsm = FiniteStateMachine(self.click_window_seconds, self.conversion_window_seconds)
        horizon = getattr(exposure_source, "horizon_timestamp", None)

        contexts: dict[str, ExposureContext] = {}
        pending_steps: dict[str, _PendingStep] = {}
        step_order: list[str] = []
        generated_events: list[dict] = []
        processed = 0

        while scheduler.has_pending() and (max_events is None or processed < int(max_events)):
            event = scheduler.pop()
            processed += 1
            if horizon is not None and event.timestamp > horizon:
                break

            if event.event_type in {"EXPOSURE", "EXPOSURE_OPPORTUNITY"}:
                selected_index: int | None = None
                if event.event_type == "EXPOSURE_OPPORTUNITY":
                    assert isinstance(exposure_source, AutonomousExposureSource)
                    context, selected_index = exposure_source.resolve_opportunity(
                        self.model, current, event.timestamp
                    )
                else:
                    context = event.payload

                impression_id = str(context.impression_id)
                contexts[impression_id] = context
                state_before = current.clone()

                fsm.register_exposure(context)
                exposure_record = asdict(fsm.ledger.events[-1])
                outcome = self.event_generator.generate(state_before, context, sample=sample, rng=random)
                current = self._transition_event(current, context, "EXPOSURE", int(context.event_timestamp))

                pending = _PendingStep(
                    user_id=current.user_id,
                    timestamp=int(context.event_timestamp),
                    context=context,
                    click_probability=outcome.click_probability,
                    conversion_probability=outcome.conversion_probability,
                    is_click=outcome.is_click,
                    is_conversion=outcome.is_conversion,
                    state_before=state_before,
                    state_after=current.clone(),
                    events=[exposure_record],
                )
                pending_steps[impression_id] = pending
                step_order.append(impression_id)

                generated_events.append(
                    JointGeneratedEvent(
                        current.user_id,
                        "EXPOSURE",
                        int(context.event_timestamp),
                        impression_id,
                        slot_id=context.slot_id,
                        ad_id=self._ad_id(context),
                        click_probability=outcome.click_probability,
                        conversion_probability=outcome.conversion_probability,
                        selected_candidate_index=selected_index,
                    ).to_dict()
                )

                if outcome.is_click:
                    click_ts = int(outcome.click_timestamp if outcome.click_timestamp is not None else context.event_timestamp)
                    scheduler.schedule("CLICK", click_ts, impression_id=impression_id)
                    if outcome.is_conversion:
                        conv_ts = int(outcome.conversion_timestamp if outcome.conversion_timestamp is not None else click_ts)
                        scheduler.schedule("CONVERSION", conv_ts, impression_id=impression_id)
                    else:
                        scheduler.schedule(
                            "CONVERSION_EXPIRED",
                            click_ts + self.conversion_window_seconds,
                            impression_id=impression_id,
                        )
                else:
                    scheduler.schedule(
                        "NO_CLICK_EXPIRED",
                        int(context.event_timestamp) + self.click_window_seconds,
                        impression_id=impression_id,
                    )

                if event.event_type == "EXPOSURE_OPPORTUNITY":
                    assert isinstance(exposure_source, AutonomousExposureSource)
                    exposure_source.schedule_next_opportunity(
                        scheduler, self.model, current, context, int(context.event_timestamp), random
                    )
                continue

            impression_id = str(event.impression_id)
            context = contexts.get(impression_id)
            if context is None:
                raise ValueError(f"event {event.event_type} references unknown impression {event.impression_id}")
            event_context = replace(context, event_timestamp=event.timestamp)
            ad_id = self._ad_id(context)
            pending = pending_steps[impression_id]

            if event.event_type == "CLICK":
                click = fsm.record_click(event_context)
                current = self._transition_event(current, event_context, "CLICK", event.timestamp)
                pending.events.append(asdict(fsm.ledger.events[-1]))
                pending.state_after = current.clone()
                generated_events.append(
                    JointGeneratedEvent(
                        current.user_id,
                        "CLICK",
                        event.timestamp,
                        context.impression_id,
                        click_id=click.click_id,
                        slot_id=context.slot_id,
                        ad_id=ad_id,
                    ).to_dict()
                )
            elif event.event_type == "CONVERSION":
                conversion = fsm.record_conversion(event_context)
                current = self._transition_event(current, event_context, "CONVERSION", event.timestamp)
                pending.events.append(asdict(fsm.ledger.events[-1]))
                pending.state_after = current.clone()
                generated_events.append(
                    JointGeneratedEvent(
                        current.user_id,
                        "CONVERSION",
                        event.timestamp,
                        context.impression_id,
                        click_id=conversion.click_id,
                        slot_id=context.slot_id,
                        ad_id=ad_id,
                    ).to_dict()
                )
            elif event.event_type == "NO_CLICK_EXPIRED":
                fsm.record_no_click(event_context)
                current = self._transition_event(current, event_context, "NO_CLICK_EXPIRED", event.timestamp)
                pending.events.append(asdict(fsm.ledger.events[-1]))
                pending.state_after = current.clone()
                generated_events.append(
                    JointGeneratedEvent(
                        current.user_id,
                        "NO_CLICK_EXPIRED",
                        event.timestamp,
                        context.impression_id,
                        slot_id=context.slot_id,
                        ad_id=ad_id,
                    ).to_dict()
                )
            elif event.event_type == "CONVERSION_EXPIRED":
                expired = fsm.record_conversion_expired(event_context)
                current = self._transition_event(current, event_context, "CONVERSION_EXPIRED", event.timestamp)
                pending.events.append(asdict(fsm.ledger.events[-1]))
                pending.state_after = current.clone()
                generated_events.append(
                    JointGeneratedEvent(
                        current.user_id,
                        "CONVERSION_EXPIRED",
                        event.timestamp,
                        context.impression_id,
                        click_id=expired.click_id,
                        slot_id=context.slot_id,
                        ad_id=ad_id,
                    ).to_dict()
                )

        steps = [pending_steps[impression_id].finalize() for impression_id in step_order]
        return SimulationResult(steps=steps, events=generated_events, final_state=current, fsm=fsm)


