"""Autonomous exposure and candidate generation over the unified event engine."""

from __future__ import annotations

from typing import Optional, Sequence

from inputs.adcsp.schema import UserState
from .runtime_utils import CandidateMasker
from .scheduler import (
    AutonomousExposureSource,
    JointGeneratedEvent,
    SimulationResult,
    UnifiedEventEngine,
    _candidate_context,
)


class JointTrafficGenerator:
    """Generate a complete path with autonomous opportunities and candidates via ``UnifiedEventEngine``."""

    def __init__(
        self,
        model,
        click_window_seconds: int = 30,
        conversion_window_seconds: int = 3600,
        seed: int = 42,
        max_sequence_length: int = 20,
    ):
        self.model = model
        self.click_window_seconds = int(click_window_seconds)
        self.conversion_window_seconds = int(conversion_window_seconds)
        self.max_sequence_length = int(max_sequence_length)
        self.engine = UnifiedEventEngine(
            model,
            click_window_seconds=self.click_window_seconds,
            conversion_window_seconds=self.conversion_window_seconds,
            max_sequence_length=self.max_sequence_length,
            seed=seed,
        )
        self.rng = self.engine.rng
        self.event_generator = self.engine.event_generator
        self.masker = CandidateMasker()
        self.last_result: Optional[SimulationResult] = None

    def simulate(
        self,
        state: UserState,
        candidates: Sequence,
        start_timestamp: int,
        horizon_seconds: int,
        *,
        policy_embedding=None,
        valid_mask=None,
        mask_constraints=None,
        sample: bool = True,
        max_events: int = 10000,
    ) -> SimulationResult:
        """Run autonomous traffic simulation through the unified concurrent scheduler."""
        source = AutonomousExposureSource(
            candidates,
            start_timestamp=start_timestamp,
            horizon_seconds=horizon_seconds,
            policy_embedding=policy_embedding,
            valid_mask=valid_mask,
            mask_constraints=mask_constraints,
            masker=self.masker,
        )
        result = self.engine.run(
            state,
            source,
            sample=sample,
            rng=self.rng,
            max_events=max_events,
        )
        self.last_result = result
        return result

    def generate(
        self,
        state: UserState,
        candidates: Sequence,
        start_timestamp: int,
        horizon_seconds: int,
        *,
        policy_embedding=None,
        valid_mask=None,
        mask_constraints=None,
        sample: bool = True,
        max_events: int = 10000,
    ) -> list[dict]:
        return self.simulate(
            state,
            candidates,
            start_timestamp=start_timestamp,
            horizon_seconds=horizon_seconds,
            policy_embedding=policy_embedding,
            valid_mask=valid_mask,
            mask_constraints=mask_constraints,
            sample=sample,
            max_events=max_events,
        ).events

