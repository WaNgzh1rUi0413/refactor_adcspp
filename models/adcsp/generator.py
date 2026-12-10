"""Continuous user-path generation for the AdCSPP behavior model.

The generator does not choose ads.  A request/context sequence is supplied by
the caller (the online platform supplies real requests; the offline fixture
creates them).  Execution delegates to ``UnifiedEventEngine`` with a
``PlannedExposureSource``, sharing the exact same concurrent priority-queue
scheduler, FSM validation, and per-event state transitions as V2 joint
generation.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence

import numpy as np

from inputs.adcsp.schema import ExposureContext, UserProfile, UserState
from models.adcsp.state import UserStateBuilder
from .runtime_utils import ExposureOpportunityGenerator
from .scheduler import (
    GeneratedStep,
    PlannedExposureSource,
    SimulationResult,
    UnifiedEventEngine,
    _truncate_histories,
)

if TYPE_CHECKING:
    from .model import AdCSPPModel


class AdCSPPPathGenerator:
    """Roll out complete paths from a trained AdCSPP model via ``UnifiedEventEngine``."""

    def __init__(
        self,
        model: AdCSPPModel,
        click_window_seconds: int = 30,
        conversion_window_seconds: int = 3600,
        max_sequence_length: int = 20,
        seed: int = 42,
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
        self.last_result: Optional[SimulationResult] = None

    def simulate(
        self,
        state: UserState,
        contexts: Iterable[ExposureContext],
        sample: bool = True,
        rng: Optional[np.random.Generator] = None,
        horizon_timestamp: Optional[int] = None,
        max_events: Optional[int] = None,
    ) -> SimulationResult:
        """Run a planned exposure sequence through the unified concurrent scheduler."""
        source = PlannedExposureSource(contexts, horizon_timestamp=horizon_timestamp)
        result = self.engine.run(
            state,
            source,
            sample=sample,
            rng=rng,
            max_events=max_events,
        )
        self.last_result = result
        return result

    def rollout(
        self,
        state: UserState,
        contexts: Iterable[ExposureContext],
        sample: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> List[GeneratedStep]:
        """Generate one continuous path from a supplied request sequence.

        ``state`` is copied before the first step.  Every returned step keeps
        both snapshots, which makes the state refresh and event constraints
        directly testable without any intermediate files.
        """
        return self.simulate(state, contexts, sample=sample, rng=rng).steps

    def generate(
        self,
        state: Optional[UserState] = None,
        prior=None,
        num_steps: Optional[int] = None,
        start_timestamp: Optional[int] = None,
        user_id: Optional[str] = None,
        sample: bool = True,
        first_step_at_start: bool = False,
        max_timestamp: Optional[int] = None,
        planned_timestamps: Optional[Sequence[int]] = None,
    ) -> List[GeneratedStep]:
        """Generate contexts and outcomes from a learned traffic prior.

        A prior is mandatory when contexts are not supplied.  This prevents a
        silent fallback to hand-written feature rules and makes the dependency
        on real training data explicit.
        """
        if prior is None:
            raise ValueError("AdCSPPPathGenerator.generate requires a fitted AdCSPPFlowPrior")
        if state is None:
            profile, initial_features = prior.sample_profile_with_history(user_id=user_id)
            # The prior carries the observed user's long-term values and
            # core sequence state, so generation starts from a real history
            # rather than an empty synthetic profile.
            state = UserStateBuilder.build(
                profile,
                aggregate_features=initial_features,
                latent_dim=self.model.latent_dim,
            )
        else:
            profile = UserProfile(
                user_id=state.user_id,
                features=dict(state.static_features.get("features", state.static_features)),
            )
        timestamp = int(start_timestamp if start_timestamp is not None else state.last_update_timestamp)
        if timestamp <= 0:
            raise ValueError("generate requires a positive start_timestamp or state.last_update_timestamp")
        if num_steps is None:
            num_steps = prior.sample_path_length()
        opportunity_generator = ExposureOpportunityGenerator(prior)
        contexts = []
        previous = None
        seen_imp_ids: set[str] = set()
        planned = [int(t) for t in planned_timestamps] if planned_timestamps else None
        for step_idx in range(int(num_steps)):
            if planned is not None and step_idx < len(planned):
                next_ts = planned[step_idx]
                if step_idx > 0 and next_ts < timestamp:
                    next_ts = timestamp
                if max_timestamp is not None and step_idx > 0 and next_ts > int(max_timestamp):
                    break
                timestamp = next_ts
                request = prior.sample_context(profile, timestamp, previous_context=previous)
            elif step_idx == 0 and first_step_at_start:
                request = prior.sample_context(profile, timestamp, previous_context=None)
            else:
                next_ts = int(timestamp) + int(prior.sample_gap())
                if max_timestamp is not None and step_idx > 0 and next_ts > int(max_timestamp):
                    break
                timestamp = next_ts
                request = prior.sample_context(profile, timestamp, previous_context=previous)
            imp_id = str(request.impression_id)
            if imp_id in seen_imp_ids:
                imp_id = f"{imp_id}_s{step_idx}"
                request = replace(request, impression_id=imp_id)
            seen_imp_ids.add(imp_id)
            contexts.append(request)
            previous = request
        return self.rollout(state, contexts, sample=sample)


