"""AdCSPP online conditional behavior model (lazy exports to keep CPU workers TF-free)."""

from __future__ import annotations

import importlib

_EXPORTS = {
    "AdCSPPModel": ".model",
    "FastAdCSPPModel": ".fast_inference",
    "export_compiled_weights": ".fast_inference",
    "AdCSPPPathGenerator": ".generator",
    "GeneratedStep": ".generator",
    "AdCSPPFlowPrior": ".flow_prior",
    "UserStateBuilder": ".state",
    "DynamicStateUpdater": ".state_updater",
    "FiniteStateMachine": ".fsm",
    "EventLedger": ".fsm",
    "HierarchicalEventGenerator": ".event_generator",
    "ExposureOpportunityGenerator": ".runtime_utils",
    "ExposureOpportunityHead": ".opportunity",
    "AdSelectionHead": ".heads",
    "CandidateMasker": ".runtime_utils",
    "CandidateSelectionTrainer": ".heads",
    "JointEventScheduler": ".scheduler",
    "ScheduledEvent": ".scheduler",
    "UnifiedEventEngine": ".scheduler",
    "PlannedExposureSource": ".scheduler",
    "AutonomousExposureSource": ".scheduler",
    "SimulationResult": ".scheduler",
    "JointTrafficGenerator": ".joint_generator",
    "JointGeneratedEvent": ".joint_generator",
    "DynamicStateTransition": ".state_transition",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


