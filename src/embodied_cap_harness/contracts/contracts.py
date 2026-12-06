"""Serializable contracts shared by perception and execution support.

These describe evidence and capability, not semantic identity or task success.
"""
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass(frozen=True)
class ProposalAssessment:
    part_id: str
    slot_id: Any
    step: int
    status: str
    condition: str
    measurements: dict = field(default_factory=dict)
    required_capability: str = ''

    def to_dict(self):
        from embodied_cap_harness.contracts.execution_contract import execution_assessment
        result=asdict(self)
        if self.status=='needs_observation':reason='path_evidence_insufficient'
        elif self.status=='blocked' and self.condition=='part_update_unavailable':reason='part_unsupported'
        elif self.status=='blocked':reason='path_blocked'
        else:reason=self.condition
        result['assessment']=execution_assessment(False,reason)
        result['assessment']['required_capability']=self.required_capability
        result['assessment']['note']='Proposal assessment is not an executable motion permission.'
        return result


@dataclass(frozen=True)
class ObservationNeed:
    need_id: str
    target_ref: str
    step: int
    missing_property: str = 'occupancy'
    # Region is represented by the corridor endpoints, not an executable pose.
    start: tuple = ()
    target: tuple = ()

    def to_dict(self):
        return asdict(self)
