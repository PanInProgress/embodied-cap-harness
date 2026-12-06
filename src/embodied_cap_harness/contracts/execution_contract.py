"""Shared evidence leases and execution feedback; no simulator dependency."""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class EvidenceDependency:
    world_revision: int
    timestamp: float
    change_count: int
    support_ids: tuple = ()
    entity_identities: tuple = ()
    part_revisions: tuple = ()
    region: tuple = ()
    robot_step: object = None
    surface_ids: tuple = ()

    def as_dict(self):return asdict(self)


def capture_dependency(snapshot, support_ids=(), entity_ids=(), part_ids=(), region=(), robot=False):
    from embodied_cap_harness.world.grid_surfaces import region_surfaces
    entities=set(entity_ids)
    for uid in part_ids:
        part=snapshot.parts[uid]
        if part.parent_id is not None:entities.add(part.parent_id)
    if region:
        bounds=np.asarray(region,float)
        if bounds.shape!=(2,3) or not np.all(np.isfinite(bounds)) or np.any(bounds[0]>bounds[1]):
            raise ValueError('invalid dependency region')
        region=tuple(map(tuple,bounds.tolist()))
    if any(uid not in snapshot.observations for uid in support_ids):raise ValueError('unknown evidence')
    return EvidenceDependency(snapshot.version,snapshot.timestamp,len(snapshot.changes),tuple(support_ids),
        tuple((uid,snapshot.entities[uid].identity_revision) for uid in sorted(entities)),
        tuple((uid,snapshot.parts[uid].revision) for uid in part_ids),tuple(region),
        snapshot.robot.step if robot and snapshot.robot is not None else None,
        tuple(s.surface_id for s in region_surfaces(snapshot.surfaces,*region)) if region else ())


def validate_dependency(dependency,snapshot):
    """Historical evidence survives; its current applicability may expire."""
    d=dependency;reasons=[]
    if snapshot.version<d.world_revision or len(snapshot.changes)<d.change_count:
        reasons.append('snapshot_precedes_dependency')
    if any(uid not in snapshot.observations for uid in d.support_ids):reasons.append('missing_evidence')
    for uid,revision in d.entity_identities:
        e=snapshot.entities.get(uid)
        if e is None or e.identity_revision!=revision or e.status in ('removed','ambiguous'):
            reasons.append('identity_invalid')
    for uid,revision in d.part_revisions:
        p=snapshot.parts.get(uid)
        if p is None or p.revision!=revision or p.status not in ('tracked','remembered'):
            reasons.append('part_geometry_changed')
    if d.region:
        from embodied_cap_harness.world.grid_surfaces import region_surfaces
        low,high=np.asarray(d.region)
        if any(np.all(np.asarray(c.high)>=low) and np.all(np.asarray(c.low)<=high)
               for c in snapshot.changes[d.change_count:]):reasons.append('region_changed')
        if any(s.surface_id not in d.surface_ids for s in region_surfaces(snapshot.surfaces,low,high)):
            reasons.append('new_surface_in_region')
    if d.robot_step is not None and (snapshot.robot is None or snapshot.robot.step!=d.robot_step):
        reasons.append('robot_state_changed')
    return dict(valid=not reasons,reasons=sorted(set(reasons)),world_revision=snapshot.version,
                evaluated_revision=d.world_revision,historical_evidence_retained=True,
                requires_current_geometry_check=True)


def execution_assessment(ok=False,reason='',layer='',available_recoveries=()):
    """Conservative classification; a budget exit never proves obstruction."""
    r=reason.lower();available=set(available_recoveries)
    desired=[]
    if ok:status='completed'
    elif any(x in r for x in ('capability_missing','missing_action_capability','not_implemented','backend_unavailable','unsupported_control')):
        status='capability_missing'
    elif any(x in r for x in ('ambiguous','identity_invalid','unknown_part','unknown_candidate','slot_not_found','part_removed','part_invalid')):
        status='identity_unresolved';desired=['reobserve']
    elif any(x in r for x in ('unknown','occlud','stale','evidence','perception','revalidation','part_unsupported','part_geometry_changed','region_changed')):
        status='evidence_insufficient';desired=['observe_path','reobserve']
    elif any(x in r for x in ('collision','blocked','occupied','joint_limit','constraint_violated')):
        status='blocked'
    elif any(x in r for x in ('invalid','param','budget','timeout','not_found','unreachable')):
        status='planning_or_input_failure'
    else:status='execution_unconfirmed'
    recovery=[name for name in desired if name in available]
    return dict(status=status,reason_code=reason,failure_layer=str(layer),
        available_recoveries=recovery,
        next_action='continue' if ok else 'local_recovery' if recovery else 'stop_and_report',
        requires_high_level_decision=not ok and not recovery,
        current_execution_authorized=False,
        note='Completion is a historical result; every subsequent motion requires fresh checks.')
