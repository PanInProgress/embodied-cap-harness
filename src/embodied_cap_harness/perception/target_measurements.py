"""Measured targets independent of persistent entity association."""
import numpy as np

MAX_TARGET_UNCERTAINTY_M=.02

def measurement_quality(record):
    if record.get('cross_view_valid') is False:
        return dict(valid=False,uncertainty_m=record.get('uncertainty_m'),max_uncertainty_m=MAX_TARGET_UNCERTAINTY_M,
                    reason='cross_view_mask_or_depth_conflict')
    sigma=record.get('uncertainty_m',float('inf'))
    valid=isinstance(sigma,(int,float,np.floating)) and np.isfinite(sigma) and 0<=sigma<=MAX_TARGET_UNCERTAINTY_M
    return dict(valid=bool(valid),uncertainty_m=sigma,max_uncertainty_m=MAX_TARGET_UNCERTAINTY_M,
        reason='' if valid else 'target_measurement_uncertainty_exceeded')

def target_continuity(world,previous_ref,current_ref):
    """Necessary spatial consistency for reidentifying a stationary part.

    Large unmodelled motion requires a high-level identity decision; a fresh
    depth-supported point alone is not proof that it is the previous target.
    """
    old=world.target_measurements.get(previous_ref);new=world.target_measurements.get(current_ref)
    if old is None or new is None:return dict(valid=False,reason='continuity_reference_missing')
    expected=old['position']
    if old.get('association',{}).get('part_id') is not None:
        tracked=resolve_measurement(world,previous_ref)
        if tracked['status']=='localized':expected=tracked['position']
    distance=float(np.linalg.norm(np.asarray(new['position'])-expected))
    uncertainty=np.hypot(old.get('uncertainty_m',.004),new.get('uncertainty_m',.004))
    limit=float(max(.025,3*uncertainty))
    return dict(valid=distance<=limit,reason='' if distance<=limit else 'reidentified_target_geometry_mismatch',
        previous_target_ref=previous_ref,current_target_ref=current_ref,
        displacement_m=distance,stationary_consistency_limit_m=limit,
        scope='spatial_consistency_prerequisite;not_independent_semantic_identity_proof')

def measure_mask(world,frame,mask,query):
    valid=np.asarray(mask,bool)&~frame.self_mask&~frame.uncertain_mask&np.isfinite(frame.depth)&(frame.depth>.05)&(frame.depth<5)
    v,u=np.where(valid)
    if len(u)<8:return None
    z=frame.depth[v,u];inverse=np.linalg.inv(frame.world_to_pixel)
    points=(np.c_[u*z,v*z,z,np.ones(len(z))]@inverse.T)[:,:3]
    center=np.median(points,axis=0)
    anchor=points[np.argmin(np.linalg.norm(points-center,axis=1))]
    covariance=np.cov(points.T);values,vectors=np.linalg.eigh(covariance)
    normal=vectors[:,0]
    if np.dot(normal,inverse[:3,3]-anchor)<0:normal=-normal
    stable=bool(values[1]>1e-10 and values[0]<.5*values[1])
    with world._lock:
        registry=world.target_measurements
        world._next_measurement+=1
        ref='target-'+str(world._next_measurement)
        record=dict(target_ref=ref,measurement_id=ref,query=query,frame='world',
            observation_id=frame.observation_id,camera_id=frame.camera_id,step=frame.step,
            timestamp=frame.timestamp,world_revision=world.snapshot().version,
            camera_position=inverse[:3,3].tolist(),
            position=anchor.tolist(),normal=normal.tolist() if stable else None,
            normal_valid=stable,uncertainty_m=float(max(.004,np.sqrt(max(values[0],0)))),
            points=points[np.linspace(0,len(points)-1,min(128,len(points)),dtype=int)].tolist(),
            depth_support=len(points),association=dict(status='unassociated',entity_id=None,part_id=None))
        registry[ref]=record
        while len(registry)>256:registry.pop(next(iter(registry)))
        return dict(record)

def resolve_measurement(world,target_ref):
    with world._lock:
        record=world.target_measurements.get(target_ref)
        if record is None:return dict(status='unknown_target',reason='unknown_target_ref')
        geometric_support=False
        if record.get('geometry_record_id') is not None:
            uid=record['geometry_record_id']
            if uid in world.episode_records.invalid:return dict(record,status='stale_evidence',reason='geometry_source_rejected')
            current={f.observation_id for f in world.latest_observations()}
            geometric_support=bool(set(record.get('geometry_source_ids',[]))<=current and record.get('geometry_source_ids'))
        quality=measurement_quality(record)
        if not quality['valid']:
            return dict(record,status='geometry_insufficient',reason=quality['reason'],max_uncertainty_m=quality['max_uncertainty_m'])
        snap=world.snapshot();association=record['association']
        position=record['position'];normal=record['normal'];timestamp=record['timestamp']
        if association.get('part_id') is not None:
            resolved=world.resolve_part(association['part_id'])
            if resolved['verdict']!='supported':return dict(record,status='stale_evidence',reason=resolved['reason'])
            part=resolved['part']
            offset=association.get('measurement_offset')
            if offset is None:
                if part.observed_step!=record['step']:
                    return dict(record,status='stale_evidence',reason='target_binding_offset_missing')
                offset=(np.asarray(record['position'])-part.position).tolist()
                association['measurement_offset']=offset
                association['binding_normal']=list(part.normal)
            reference_normal=np.asarray(association.get('binding_normal',part.normal))
            if np.dot(reference_normal,part.normal)<np.cos(np.deg2rad(20)):
                return dict(record,status='stale_evidence',reason='target_binding_rotation_requires_reobservation')
            position=np.asarray(part.position)+np.asarray(offset)
            timestamp=snap.observations[part.support_ids[-1]]['timestamp']
            if association.get('status')=='bound':
                parent=snap.entities.get(association.get('entity_id'))
                if parent is None or parent.identity_revision!=association.get('identity_revision'):
                    return dict(record,status='ambiguous',reason='identity_revision_changed')
        points=np.array([position])
        evidence=np.array([frame.classify(points)[0] for frame in snap.current])
        age=snap.timestamp-timestamp
        if age<0 or age>2. or not (np.any(evidence==2) or geometric_support) or np.any(evidence==1):
            return dict(record,status='stale_evidence',reason='target_requires_current_reobservation',
                currentness_diagnostic=dict(source_observation_id=record['observation_id'],age_seconds=float(age),
                    max_age_seconds=2.,age_invalid=bool(age<0 or age>2.),
                    no_current_surface_support=bool(not (np.any(evidence==2) or geometric_support)),
                    free_space_conflict=bool(np.any(evidence==1)),
                    views=[f.explain(points)[0] for f in snap.current]))
        if association.get('status')=='ambiguous':
            return dict(record,status='ambiguous',reason='identity_ambiguous')
        if association.get('status')=='bound':
            result=world.resolve_part(association['part_id'])
            if result['verdict']!='supported':return dict(record,status='stale_evidence',reason=result['reason'])
        from embodied_cap_harness.perception.task_grounding import semantics_supported
        ready=semantics_supported(record)
        return dict(record,status='localized',reason='',interaction_ready=bool(ready),
            position=list(position),normal=list(normal) if normal is not None else None,
            world_revision=snap.version)


def register_geometric_target(world,frame,geometry,record_id,query):
    """Register a recomputed alternative measurement; no semantic identity or contact claim."""
    uncertainty=geometry['quality']['uncertainty_m']
    if not np.isfinite(uncertainty) or uncertainty>MAX_TARGET_UNCERTAINTY_M:
        raise ValueError('alternative measurement uncertainty exceeds coarse localization requirement')
    normal=geometry.get('normal')
    if normal is not None:
        normal=np.asarray(normal,float);normal/=np.linalg.norm(normal)
        if np.dot(normal,np.linalg.inv(frame.world_to_pixel)[:3,3]-geometry['position'])<0:normal=-normal
        normal=normal.tolist()
    with world._lock:
        world._next_measurement+=1;ref='target-'+str(world._next_measurement)
        result=dict(target_ref=ref,measurement_id=ref,query=query,frame='world',
            observation_id=frame.observation_id,camera_id=frame.camera_id,step=frame.step,timestamp=frame.timestamp,
            world_revision=world.snapshot().version,camera_position=np.linalg.inv(frame.world_to_pixel)[:3,3].tolist(),
            position=list(geometry['position']),normal=normal,normal_valid=normal is not None,
            uncertainty_m=float(uncertainty),points=[list(geometry['position'])],depth_support=0,
            geometry_record_id=record_id,geometry_source_ids=geometry['observation_ids'],geometry_method=geometry['method'],
            association=dict(status='unassociated',entity_id=None,part_id=None))
        world.target_measurements[ref]=result
        return dict(result)

def promote_measurement(world,target_ref):
    """Create a measured geometric part, without inventing an entity identity."""
    from embodied_cap_harness.world.world_types import Surface
    result=resolve_measurement(world,target_ref)
    if result['status']!='localized':return result
    if not result.get('interaction_ready'):
        return dict(result,status='ambiguous',reason='task_identity_and_part_not_verified')
    association=result['association']
    if association.get('part_id') is not None:return dict(result,part_id=association['part_id'])
    if not result.get('normal_valid'):return dict(result,reason='target_normal_unconfirmed')
    with world._lock:
        sid=world._next_surface;world._next_surface+=1
        surface=Surface(sid,tuple(result['position']),tuple(result['normal']),1,
            (result['observation_id'],),result['step'],result['uncertainty_m'],None)
        world._surfaces[sid]=surface
        world._cells[tuple(np.floor(np.asarray(surface.position)/world.resolution).astype(int))].append(sid)
        part=world.create_part(surface.position,None)
        # Geometry reference only. No association with a named entity is implied.
        world.target_measurements[target_ref]['association']=dict(status='unassociated',entity_id=None,part_id=part.part_id,
            measurement_offset=(np.asarray(result['position'])-part.point).tolist(),binding_normal=part.normal.tolist())
        return dict(result,part_id=part.part_id)
