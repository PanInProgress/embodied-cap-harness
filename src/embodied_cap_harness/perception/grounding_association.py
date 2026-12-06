"""Associate a segmentation with an existing, measured WorldService part."""
import numpy as np


def ground_part(world, observation, query, *, parent_id=None, proposed_box=None,target_context=None):
    """Run the deployed visual workers on a pinned RGB-D observation."""
    import json
    import os
    from pathlib import Path
    import subprocess
    from tempfile import TemporaryDirectory
    from PIL import Image

    if observation.rgb is None:
        return {"status": "geometry_insufficient", "reason": "missing_rgb"}
    automatic=proposed_box is None
    parent_box=None
    description=query if not target_context else query+'; exact stage target: '+target_context
    require_parent='drawer' in description.casefold() and any(word in description.casefold() for word in ('knob','handle','front','panel','surface'))
    if require_parent and not automatic:
        return dict(status='geometry_insufficient',reason='parent_front_evidence_required',
            next_action='use_automatic_parent_and_part_grounding',observation_id=observation.observation_id)
    if proposed_box is None:
        from embodied_cap_harness.perception.visual_fallback import propose_box
        audit=[]
        proposed_box,reason=propose_box(observation,description,audit=audit.append,require_parent=require_parent)
        if hasattr(world,'record_semantic_proposals'):world.record_semantic_proposals(observation,audit)
        if proposed_box is None:
            details={}
            if audit and audit[-1].get('raw_response'):
                try:
                    raw=audit[-1]['raw_response'].strip()
                    if raw.startswith(chr(96)*3):raw='\n'.join(raw.splitlines()[1:-1])
                    evidence=json.loads(raw)
                    if isinstance(evidence,list) and len(evidence)==1:evidence=evidence[0]
                    if isinstance(evidence,dict):details['visual_reason']=evidence.get('reason','')
                except (ValueError,TypeError):pass
            return dict(status='not_found' if reason=='no_visual_match' else
                'ambiguous' if reason=='vlm_identity_ambiguous' else 'backend_error',
                reason=reason,source='vlm_sam',observation_id=observation.observation_id,**details)
        if require_parent:
            from embodied_cap_harness.perception.visual_fallback import parse_parent_box
            parent_box=np.asarray(parse_parent_box(audit[-1]['raw_response'],observation.depth.shape[1],observation.depth.shape[0]),float)
    try:box=np.asarray(proposed_box,dtype=float)
    except (TypeError,ValueError):return dict(status='backend_error' if automatic else 'invalid_box',reason='vlm_invalid_box' if automatic else 'invalid_box')
    if box.shape!=(4,) or not np.all(np.isfinite(box)) or np.any(box<0) or np.any(box>1) or np.any(box[:2]>=box[2:]):
        return dict(status='backend_error' if automatic else 'invalid_box',reason='vlm_invalid_box' if automatic else 'invalid_box')
    identity=None
    if parent_box is not None:
        from embodied_cap_harness.perception.target_identity import review_identity
        reviews=[]
        identity=review_identity(observation,description,box,parent_box,reviews.append)
        if hasattr(world,'record_semantic_proposals'):world.record_semantic_proposals(observation,reviews)
        if identity['status']!='verified':
            return dict(status='backend_error' if identity['status']=='backend_error' else 'ambiguous',
                reason='task_entity_identity_unconfirmed',visual_reason=identity['reason'],
                view_need=identity.get('view_need',''),observation_id=observation.observation_id,
                part_box=box.tolist(),parent_box=parent_box.tolist())
    with TemporaryDirectory() as folder:
        rgb, boxes, masks = [Path(folder) / name for name in ("rgb.png", "boxes.json", "masks.npz")]
        Image.fromarray(observation.rgb).save(rgb)
        try:
            height,width=observation.depth.shape
            detections=[dict(label=query,xyxy_pixels=(box*[width,height,width,height]).tolist())]
            if parent_box is not None:detections.append(dict(label='target drawer front face',xyxy_pixels=(parent_box*[width,height,width,height]).tolist()))
            boxes.write_text(json.dumps({"image": str(rgb), "detections": detections}), encoding="utf-8")
            from embodied_cap_harness.runtime.gpu_client import call
            call('semantic',{},kind='sam',output=str(masks),
                 argv=['sam3_box_infer.py',str(boxes),str(masks)])
        except (OSError, subprocess.SubprocessError, RuntimeError):
            return {"status": "backend_error",'reason':'sam_backend_failed'}
        with np.load(masks) as batch:
            indices=batch['detection_indices'] if 'detection_indices' in batch.files else np.zeros(len(batch['masks']),int)
            segmented=select_target_masks(batch['masks'][indices==0],batch['scores'][indices==0],box,observation)
            if parent_box is not None:
                parents=select_target_masks(batch['masks'][indices==1],batch['scores'][indices==1],parent_box,observation)
                if len(parents)!=1:return dict(status='geometry_insufficient',reason='parent_front_segmentation_unresolved',observation_id=observation.observation_id)
                original=len(segmented)
                segmented=filter_parent_parts(segmented,parents[0])
                if original and not segmented:return dict(status='ambiguous',reason='part_not_on_target_front',
                    observation_id=observation.observation_id,part_box=box.tolist(),parent_box=parent_box.tolist(),
                    parent_mask_pixels=int(parents[0].sum()),rejected_part_masks=original,
                    next_action='search_another_view_of_the_same_parent',
                    view_limitation='parent_near_lower_image_boundary' if parent_box[3]>.98 else 'parent_part_mismatch')
            if len(segmented)==1:
                from embodied_cap_harness.perception.target_measurements import measure_mask,measurement_quality
                measured=measure_mask(world,observation,segmented[0],query)
                if measured is None:return dict(status='geometry_insufficient',reason='insufficient_valid_depth')
                quality=measurement_quality(measured)
                if not quality['valid']:return dict(status='geometry_insufficient',reason=quality['reason'],
                    observation_id=observation.observation_id,measurement=measured,
                    uncertainty_m=quality['uncertainty_m'],max_uncertainty_m=quality['max_uncertainty_m'],
                    next_action='obtain_better_surface_view')
                # A geometric cluster is not the semantic drawer confirmed by
                # the review. Without an explicitly grounded parent, do not
                # promote cluster membership into a task-identity dependency.
                binding=bind_part(world,observation,segmented[0],parent_id=parent_id,
                    register=parent_id is not None or not require_parent)
                if require_parent and parent_id is None and binding['status']=='bound':
                    candidate=world.read_part(binding['part_id'])
                    if candidate.parent_id is not None:
                        binding=dict(status='unassociated',reason='geometric_cluster_not_semantic_parent')
                association=dict(status='unassociated',entity_id=None,part_id=None)
                if binding['status']=='bound':
                    part=world.read_part(binding['part_id'])
                    association=dict(status='bound',entity_id=binding.get('parent_id'),part_id=binding['part_id'],
                        identity_revision=binding.get('identity_revision'),
                        measurement_offset=(np.asarray(measured['position'])-part.position).tolist(),
                        binding_normal=list(part.normal))
                elif binding['status']=='ambiguous':association['status']='ambiguous'
                with world._lock:world.target_measurements[measured['target_ref']]['association']=association
                if parent_box is not None:
                    with world._lock:world.target_measurements[measured['target_ref']]['parent_evidence']=dict(
                        observation_id=observation.observation_id,parent_box=parent_box.tolist(),
                        relation='part_on_target_drawer_front',source='vlm_parent+sam_mask_containment')
                    with world._lock:world.target_measurements[measured['target_ref']]['parent_evidence']['identity_review']=identity
                return dict(status='localized',reason='',measurement_id=measured['measurement_id'],
                    target_ref=measured['target_ref'],measurement=dict(measured,association=association),
                    association=association,observation_id=observation.observation_id,
                    world_revision=world.snapshot().version,part_id=association.get('part_id'),
                    identity_revision=association.get('identity_revision'))
            results = [bind_part(world, observation, mask, parent_id=parent_id,
                                 register=len(segmented) == 1) for mask in segmented]
    if any(result["status"] == "stale_evidence" for result in results):
        return {"status": "stale_evidence"}
    bindings = {result["part_id"]: result for result in results if result["status"] == "bound"}
    if len(bindings) > 1 or any(result["status"] == "ambiguous" for result in results):
        return {"status": "ambiguous", "candidate_ids": sorted(bindings)}
    if bindings:
        return next(iter(bindings.values()))
    return {"status": "geometry_insufficient" if results else "not_found",
            "mask_results": results}


def filter_parent_parts(parts,parent):
    from scipy.ndimage import binary_dilation
    # A small projection tolerance permits a protruding knob, not a different
    # drawer panel. This is an extra necessary gate, not semantic ground truth.
    expanded=binary_dilation(parent,iterations=max(2,min(8,round(parent.shape[1]/160))))
    return [mask for mask in parts if np.sum(mask&expanded)/max(1,int(mask.sum()))>=.5]


def select_target_masks(masks,scores,box,observation):
    """Reject other instances and robot masks; retain materially distinct ambiguity."""
    h,w=observation.depth.shape
    x1,y1,x2,y2=np.asarray(box)*[w,h,w,h]
    yy,xx=np.mgrid[:h,:w]
    region=(xx>=x1)&(xx<=x2)&(yy>=y1)&(yy<=y2)
    candidates=[]
    for mask,score in zip(masks,scores):
        mask=np.asarray(mask,bool);count=int(mask.sum())
        if count<8 or np.sum(mask&region)/count<.5:continue
        if np.sum(mask&observation.self_mask)/count>.2:continue
        valid=mask&~observation.self_mask&~observation.uncertain_mask&np.isfinite(observation.depth)
        if valid.sum()<8:continue
        candidates.append((float(score),mask))
    selected=[]
    for score,mask in sorted(candidates,key=lambda item:-item[0]):
        if any(np.sum(mask&old)/max(1,np.sum(mask|old))>=.6 for old in selected):continue
        selected.append(mask)
    return selected


def bind_part(world, observation, mask, *, parent_id=None, register=False):
    snapshot = world.snapshot()
    if not any(frame is observation for frame in snapshot.current):
        return {"status": "stale_evidence"}
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != observation.depth.shape:
        raise ValueError("expected a boolean mask aligned with the observation")
    depth = observation.depth
    valid = (mask & ~observation.self_mask & ~observation.uncertain_mask
             & np.isfinite(depth) & (depth > .05) & (depth < 5))
    rows, columns = np.where(valid)
    if len(rows) < 8:
        return {"status": "geometry_insufficient"}
    z = depth[rows, columns]
    points = (np.column_stack((columns*z, rows*z, z, np.ones(len(z))))
              @ np.linalg.inv(observation.world_to_pixel).T)[:, :3]
    candidates = []
    for part in snapshot.parts.values():
        if parent_id is not None and part.parent_id != parent_id:
            continue
        if world.resolve_part(part.part_id, snapshot)["verdict"] != "supported":
            continue
        uv, _, inside = observation.project([part.position])
        if inside[0] and valid[uv[0, 1], uv[0, 0]] and np.min(
            np.linalg.norm(points - part.position, axis=1)
        ) <= .015:
            candidates.append(part)
    evidence = dict(observation_id=observation.observation_id,
                    world_revision=snapshot.version, depth_support=len(points))
    if not candidates and register:
        patches = []
        for patch in snapshot.surfaces.values():
            if patch.owner_id is None or (parent_id is not None and patch.owner_id != parent_id):
                continue
            if observation.observation_id not in patch.support_ids:
                continue
            uv, _, inside = observation.project([patch.position])
            if inside[0] and valid[uv[0, 1], uv[0, 0]] and np.min(
                np.linalg.norm(points - patch.position, axis=1)
            ) <= .015:
                patches.append(patch)
        owners = {patch.owner_id for patch in patches}
        if len(owners) > 1:
            return dict(evidence, status="ambiguous", entity_ids=sorted(owners))
        if len(patches) >= 3 and len(owners) == 1:
            owner = next(iter(owners))
            center = np.median(points, axis=0)
            anchor = min(patches, key=lambda patch: np.linalg.norm(center - patch.position))
            handle = world.register_observed_part(anchor.surface_id, owner, snapshot.version)
            if handle is None:
                return dict(evidence, status="stale_evidence")
            return dict(evidence, status="bound", part_id=handle.part_id, parent_id=owner,
                        identity_revision=snapshot.entities[owner].identity_revision,
                        world_revision=world.snapshot().version, registered=True)
    if len(candidates) != 1:
        return dict(evidence, status="ambiguous" if candidates else "no_matching_part",
                    candidate_ids=[part.part_id for part in candidates])
    part = candidates[0]
    if world.snapshot().version != snapshot.version:
        return {"status": "stale_evidence"}
    parent = snapshot.entities.get(part.parent_id)
    return dict(evidence, status="bound", part_id=part.part_id, parent_id=part.parent_id,
                identity_revision=parent.identity_revision if parent is not None else None)
