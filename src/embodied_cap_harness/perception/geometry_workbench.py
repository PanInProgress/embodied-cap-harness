"""Composable measured geometry. Functions never advance robot time."""
import numpy as np


def image_coordinates(frame, box, coordinate_space='original_pixels'):
    """Explicit box convention; never guess units from numeric magnitude."""
    from embodied_cap_harness.runtime.sdk_contract import fault
    h,w=frame.depth.shape
    facts=dict(observation_id=frame.observation_id,camera_id=getattr(frame,'camera_id',None),
        image_size=[w,h],coordinate_space=coordinate_space,
        box_convention='xyxy rectangle edges in the declared source image, not resized display pixels')
    try:values=np.asarray(box,float)
    except (TypeError,ValueError):
        raise fault('invalid_box_type','finite xyxy box list required; to_pixels returns a dict, use its box field',
            actual_type=type(box).__name__,**facts) from None
    if values.shape!=(4,) or not np.isfinite(values).all():
        raise fault('invalid_box_shape','finite xyxy box required',actual_shape=list(values.shape),**facts)
    scales={'original_pixels':np.ones(4),'normalized_999':np.array([w,h,w,h])/999.,
            'normalized_1000':np.array([w,h,w,h])/1000.}
    if coordinate_space not in scales:raise fault('unknown_coordinate_space','unknown coordinate_space',supported=list(scales),**facts)
    converted=values*scales[coordinate_space]
    if not (0<=converted[0]<converted[2]<=w and 0<=converted[1]<converted[3]<=h):
        limits=[w,h,w,h] if coordinate_space=='original_pixels' else [999 if coordinate_space=='normalized_999' else 1000]*4
        raise fault('box_out_of_bounds',f'box outside declared image coordinate space; source image is {w} x {h} pixels',
            source_box=values.tolist(),converted_box=converted.tolist(),maximum_edges=limits,
            offending_fields=[key for key,v,limit in zip(('x1','y1','x2','y2'),values,limits) if v<0 or v>limit],
            recovery='Query source width/height and inspect its clean RGB or coordinate_view. Crop pixels require the crop pixel_to_original transform. Do not replay or silently clamp an uncertain target box.',**facts)
    return dict(box=converted.tolist(),coordinate_space='original_pixels',
        source_box=values.tolist(),source_coordinate_space=coordinate_space,
        image_size=[w,h],observation_id=frame.observation_id)


def camera_calibration(frame):
    """Recover K and world-to-camera from the stored calibrated projection (RQ)."""
    projection=frame.world_to_pixel
    q,r=np.linalg.qr(np.flipud(projection[:3,:3]).T)
    intrinsic=np.fliplr(np.flipud(r.T))
    rotation=np.flipud(q.T)
    signs=np.sign(np.diag(intrinsic));signs[signs==0]=1
    intrinsic=intrinsic@np.diag(signs)
    rotation=np.diag(signs)@rotation
    transform=np.eye(4)
    transform[:3,:3]=rotation
    transform[:3,3]=np.linalg.solve(intrinsic,projection[:3,3])
    return dict(intrinsics=intrinsic.tolist(),world_to_camera=transform.tolist(),
                camera_to_world=np.linalg.inv(transform).tolist(),
                calibration_revision=frame.calibration_revision,
                pixel_convention='integer pixel centers',depth_convention='camera forward metres')


def ray(frame, pixel):
    uv = np.asarray(pixel, float)
    h, w = frame.depth.shape
    if uv.shape != (2,) or not np.isfinite(uv).all() or not (0 <= uv[0] < w and 0 <= uv[1] < h):
        raise ValueError('pixel outside calibrated image')
    inverse = np.linalg.inv(frame.world_to_pixel)
    origin = inverse[:3, 3]
    direction = (inverse @ [uv[0], uv[1], 1, 0])[:3]
    return origin, direction / np.linalg.norm(direction)


def intersect_plane(frame, pixel, normal, offset):
    origin, direction = ray(frame, pixel)
    normal = np.asarray(normal, float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or not np.isfinite(offset):
        raise ValueError('invalid plane')
    denominator = float(normal @ direction)
    if abs(denominator) < 1e-8:
        raise ValueError('ray parallel to plane')
    distance = -(normal @ origin + offset) / denominator
    if distance <= 0:
        raise ValueError('intersection behind camera')
    return dict(position=(origin + distance * direction).tolist(), frame='world',
                method='ray_plane', observation_ids=[frame.observation_id],
                quality={'requires_valid_plane': True}, interaction_ready=False)


def triangulate(frames, pixels, max_reprojection_px=3.):
    if len(frames) != len(pixels) or len(frames) < 2:
        raise ValueError('at least two matched views required')
    lines = [ray(f, p) for f, p in zip(frames, pixels)]
    matrices = [np.eye(3) - np.outer(d, d) for o, d in lines]
    matrix = sum(matrices)
    if np.linalg.cond(matrix) > 1e8:
        raise ValueError('degenerate camera rays')
    point = np.linalg.solve(matrix, sum(m @ o for m, (o, d) in zip(matrices, lines)))
    residuals = []
    evidence=[]
    for frame, pixel in zip(frames, pixels):
        q = frame.world_to_pixel @ np.r_[point, 1.]
        if q[2] <= 0:
            raise ValueError('triangulated point behind camera')
        residuals.append(float(np.linalg.norm(q[:2] / q[2] - pixel)))
        # Continuous calibrated pixels can round beyond the last pixel center.
        # The ray() bounds check has already rejected coordinates outside the image.
        h,w=frame.depth.shape
        u,v=np.clip(np.rint(pixel).astype(int),[0,0],[w-1,h-1])
        depth=float(frame.depth[v,u])
        failure=('robot_occluded' if frame.self_mask[v,u] else 'uncertain_boundary' if frame.uncertain_mask[v,u]
            else 'surface_occluded' if np.isfinite(depth) and depth>.05 and q[2]>depth+.02
            else 'depth_conflict' if np.isfinite(depth) and depth>.05 and q[2]<depth-.02 else None)
        evidence.append(dict(observation_id=frame.observation_id,pixel=list(pixel),failure=failure,
            depth_available=bool(np.isfinite(depth) and depth>.05)))
    baselines=[float(np.linalg.norm(o1-o2)) for i,(o1,d1) in enumerate(lines) for o2,d2 in lines[i+1:]]
    parallax=max(float(np.linalg.norm(np.cross(d1,d2))) for i,(o1,d1) in enumerate(lines) for o2,d2 in lines[i+1:])
    focal=min(abs(camera_calibration(f)['intrinsics'][j][j]) for f in frames for j in (0,1))
    distance=max(float(np.linalg.norm(point-origin)) for origin,direction in lines)
    uncertainty=max(.004,2*distance*max(1.,max(residuals))/max(1e-9,focal*parallax))
    return dict(position=point.tolist(), pixels=np.asarray(pixels,float).tolist(),frame='world', method='triangulation',
                observation_ids=[f.observation_id for f in frames],
                quality={'reprojection_px': residuals,
                         'consistent': max(residuals) <= max_reprojection_px,
                         'source_pixel_evidence':evidence,'visible_correspondences_supported':not any(e['failure'] for e in evidence),
                         'max_camera_baseline_m':max(baselines),'uncertainty_m':uncertainty,
                         'uncertainty_method':'conservative_one_pixel_ray_sensitivity',
                         'synchronized': len({f.timestamp for f in frames}) == 1},
                interaction_ready=False)


def crossview_support(frames, position, source_observation_id=None, depth_tolerance_m=.025, conflict_margin_m=.03):
    """Project a 3D world point into all current frames to classify multi-view depth support."""
    point = np.asarray(position, float)
    if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('finite world position required')
    source=next((f for f in frames if f.observation_id==source_observation_id),None)
    checks = []
    for frame in frames:
        q = frame.world_to_pixel @ np.r_[point, 1.]
        h, w = frame.depth.shape
        if q[2] <= 0:
            checks.append(dict(observation_id=frame.observation_id, camera_id=frame.camera_id,
                is_source=frame.observation_id == source_observation_id,
                classification='behind_camera', expected_depth_m=float(q[2]), measured_depth_m=None, residual_m=None))
            continue
        uv = q[:2] / q[2]
        u, v = np.rint(uv).astype(int)
        if not (0 <= u < w and 0 <= v < h):
            checks.append(dict(observation_id=frame.observation_id, camera_id=frame.camera_id,
                is_source=frame.observation_id == source_observation_id,
                classification='outside_image', pixel=uv.tolist(), expected_depth_m=float(q[2]), measured_depth_m=None, residual_m=None))
            continue
        measured = float(frame.depth[v, u]) if np.isfinite(frame.depth[v, u]) and frame.depth[v, u] > .05 else None
        if frame.self_mask[v, u]:
            classification = 'robot_occluded'
        elif frame.uncertain_mask[v, u]:
            classification = 'uncertain_boundary'
        elif measured is None:
            classification = 'depth_missing'
        elif abs(q[2] - measured) <= depth_tolerance_m:
            classification = 'depth_consistent'
        elif q[2] < measured - conflict_margin_m:
            classification = 'depth_conflict_point_in_free_space'
        elif q[2] > measured + depth_tolerance_m:
            classification = 'surface_occluded'
        else:
            classification = 'depth_near_tolerance'
        checks.append(dict(observation_id=frame.observation_id, camera_id=frame.camera_id,
            is_source=frame.observation_id == source_observation_id,
            classification=classification, pixel=uv.tolist(), expected_depth_m=float(q[2]),
            measured_depth_m=measured, residual_m=None if measured is None else float(q[2] - measured)))
    for check,frame in zip(checks,frames):
        baseline=float(np.linalg.norm(np.linalg.inv(frame.world_to_pixel)[:3,3]-np.linalg.inv(source.world_to_pixel)[:3,3])) if source is not None else None
        delta=abs(frame.timestamp-source.timestamp) if source is not None else None
        check.update(timestamp=frame.timestamp,calibration_revision=frame.calibration_revision,
            camera_baseline_m=baseline,time_offset_s=delta,
            independent_view=bool(not check['is_source'] and baseline is not None and baseline>=.03 and delta<=.05))
    return checks


def mask_cloud(frame, mask):
    mask = np.asarray(mask, bool)
    if mask.shape != frame.depth.shape or not mask.any():
        raise ValueError('nonempty image-sized mask required')
    valid = mask & np.isfinite(frame.depth) & (frame.depth > .05) & (frame.depth < 5)
    valid &= ~frame.self_mask & ~frame.uncertain_mask
    y, x = np.where(valid)
    if len(x) < 3:
        from embodied_cap_harness.runtime.sdk_contract import fault
        raise fault('insufficient_depth_support','insufficient depth support',
            observation_id=frame.observation_id,area_pixels=int(mask.sum()),
            clean_depth_points=len(x),minimum_points=3,
            valid_depth_fraction=float(valid.sum()/max(1,mask.sum())),
            robot_pixels=int((mask&frame.self_mask).sum()),
            uncertain_pixels=int((mask&frame.uncertain_mask).sum()),
            recovery='Inspect source RGB, mask and valid depth. Reobserve or choose a supported alternative measurement; do not guess a world point or retry unchanged evidence.')
    z = frame.depth[y, x]
    points = (np.c_[x*z, y*z, z, np.ones(len(z))] @ np.linalg.inv(frame.world_to_pixel).T)[:, :3]
    center = points.mean(axis=0)
    _, singular, axes = np.linalg.svd(points-center, full_matrices=False)
    return dict(points=points.tolist(),source_pixels=np.c_[x,y].tolist(), centroid=center.tolist(), normal=axes[-1].tolist(),
                principal_axis=axes[0].tolist(), frame='world', method='mask_depth_svd',
                observation_ids=[frame.observation_id], interaction_ready=False,
                quality={'valid_depth_fraction': float(valid.sum()/mask.sum()),
                         'area_pixels': int(mask.sum()),
                         'median_depth_m': float(np.median(z)),
                         'depth_percentiles_m':np.percentile(z,[5,50,95]).tolist(),
                         'self_overlap_fraction':float((mask&frame.self_mask).sum()/mask.sum()),
                         'uncertain_fraction':float((mask&frame.uncertain_mask).sum()/mask.sum()),
                         'plane_rms_m': float(singular[-1]/np.sqrt(len(points))),
                         'point_count': len(points)},
                warning='centroid is not an interaction point; semantic identity unverified')
