"""Segment planner-proposed targets. SAM/geometry produce candidates, not identity.

This layer does not choose the goal, choose a camera or call another VLM. All
current-view proposals are evaluated and their actual masks return to the same
contextual planner. Simulator fixture identities are never used here.
"""
import json
from pathlib import Path
from uuid import uuid4
import numpy as np
from PIL import Image, ImageDraw


def _write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def _draw_boxes(image, boxes):
    image=image.copy(); draw=ImageDraw.Draw(image); w,h=image.size
    for box,label,color in boxes:
        xy=(np.asarray(box)*[w,h,w,h]).tolist()
        draw.rectangle(xy,outline=color,width=3)
        draw.text((xy[0]+3,max(0,xy[1]-16)),label,fill=color,stroke_width=1,stroke_fill='black')
    return image


def _mask_image(rgb, masks, indices=None):
    rgb=np.array(rgb,copy=True)
    indices=list(range(len(masks))) if indices is None else indices
    for index,mask in zip(indices,masks):
        color=[(20,230,90),(30,160,255),(230,80,200)][index%3]
        rgb[mask]=(.55*rgb[mask]+.45*np.asarray(color)).astype(np.uint8)
    image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
    for index,mask in zip(indices,masks):
        rows,cols=np.where(mask)
        if len(rows):
            draw.text((int(np.median(cols)),int(np.median(rows))),f'mask {index}',fill='white',stroke_width=1,stroke_fill='black')
    return image


def _context_crop(image,box):
    w,h=image.size; x1,y1,x2,y2=np.asarray(box)*[w,h,w,h]
    pad=max(40,.3*max(x2-x1,y2-y1))
    crop=image.crop((max(0,int(x1-pad)),max(0,int(y1-pad)),min(w,int(x2+pad)),min(h,int(y2+pad))))
    crop.thumbnail((640,480))
    # Preserve aspect ratio when enlarging small interaction parts.
    scale=min(640/crop.width,480/crop.height)
    return crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))))


def _segment(frame,part_box,object_box,goal,folder):
    from embodied_cap_harness.runtime.gpu_client import call
    from embodied_cap_harness.perception.grounding_association import select_target_masks
    h,w=frame.depth.shape
    source,output=folder/'sam_boxes.json',folder/'sam_masks.npz'
    raw=folder/'raw.png'; Image.fromarray(frame.rgb).save(raw)
    detections=[dict(label=goal['part_category'],xyxy_pixels=(part_box*[w,h,w,h]).tolist()),
                dict(label=goal['object_category'],xyxy_pixels=(object_box*[w,h,w,h]).tolist())]
    _write(source,dict(image=str(raw.resolve()),detections=detections))
    call('semantic',{},kind='sam',output=str(output.resolve()),
         argv=['sam3_box_infer.py',str(source.resolve()),str(output.resolve())])
    with np.load(output) as batch:
        indices=batch['detection_indices']
        parts=select_target_masks(batch['masks'][indices==0],batch['scores'][indices==0],part_box,frame)
        objects=select_target_masks(batch['masks'][indices==1],batch['scores'][indices==1],object_box,frame)
    return parts,objects


def semantics_supported(record):
    """A contextual mask acknowledgement is evidence, not simulator truth."""
    evidence=record.get('semantic_evidence',{})
    review=evidence.get('review',{})
    return (evidence.get('source') in {'contextual_mask_review','workbench_mask_review'} and evidence.get('revoked') is not True
        and evidence.get('observation_id')==record.get('observation_id')
        and bool(evidence.get('goal_id')) and type(evidence.get('goal_revision')) is int
        and review.get('verdict')=='accepted' and bool(review.get('evidence'))
        and all(review.get(k) is True for k in ('object_matches_task','part_belongs_to_object','mask_matches_part')))


def cross_view_support(world,candidate,position):
    """Reject visible depth-supported points outside other proposed part masks.

    Occlusion/out-of-frame is reported as unconfirmed, not fabricated agreement.
    """
    frames={f.observation_id:f for f in world.snapshot().current}
    checks=[]
    for view in candidate.get('views',[]):
        frame=frames.get(view['observation_id'])
        if frame is None:
            return False,[dict(observation_id=view['observation_id'],status='stale')]
        uv,_,inside=frame.project([position])
        status='unconfirmed'
        if inside[0]:
            u,v=uv[0]
            classification=int(frame.classify([position])[0])
            if classification==1:
                status='depth_conflict'
            elif classification==2:
                paths=[Path(view['artifact_dir'])/f"mask_{m['mask_index']}.png" for m in view['measurements']]
                matched=any(p.is_file() and np.asarray(Image.open(p))[v,u]>0 for p in paths)
                status='supported' if matched else 'mask_mismatch'
        checks.append(dict(observation_id=view['observation_id'],status=status))
    return not any(c['status'] in {'stale','depth_conflict','mask_mismatch'} for c in checks),checks


def ground_task_target(world,observation=None,query=None,*,decision=None,frames=None,artifact_dir=None,**legacy):
    """Use all grounded views from one already validated contextual decision."""
    if decision is None:
        return dict(status='invalid_input',reason='contextual_search_decision_required',interaction_ready=False)
    from embodied_cap_harness.contracts.search_decision import validate_decision,recognition_key
    frames=tuple(frames if frames is not None else world.snapshot().current)
    ids=[f.observation_id for f in frames]
    prior_review=decision.get('mask_review') or {}
    decision=validate_decision(decision,ids,candidates=[prior_review['candidate_id']] if 'candidate_id' in prior_review else [])
    goal=decision['current_goal']
    if decision['situation']!='visible':
        return dict(status='not_found',reason='target_not_visible',interaction_ready=False,
                    situation=decision['situation'],goal_id=goal['id'],goal_revision=goal['revision'])
    folder=Path(artifact_dir or getattr(world,'evidence_root',None) or 'outputs/grounding')/'localization'/uuid4().hex[:12]
    folder.mkdir(parents=True,exist_ok=False)
    _write(folder/'decision.json',decision)
    by_id={f.observation_id:f for f in frames}
    results=[]
    for index,proposal in enumerate(decision['groundings']):
        frame=by_id[proposal['observation_id']]
        view_dir=folder/str(index); view_dir.mkdir()
        row=dict(observation_id=frame.observation_id,camera_id=frame.camera_id,
                 step=frame.step,artifact_dir=str(view_dir),proposal=proposal,measurements=[])
        box=np.asarray(proposal['part_box'],float)/1000
        parent=np.asarray(proposal['object_box'],float)/1000
        image=Image.fromarray(frame.rgb)
        image.save(view_dir/'raw.png')
        _draw_boxes(image,[(parent,'OBJECT PROPOSAL','yellow'),(box,'PART PROPOSAL','red')]).save(view_dir/'vlm_boxes.png')
        try:
            parts,objects=_segment(frame,box,parent,goal,view_dir)
            row.update(part_mask_count=len(parts),object_mask_count=len(objects))
            overlay=_mask_image(frame.rgb,parts); overlay.save(view_dir/'sam_overlay.png')
            _context_crop(overlay,parent).save(view_dir/'mask_crop.png')
            _context_crop(image,parent).save(view_dir/'context_crop.png')
            from embodied_cap_harness.perception.target_measurements import measure_mask,measurement_quality
            for mask_index,mask in enumerate(parts):
                Image.fromarray(mask.astype('uint8')*255).save(view_dir/f'mask_{mask_index}.png')
                _context_crop(_mask_image(frame.rgb,[mask],[mask_index]),parent).save(view_dir/f'mask_{mask_index}_crop.png')
                measured=measure_mask(world,frame,mask,goal['object']+' / '+goal['part'])
                if measured:
                    row['measurements'].append(dict(mask_index=mask_index,candidate_ref=measured['target_ref'],
                        quality=measurement_quality(measured),position=measured['position'],
                        normal_valid=measured['normal_valid']))
            row['status']='candidate' if parts else 'not_found'
        except (RuntimeError,OSError,ValueError,KeyError) as error:
            row.update(status='backend_error',reason='sam_'+type(error).__name__)
        results.append(row); _write(view_dir/'result.json',row)
    # Cross-view distances are diagnostics, not proof of semantic identity.
    points=[(r['observation_id'],m['position']) for r in results for m in r['measurements']]
    distances=[dict(first=a[0],second=b[0],distance_m=float(np.linalg.norm(np.asarray(a[1])-b[1])))
               for i,a in enumerate(points) for b in points[i+1:] if a[0]!=b[0]]
    result=dict(status='candidate' if any(r.get('measurements') for r in results) else
                'backend_error' if any(r['status']=='backend_error' for r in results) else 'not_found',
        reason='contextual_mask_review_required',interaction_ready=False,candidate_id='candidate-'+uuid4().hex[:10],
        goal_id=goal['id'],goal_revision=goal['revision'],current_goal=goal,
        observation_ids=ids,bundle_key=recognition_key(decision),artifact_dir=str(folder),views=results,
        cross_view_distances=distances)
    _write(folder/'result.json',result)
    return result


def feedback_images(result):
    """Artifacts shown to the contextual planner, labelled with candidate and view."""
    images=[]
    for view in result.get('views',[]):
        for kind in ('vlm_boxes','sam_overlay'):
            path=Path(view['artifact_dir'])/(kind+'.png')
            if path.is_file():
                image=Image.open(path).convert('RGB'); data=__import__('io').BytesIO()
                image.save(data,format='JPEG',quality=92)
                images.append((data.getvalue(),dict(kind='GROUNDING_FEEDBACK',image_kind=kind,
                    candidate_id=result['candidate_id'],observation_id=view['observation_id'],
                    camera_id=view['camera_id'],goal_id=result['goal_id'],goal_revision=result['goal_revision'])))
        # Individual actual masks have explicit indices, not an ambiguous color legend.
        for m in view.get('measurements',[])[:3]:
            path=Path(view['artifact_dir'])/f"mask_{m['mask_index']}_crop.png"
            if path.is_file():
                image=Image.open(path).convert('RGB');data=__import__('io').BytesIO();image.save(data,format='JPEG',quality=92)
                images.append((data.getvalue(),dict(kind='GROUNDING_FEEDBACK',image_kind='individual_mask_crop',
                    candidate_id=result['candidate_id'],observation_id=view['observation_id'],camera_id=view['camera_id'],
                    goal_id=result['goal_id'],goal_revision=result['goal_revision'],mask_index=m['mask_index'])))
    return images
