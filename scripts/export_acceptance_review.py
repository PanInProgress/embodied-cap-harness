"""Offline evidence export. No model calls, truth access or acceptance declarations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from embodied_cap_harness.perception.geometry_workbench import crossview_support
from embodied_cap_harness.world.world_types import Observation


def draw_target(draw,frame,target):
    position=np.asarray(target['position'],float);q=frame.world_to_pixel@np.r_[position,1.]
    if q[2]<=0:return
    x,y=q[:2]/q[2];draw.ellipse((x-5,y-5,x+5,y+5),outline='red',width=2)
    normal=target.get('normal')
    if normal is None:return
    n=np.asarray(normal,float)
    if n.shape!=(3,) or not np.isfinite(n).all() or np.linalg.norm(n)<1e-9:return
    tip=frame.world_to_pixel@np.r_[position+.08*n/np.linalg.norm(n),1.]
    if tip[2]<=0:return
    u,v=tip[:2]/tip[2];draw.line((x,y,u,v),fill='cyan',width=2)
    draw.text((u+3,v),'normal (8cm display)',fill='cyan')


def export(root):
    index=[];summaries=[];publications=[]
    for run in sorted(Path(root).glob('*seed*')):
        checkpoint=run/'world/world.json'
        if not checkpoint.exists():continue
        world=json.loads(checkpoint.read_text());ledger=world.get('episode_records',{})
        reviewfile=run/'independent_truth/review.json'
        truth=json.loads(reviewfile.read_text()) if reviewfile.exists() else {}
        candidate_reviews={r['record_id']:r for r in truth.get('candidate_reviews',[])}
        binding_reviews={r['binding_record_id']:r for r in truth.get('published_bindings',[])}
        rows=ledger.get('rows',[]);invalid=ledger.get('invalid',{})
        for binding in rows:
            p=binding['payload']
            if p.get('method')!='reviewed_target_binding':continue
            publications.append(dict(run=run.name,record_id=binding['id'],region_id=p.get('region_id'),
                target_ref=p['target_ref'],snapshot=p.get('target_snapshot',p),
                image=str(run/'independent_review'/('binding_'+str(binding['id'])+'.png')),
                revoked=str(binding['id']) in invalid or binding['id'] in invalid,
                independent_review=binding_reviews.get(binding['id'],{'verdict':'unknown','reason':'missing post-Agent surface review'})))
        frames={};digests={}
        for meta in world['observations']:
            if not meta.get('blob'):continue
            with np.load(checkpoint.parent/meta['blob']) as data:
                frame=Observation(meta['observation_id'],meta['camera_id'],meta['step'],meta['timestamp'],
                    data['depth'],data['world_to_pixel'],data['self_mask'],data['uncertain_mask'],data['rgb'])
                frames[frame.observation_id]=frame
                digests[frame.observation_id]=hashlib.sha256(frame.rgb.tobytes()).hexdigest()
        batches={}
        for boxfile in run.glob('workbench/*/boxes.json'):
            if not (boxfile.parent/'masks.npz').exists():continue
            rgb=np.asarray(Image.open(boxfile.parent/'raw.png').convert('RGB'))
            metadata=json.loads(boxfile.read_text())
            if metadata.get('method')=='derived_region':continue
            box=metadata['detections'][0]['xyxy_pixels']
            batches[(hashlib.sha256(rgb.tobytes()).hexdigest(),tuple(box))]=boxfile.parent
        out=run/'independent_review';out.mkdir(exist_ok=True)
        current=[frames[uid] for uid in world.get('current',[]) if uid in frames]
        for frame in current:Image.fromarray(frame.rgb).save(out/('current_'+frame.camera_id+'.png'))
        for row in rows:
            p=row['payload']
            if row['kind']!='Measurement' or p.get('method') not in {'sam3_box','derived_region'}:continue
            uid=row['observation_ids'][0];frame=frames.get(uid)
            if frame is None:continue
            folder=run/'workbench'/p['region_id'] if p.get('method')=='derived_region' else batches.get((digests[uid],tuple(p['box'])))
            if folder is None:continue
            with np.load(folder/'masks.npz') as batch:
                selected=p.get('candidate_index',int(np.argmax(batch['scores'])))
                mask=batch['masks'][selected].squeeze().astype(bool)
                score=float(batch['scores'][selected])
            overlay=frame.rgb.copy();overlay[mask]=(overlay[mask]*.5+np.array([0,255,0])*.5).astype(np.uint8)
            image=Image.fromarray(overlay);draw=ImageDraw.Draw(image);draw.rectangle(p['box'],outline='magenta',width=2)
            points=[]
            targets=[t for t in world.get('target_measurements',[]) if t.get('semantic_evidence',{}).get('region_id')==p['region_id']]
            for target in targets:
                q=frame.world_to_pixel@np.r_[target['position'],1.]
                if q[2]<=0:continue
                u,v=np.rint(q[:2]/q[2]).astype(int);h,w=mask.shape
                inside=0<=u<w and 0<=v<h
                measured=float(frame.depth[v,u]) if inside and np.isfinite(frame.depth[v,u]) else None
                draw_target(draw,frame,target)
                checks=crossview_support(current,target['position'],target['observation_id'])
                panels=[]
                for view,check in zip(current,checks):
                    panel=Image.fromarray(view.rgb);d=ImageDraw.Draw(panel)
                    d.text((3,3),view.camera_id+': '+check['classification'],fill='red')
                    draw_target(d,view,target)
                    panels.append(panel)
                if panels:
                    sheet=Image.new('RGB',(sum(p.width for p in panels),max(p.height for p in panels)))
                    x=0
                    for panel in panels:sheet.paste(panel,(x,0));x+=panel.width
                    sheet.save(out/(target['target_ref']+'_crossview.png'))
                points.append(dict(target_ref=target['target_ref'],position=target['position'],inside_mask=bool(inside and mask[v,u]),
                    normal=target.get('normal'),normal_valid=target.get('normal_valid'),uncertainty_m=target.get('uncertainty_m'),
                    geometry_method=target.get('geometry_method','mask_depth'),geometry_record_id=target.get('geometry_record_id'),
                    source_depth_residual_m=None if measured is None else float(q[2]-measured),crossview_support=checks,
                    usable_for=target.get('usable_for',[]),revoked=target.get('semantic_evidence',{}).get('revoked',False)))
            name='region_'+str(row['id'])
            image.save(out/(name+'.png'));Image.fromarray(frame.rgb).save(out/(name+'_raw.png'))
            for binding in rows:
                bp=binding['payload']
                if bp.get('method')=='reviewed_target_binding' and bp.get('region_id')==p['region_id']:
                    publication=Image.fromarray(overlay);d=ImageDraw.Draw(publication)
                    d.rectangle(p['box'],outline='magenta',width=2)
                    point=bp.get('target_snapshot',bp)
                    if point.get('position') is not None:draw_target(d,frame,point)
                    publication.save(out/('binding_'+str(binding['id'])+'.png'))
            index.append(dict(run=run.name,record_id=row['id'],region_id=p['region_id'],source_observation=uid,
                lineage=p if p.get('method')=='derived_region' else None,box=p['box'],candidate_index=selected,sam_score=score,image=str(out/(name+'.png')),points=points,
                invalidated=str(row['id']) in invalid or row['id'] in invalid,
                self_overlap_fraction=float((mask&frame.self_mask).sum()/max(1,mask.sum())),
                object_review='pending',part_review='pending',mask_review='pending',geometry_review='pending',independent_verdict='pending'))
            reviewed=candidate_reviews.get(row['id'])
            if reviewed:
                for key in ('object_review','part_review','mask_review','geometry_review'):
                    index[-1][key]=reviewed.get(key,'unknown')
                index[-1].update(independent_verdict=reviewed['verdict'],review_scope='candidate region; publication verdicts separate',
                    review_method=reviewed.get('review_method'),rgb_sha256=reviewed.get('rgb_sha256'))
        cells=[json.loads(p.read_text()) for p in sorted(run.glob('round_*/cell_result.json'))]
        actions=[r for r in rows if r['kind']=='ActionRecord'];searches=[r for r in rows if r['kind']=='SearchRecord']
        runfile=run/'run.json';metadata=json.loads(runfile.read_text()) if runfile.exists() else {}
        summaries.append(dict(run=run.name,program_status=metadata.get('status'),cells=len(cells),
            code_errors=sum(not c['ok'] for c in cells),actions=len(actions),search_records=len(searches),
            observation_motion_attempts=sum(a['payload'].get('operation') in {'move_arm','move_base','move_torso','set_eef_orientation'} for a in actions),
            observation_queries=sum(a['payload'].get('operation')=='observe' for a in actions),
            rejected_records=len(invalid),
            model_usage=metadata.get('model_usage',[]),independent_localization_passed=metadata.get('independent_localization_passed'),
            target_entries=len(world.get('target_measurements',[])),
            unresolved_requirements=cells[-1].get('remaining_requirements') if cells else ['no completed cell'],
            action_details=[dict(record_id=a['id'],payload=a['payload']) for a in actions]))
    Path(root,'review_index.json').write_text(json.dumps(index,indent=2))
    Path(root,'review_summary.json').write_text(json.dumps(summaries,indent=2))
    Path(root,'publication_index.json').write_text(json.dumps(publications,indent=2))
    print(json.dumps(dict(runs=len(summaries),regions=len(index),independent_acceptance='requires_review')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root');export(parser.parse_args().root)
