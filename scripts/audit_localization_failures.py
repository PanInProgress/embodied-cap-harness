"""Closed-episode factor audit. Reference boxes NEVER enter Agent records or inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image


def fractions(mask, truth):
    correct=int((mask&truth).sum())
    return dict(area=int(mask.sum()),part_purity=correct/max(1,int(mask.sum())),
                visible_reference_coverage=correct/max(1,int(truth.sum())))


def audit(roots, output, reference_sam=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);report=[]
    for root in map(Path,roots):
        if not (root/'environment_after.json').exists():raise ValueError('only closed cohorts can be audited')
        for run in sorted((root/'outputs/localization').glob('*seed*')):
            reviewfile=run/'independent_truth/review.json'
            if not reviewfile.exists():continue
            truth_reviews=json.loads(reviewfile.read_text());world=json.loads((run/'world/world.json').read_text())
            rows={r['id']:r for r in world['episode_records']['rows']}
            batches={}
            for boxfile in run.glob('workbench/*/boxes.json'):
                meta=json.loads(boxfile.read_text())
                if meta.get('method')=='derived_region':continue
                rgb=np.asarray(Image.open(boxfile.parent/'raw.png').convert('RGB'))
                batches[(hashlib.sha256(rgb.tobytes()).hexdigest(),tuple(meta['detections'][0]['xyxy_pixels']))]=(boxfile.parent,rgb)
            publications={r['record_id']:r for r in truth_reviews.get('published_bindings',[])}
            for candidate in truth_reviews['candidate_reviews']:
                row=rows[candidate['record_id']];p=row['payload'];uid=row['observation_ids'][0]
                result=dict(cohort=root.name,run=run.name,record_id=row['id'],source=uid,
                    independent=candidate,published=row['id'] in publications,
                    exact_sent_model_input='unknown: r10 archived conversation is not exact sent payload')
                match=batches.get((candidate.get('rgb_sha256'),tuple(p.get('box',[]))))
                reference=run/'independent_truth'/(uid+'.npz')
                if match is None or not reference.exists():
                    result.update(status='unknown',reason='missing exact RGB/batch/reference');report.append(result);continue
                folder,rgb=match
                with np.load(reference) as a:truth=a['mask'].copy()
                with np.load(folder/'masks.npz') as a:masks=a['masks'].copy();scores=a['scores'].copy()
                y,x=np.where(truth)
                if not len(x):result.update(status='unknown',reason='reference not visible');report.append(result);continue
                height,width=truth.shape;box=np.asarray(p['box']);prompt=np.zeros_like(truth)
                x1,y1,x2,y2=box
                # Pixel-center inclusion; no resizing or normalization changes.
                yy,xx=np.indices(truth.shape);prompt=(xx>=x1)&(xx<x2)&(yy>=y1)&(yy<y2)
                result.update(status='audited',rgb_sha256=candidate['rgb_sha256'],box=box.tolist(),
                    coordinate_transform=p.get('coordinate_transform'),selected_index=p.get('candidate_index'),
                    reference_bbox=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)],
                    reference_inside_prompt_fraction=float((truth&prompt).sum()/truth.sum()),
                    original_candidates=[dict(index=i,score=float(scores[i]),**fractions(m.squeeze().astype(bool),truth)) for i,m in enumerate(masks)])
                if reference_sam and result['published']:
                    dest=output/(root.name+'_'+run.name+'_'+str(row['id']));dest.mkdir()
                    raw=dest/'raw.png';Image.fromarray(rgb).save(raw)
                    refbox=[max(0,int(x.min())-6),max(0,int(y.min())-6),min(width,int(x.max())+7),min(height,int(y.max())+7)]
                    boxes=dest/'boxes.json';boxes.write_text(json.dumps(dict(image=str(raw.resolve()),detections=[dict(label='offline-reference-only',xyxy_pixels=refbox)])))
                    from embodied_cap_harness.runtime.gpu_client import call
                    target=dest/'masks.npz'
                    call('semantic',{},kind='sam',output=str(target.resolve()),argv=['sam3_box_infer.py',str(boxes.resolve()),str(target.resolve())])
                    with np.load(target) as a:alternatives=a['masks'].copy();confidence=a['scores'].copy()
                    result['reference_box_counterfactual']=dict(box=refbox,scope='offline diagnostic, not autonomous success',
                        candidates=[dict(index=i,score=float(confidence[i]),**fractions(m.squeeze().astype(bool),truth)) for i,m in enumerate(alternatives)])
                report.append(result)
    value=dict(scope='post-Agent host-only; no world writes, model calls or robot motion',
        reference_sam=reference_sam,runs=report,semantic_identity='requires visual review; numeric oracle is not a deployable gate')
    (output/'failure_matrix.json').write_text(json.dumps(value,indent=2),encoding='utf8')
    print(json.dumps(dict(output=str(output/'failure_matrix.json'),candidates=len(report),unknown=sum(r['status']=='unknown' for r in report))))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+');p.add_argument('--output',required=True);p.add_argument('--reference-sam',action='store_true');a=p.parse_args()
    audit(a.roots,a.output,a.reference_sam)
