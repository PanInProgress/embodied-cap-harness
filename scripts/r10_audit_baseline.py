"""Closed-episode replay and mask calibration; never a policy tool."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from embodied_cap_harness.perception.mask_components import describe_components
from embodied_cap_harness.world.world_types import Observation
from embodied_cap_harness.runtime.context_projection import project_messages

def run(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    if not (root/'environment_after.json').exists():raise ValueError('requires closed baseline')
    spec=importlib.util.spec_from_file_location('baseline_projection',root/'src/embodied_cap_harness/runtime/context_projection.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    report=[]
    for episode in sorted((root/'outputs/localization').glob('*seed*')):
        world=json.loads((episode/'world/world.json').read_text());ledger=world['episode_records']['rows']
        frames={}
        for meta in world['observations']:
            if not meta.get('blob'):continue
            with np.load(episode/'world'/meta['blob'],allow_pickle=False) as a:
                frames[meta['observation_id']]=Observation(meta['observation_id'],meta['camera_id'],meta['step'],meta['timestamp'],a['depth'],a['world_to_pixel'],a['self_mask'],a['uncertain_mask'],a['rgb'])
        batches={}
        for p in episode.glob('workbench/*/boxes.json'):
            data=json.loads(p.read_text())
            if data.get('method')=='derived_region':continue
            rgb=np.asarray(Image.open(p.parent/'raw.png').convert('RGB'))
            batches[(hashlib.sha256(rgb.tobytes()).hexdigest(),tuple(data['detections'][0]['xyxy_pixels']))]=p.parent
        errors=[]
        for p in sorted(episode.glob('round_*/cell_result.json')):
            r=json.loads(p.read_text())
            if not r.get('ok'):errors.append(dict(round=p.parent.name,error=r.get('error'),diagnostic=r.get('diagnostic')))
        archive=json.loads((episode/'conversation.json').read_text());projections={}
        for name,fn in [('baseline',old.project_messages),('candidate',project_messages)]:
            projected,trace=fn(archive)
            original=[p for p in archive[trace['retained_context_index']]['content'] if p.get('type')=='image_url']
            retained=[p for p in projected[-1]['content'] if p.get('type')=='image_url']
            projections[name]=dict(estimated_tokens=trace['estimated_tokens'],text_bytes=trace['text_bytes'],
                current_cameras_identical=original==retained,assistant_cells=trace.get('assistant_cells_preserved'))
        regions=[]
        for row in ledger:
            p=row['payload'];uid=row['observation_ids'][0] if row['observation_ids'] else None
            if p.get('method') not in {'sam3_box','derived_region'} or uid not in frames:continue
            f=frames[uid];folder=episode/'workbench'/p['region_id'] if p['method']=='derived_region' else batches.get((hashlib.sha256(f.rgb.tobytes()).hexdigest(),tuple(p['box'])))
            if folder is None:continue
            with np.load(folder/'masks.npz') as a:mask=a['masks'][p.get('candidate_index',0)].squeeze().astype(bool)
            binding=next((r['payload'] for r in ledger if r['payload'].get('method')=='reviewed_target_binding' and r['payload'].get('region_id')==p['region_id']),None)
            pos=(binding.get('target_snapshot',binding).get('position') if binding else None)
            labels,details=describe_components(f,mask,pos)
            truth_path=episode/'independent_truth'/(uid+'.npz')
            if truth_path.exists():
                with np.load(truth_path) as truth:reference=truth['mask'].copy()
                for c in details['components']:
                    component=labels==c['component_id'];correct=int((component&reference).sum())
                    c.update(correct_part_fraction=correct/max(1,c['area_pixels']),visible_reference_coverage=correct/max(1,int(reference.sum())))
            image=Image.fromarray(f.rgb.copy());draw=ImageDraw.Draw(image)
            for c in details['components']:
                box=c['box'];draw.rectangle(box,outline='magenta');draw.text(tuple(box[:2]),str(c['component_id']),fill='red')
            dest=out/episode.name;dest.mkdir(exist_ok=True);image.save(dest/(str(row['id'])+'_components.png'))
            regions.append(dict(record_id=row['id'],observation_id=uid,method=p['method'],details=details,binding=binding))
        report.append(dict(run=episode.name,errors=errors,projections=projections,regions=regions))
    (out/'report.json').write_text(json.dumps(dict(scope='host-only calibration; no results published to world or Agent',runs=report),indent=2))
    print(json.dumps(dict(report=str(out/'report.json'),runs=len(report))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('output');a=p.parse_args();run(a.root,a.output)
