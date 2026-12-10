"""Read-only dev16 evidence replay; no model, simulator step or motion replay."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import numpy as np
from PIL import Image
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.runtime.coding_session import CodingSession
from embodied_cap_harness.runtime.context_projection import project_messages
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation


def replay(root):
    root=Path(root);runs=list((root/'outputs/localization').glob('*seed*'));checks=[];projection=[]
    for run in runs:
        truth=json.loads((run/'independent_truth/review.json').read_text())
        for published in truth['published_bindings']:
            if published['geometry_review']=='pass' and published['correct_part_fraction']<.95:
                assert published['verdict']=='fail'
                checks.append(dict(check='point_does_not_override_mask',run=run.name,binding_record_id=published['binding_record_id'],passed=True))
        archive=json.loads((run/'conversation.json').read_text());estimates=[]
        for i,m in enumerate(archive):
            c=m.get('content')
            if not isinstance(c,list) or not c or not c[0].get('text','').startswith('{"task":'):continue
            out,trace=project_messages(archive[:i+1]);estimates.append(trace['estimated_tokens'])
            assert [p for p in c if p['type']=='image_url']==[p for p in out[-1]['content'] if p['type']=='image_url']
            assert sum(m['role']=='assistant' for m in out)==sum(m['role']=='assistant' for m in archive[:i+1])
        projection.append(dict(run=run.name,requests=len(estimates),max_estimate=max(estimates),over_budget=sum(n>30000 for n in estimates)))
    faucet=next(r for r in runs if r.name.startswith('TurnOnSinkFaucet'))
    saved=json.loads((faucet/'world/world.json').read_text());world=WorldService()
    wanted={'ob-9-robot0_eye_in_hand','ob-35-robot0_agentview_right'}
    missing_raw=[]
    for meta in sorted(saved['observations'],key=lambda m:m['timestamp']):
        if meta['observation_id'] not in wanted:continue
        if not meta.get('blob'):
            world._observations[meta['observation_id']]=dict(meta)
            missing_raw.append(meta['observation_id'])
            continue # Metadata supports provenance checks, never fabricated RGB.
        with np.load(faucet/'world'/meta['blob']) as a:
            world.ingest([Observation(meta['observation_id'],meta['camera_id'],meta['step'],meta['timestamp'],
                a['depth'],a['world_to_pixel'],a['self_mask'],a['uncertain_mask'],a['rgb'])])
    ledger=saved['episode_records'];world.episode_records.rows=ledger['rows']
    world.episode_records.invalid={int(k):v for k,v in ledger['invalid'].items()}
    region=next(r for r in ledger['rows'] if r['id']==10);p=region['payload'];frame=world._raw[region['observation_ids'][0]]
    mask=None
    for boxfile in faucet.glob('workbench/*/boxes.json'):
        box=json.loads(boxfile.read_text())['detections'][0]['xyxy_pixels']
        if box!=p['box']:continue
        if not np.array_equal(np.asarray(Image.open(boxfile.parent/'raw.png')),frame.rgb):continue
        with np.load(boxfile.parent/'masks.npz') as batch:mask=batch['masks'][p['candidate_index']].squeeze().astype(bool)
    if mask is None:raise RuntimeError('historical selected mask unavailable; do not invent replay evidence')
    with tempfile.TemporaryDirectory() as tmp:
        bench=Workbench(SimpleNamespace(world=world),tmp);bench.regions[p['region_id']]=(frame,mask);bench.presented_regions.add(p['region_id'])
        session=CodingSession(bench.handle)
        try:
            wrong=session.execute("h=world.get_hypothesis(name='scene_candidate_3'); h[0]")
            assert not wrong['ok'] and 'KeyError: 0' in wrong['error']
            correct=session.execute("print(h['id'],h['observation_ids'])")
            assert correct['ok']
            checks.append(dict(check='actual_get_hypothesis_shape',passed=True))
            bad=session.execute("perception.bind_target(region_id="+repr(p['region_id'])+",hypothesis_id=4,position=[0,0,1],review={})")
            assert bad['diagnostic']['failure_code']=='hypothesis_source_mismatch'
            assert not world.target_measurements
            checks.append(dict(check='actual_old_hypothesis_new_view_rejected',passed=True,diagnostic=bad['diagnostic']))
        finally:session.close()
    return dict(scope='host-only offline replay, no model/robot operations',missing_historical_rgb=missing_raw,
        limitation='Historical RGB absent for listed frames; replay checks record shape/provenance only, not their visual identity.',
        checks=checks,projection=projection,passed=all(c['passed'] for c in checks))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('baseline');p.add_argument('--output',required=True);a=p.parse_args()
    result=replay(a.baseline);Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result))
