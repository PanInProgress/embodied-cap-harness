import json,hashlib,tarfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
base=Path('/root/r10_dev_20261211_03/outputs/localization')
run=next(base.glob('TurnOnSinkFaucet_seed*'));truth=json.loads((run/'independent_truth/review.json').read_text());world=json.loads((run/'world/world.json').read_text())
rows={r['id']:r for r in world['episode_records']['rows']}
out=Path('/root/r10_recovered_review');out.mkdir(exist_ok=True);index=[]
for review in truth['candidate_reviews']:
 rid=review['record_id']
 if (run/f'independent_review/region_{rid}.png').exists():continue
 p=rows[rid]['payload'];matches=[]
 for boxfile in run.glob('workbench/*/boxes.json'):
  meta=json.loads(boxfile.read_text());raw=boxfile.parent/'raw.png'
  if not raw.exists() or meta.get('method')=='derived_region':continue
  rgb=np.asarray(Image.open(raw).convert('RGB'))
  if hashlib.sha256(rgb.tobytes()).hexdigest()==review['rgb_sha256'] and tuple(meta['detections'][0]['xyxy_pixels'])==tuple(p['box']):matches.append((boxfile.parent,rgb))
 if len(matches)!=1:index.append(dict(record_id=rid,status='unknown',matches=len(matches)));continue
 folder,rgb=matches[0]
 with np.load(folder/'masks.npz') as data:mask=data['masks'][p['candidate_index']].squeeze().astype(bool)
 overlay=rgb.copy();overlay[mask]=(overlay[mask]*.5+np.array([0,255,0])*.5).astype(np.uint8)
 im=Image.fromarray(overlay);ImageDraw.Draw(im).rectangle(p['box'],outline='magenta',width=2);name=f'region_{rid}.png';im.save(out/name);Image.fromarray(rgb).save(out/f'region_{rid}_raw.png')
 index.append(dict(record_id=rid,status='recovered_exact_rgb_and_mask',source_observation=rows[rid]['observation_ids'][0],rgb_sha256=review['rgb_sha256'],image=name,image_sha256=hashlib.sha256((out/name).read_bytes()).hexdigest(),original_batch=str(folder),mask_sha256=hashlib.sha256((folder/'masks.npz').read_bytes()).hexdigest(),limitation='RGB and original SAM only; missing final checkpoint blob; no recovered projection or depth claimed'))
(out/'index.json').write_text(json.dumps(index,indent=2))
actions=json.loads(Path('/root/r10_actions.json').read_text());slim=[]
for batch in actions:
 a=[]
 for row in batch['actions']:
  result=row.get('result',{});checks=result.get('checks',{})
  a.append(dict(operation=row.get('operation'),arguments=row.get('arguments'),before=row.get('before'),after=row.get('after'),effect_confirmed=row.get('effect_confirmed'),status=result.get('status'),result_keys=list(result),actual_steps=result.get('steps'),displacement_m=checks.get('actual_eef_displacement_m'),execution_assessment=checks.get('execution_assessment')))
 slim.append(dict(batch=batch['batch'],run=batch['run'],actions=a))
(out/'actions.json').write_text(json.dumps(slim,indent=2))
archive=Path('/root/r10_recovered_review.tar.gz')
with tarfile.open(archive,'w:gz') as t:t.add(out,arcname='recovered')
print(json.dumps(dict(recovered=index,archive_bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),actions=slim)))
