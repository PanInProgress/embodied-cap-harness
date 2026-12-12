"""Conservative contact gate: all nine, every publication, every visual verdict."""
import argparse
import json
import hashlib
from pathlib import Path


def gate(root):
    root=Path(root);repo=root.parents[1]
    def read(path,default):return json.loads(path.read_text()) if path.exists() else default
    manifest=read(repo/'freeze.json',{});config=manifest.get('config',{})
    rows=read(root/'latest_summary.json',[]);publications=read(root/'publication_index.json',[])
    human=read(root/'visual_reviews.json',[])
    human_map={(r['run'],r['binding_record_id']):r for r in human}
    expected={(t,r) for t in ('CloseDrawer','OpenMicrowave','TurnOnSinkFaucet') for r in (1,2,3)}
    failures=[]
    if config.get('phase')!='formal':failures.append('not_formal_cohort')
    if len(rows)!=9 or {(r['task'],r['repeat']) for r in rows}!=expected:failures.append('not_exactly_nine_independent_runs')
    if not all(r.get('independent_localization_passed') is True for r in rows):failures.append('episode_independent_localization_not_all_passed')
    for p in publications:
        if p['independent_review'].get('verdict')!='pass':failures.append('unaccepted_publication:'+p['run']+':'+str(p['record_id']))
        v=human_map.get((p['run'],p['record_id']))
        if not v or v.get('verdict')!='pass' or not v.get('reason') or not v.get('image_sha256'):
            failures.append('visual_review_missing_or_failed:'+p['run']+':'+str(p['record_id']))
        else:
            image=Path(p.get('image','missing'))
            if not image.is_absolute():image=repo/image
            if not image.is_file() or not image.resolve().is_relative_to(root.resolve()) or hashlib.sha256(image.read_bytes()).hexdigest()!=v['image_sha256']:
                failures.append('visual_review_image_mismatch:'+p['run']+':'+str(p['record_id']))
    if {r['run_dir'].split('/')[-1] for r in rows}!={p['run'] for p in publications}:failures.append('publication_coverage_incomplete')
    verification=read(repo/'freeze_verification_after.json',{})
    if verification.get('valid') is not True:failures.append('source_verification_missing_or_failed')
    before=read(repo/'environment_before.json',None);after=read(repo/'environment_after.json',None)
    if before is None or before!=after:failures.append('environment_not_verified_unchanged')
    if not all((r.get('token_usage_summary') or {}).get('max_prompt_tokens',float('inf'))<=30000 for r in rows):
        failures.append('context_budget_not_met')
    return dict(contact_unlocked=not failures,failures=failures,episodes=len(rows),publications=len(publications),
        false_release_count=sum(p['independent_review'].get('verdict')=='fail' for p in publications),
        principle='revoked bad publications still count; no 2-of-3 substitution')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args()
    result=gate(a.root);Path(a.root,'contact_gate.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
