"""Read-only post-episode audit. Never import the robot runtime or model clients."""
import collections
import hashlib
import json
from pathlib import Path
import sys


def collect(root):
    root=Path(root)
    if not (root/'environment_after.json').is_file():raise ValueError('batch still open')
    summary=json.loads((root/'outputs/localization/latest_summary.json').read_text())
    rows=[]
    for row in summary:
        run=root/row['run_dir'];report=json.loads((run/'run.json').read_text())
        world=json.loads((run/'world/world.json').read_text())
        ledger=world.get('episode_records',{}).get('rows',[])
        actions=[r['payload'] for r in ledger if r['kind']=='ActionRecord']
        review=json.loads((run/'independent_truth/review.json').read_text())
        errors=[]
        for p in sorted(run.glob('round_*/cell_result.json')):
            cell=json.loads(p.read_text())
            if not cell.get('ok'):errors.append(dict(round=p.parent.name,
                failure_phase=cell.get('failure_phase'),diagnostic=cell.get('diagnostic'),
                error_tail=(cell.get('error') or '')[-450:]))
        requests=report.get('model_requests',[]);attempts=report.get('model_attempts',[])
        rows.append(dict(row,errors=errors,actions=dict(collections.Counter(a.get('operation','unknown') for a in actions)),
            executed_observation_motion_count=sum(a.get('operation') in {'move_arm','move_base','move_torso','set_eef_orientation'}
                and (a.get('executed_steps',0)>0 or (a.get('result') or {}).get('steps',0)>0) for a in actions),
            motion_count_scope='receipts with executed_steps or steps > 0; requests without measured execution are not counted as movement',
            candidate_count=len(review.get('candidate_reviews',[])),
            candidate_verdicts=dict(collections.Counter(c.get('verdict','unknown') for c in review.get('candidate_reviews',[]))),
            publications=review.get('published_bindings',[]),model_requests=requests,
            attempts=attempts,transport_retries=sum(a.get('attempt',1)>1 for a in attempts),
            uncertain_cost_attempts=sum(a.get('cost')=='unknown_until_usage' and not a.get('usage') for a in attempts)))
    before=root/'environment_before.json';after=root/'environment_after.json'
    return dict(root=str(root),fingerprint=json.loads((root/'freeze.json').read_text())['fingerprint'],
        source_after=json.loads((root/'freeze_verification_after.json').read_text()),
        environment_unchanged=before.read_bytes()==after.read_bytes(),
        environment_sha256=hashlib.sha256(after.read_bytes()).hexdigest(),
        independent_passes=sum(r.get('independent_localization_passed') is True for r in rows),
        episodes=rows,formal_started=False,contact_unlocked=False,
        budget_scope='actual provider usage; unknown attempts are not assigned fabricated token counts or prices')


if __name__=='__main__':
    output=Path(sys.argv[1]);result=[collect(p) for p in sys.argv[2:]]
    output.write_text(json.dumps(result,indent=2));print(json.dumps(dict(output=str(output),
        bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest())))
