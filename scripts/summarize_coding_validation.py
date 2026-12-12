"""Evidence summary; program execution is never called localization accuracy."""
import argparse
import json
from pathlib import Path


def summarize(root):
    results=[]
    for run_file in sorted(Path(root).glob('*/run.json')):
        run=run_file.parent
        metadata=json.loads(run_file.read_text())
        world_file=run/'world'/'world.json'
        world=json.loads(world_file.read_text()) if world_file.exists() else {}
        rows=world.get('episode_records',{}).get('rows',[])
        cells=[json.loads(p.read_text()) for p in sorted(run.glob('round_*/cell_result.json'))]
        result=dict(task=metadata['task'],run_dir=str(run),status=metadata['status'],
            cells=len(cells),code_errors=[c.get('error','') for c in cells if not c.get('ok')],
            hypotheses=sum(r['kind']=='ObjectHypothesis' for r in rows),
            measurements=sum(r['kind']=='Measurement' for r in rows),
            plans=sum(r['kind']=='PlanRecord' for r in rows),
            geometric_targets=len(world.get('target_measurements',[])),
            manual_identity_review='not_performed',
            approach_contact_effect='not_tested_in_localization_scope',
            localization_verified=False)
        results.append(result)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root')
    args=parser.parse_args()
    result=summarize(args.root)
    Path(args.root,'evidence_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
