"""Export a bounded, reviewable experiment bundle without world-map snapshots."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def export(run,output):
    run=Path(run).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    allowed={'run.json','task_graph.json','code_manifest.json','summary.json','policy.py',
        'decision.json','plan.json','planner_attempts.jsonl','target_resolution.jsonl',
        'execution.jsonl','motion_events.jsonl','task_graph_before.json','task_graph_after.json',
        'semantic_proposals.jsonl','video.mp4','observation_before.npz','observation_after.npz','experiment_interruption.json'}
    files=[p for p in run.rglob('*') if p.is_file() and
        (p.name in allowed or p.name.startswith('planner_view_') or p.parent.name=='search_views'
         or (p.parent.name=='code_snapshot' and p.suffix=='.py') or 'post_run_validation' in p.relative_to(run).parts)]
    manifest={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report=dict(run=str(run),rounds=[],files=manifest,
        note='Actual run evidence; neither model claims nor localization alone prove task success.')
    if (run/'run.json').exists():report['task_success']=json.loads((run/'run.json').read_text()).get('success')
    for p in sorted(run.glob('round_*/summary.json')):
        data=json.loads(p.read_text());report['rounds'].append({k:data.get(k) for k in
            ['round','active_task_node','node_status','reason_code','outcome_reason','n_primitives',
             'control_steps','elapsed_seconds','new_recognition_results','env_success']})
    report_path=run/'search_export_report.json';report_path.write_text(json.dumps(report,indent=2))
    with tarfile.open(output,'w:gz') as archive:
        for path in files+[report_path]:archive.add(path,arcname=str(Path(run.name)/path.relative_to(run)))
    print(json.dumps(dict(archive=str(output),bytes=output.stat().st_size,
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),report_path=str(report_path),
        task_success=report.get('task_success'),round_count=len(report['rounds']))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('output');args=p.parse_args()
    export(args.run,args.output)
