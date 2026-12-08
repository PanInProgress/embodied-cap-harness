"""Run 2-3 RoboCasa search episodes; stop at localization, never manipulate.

Task names select simulator scenes only. The contextual planner, not a task-name
mapping, chooses the current object, interaction part and search situation.
"""
import argparse
import json
import os
from pathlib import Path
import sys

TASKS = ['CloseDrawer', 'OpenMicrowave', 'TurnOnSinkFaucet']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    parser.add_argument('--seed',type=int,default=3)
    parser.add_argument('--rounds',type=int,default=8)
    parser.add_argument('--output',default='outputs/contextual_localization')
    parser.add_argument('--key-stdin',action='store_true')
    args=parser.parse_args()
    if args.key_stdin:
        os.environ['DASHSCOPE_API_KEY']=sys.stdin.readline().strip()
    if not os.environ.get('DASHSCOPE_API_KEY'):
        raise SystemExit('model key unavailable')
    from embodied_cap_harness.runtime.harness import Harness
    reports=[]
    for task in args.tasks:
        # Read the benchmark's language after reset. No object IDs/poses are supplied.
        h=Harness(task,'Use the episode instruction to identify the current interaction target.',
            seed=args.seed,max_rounds=args.rounds,out_root=args.output,localization_only=True,
            semantic_labeler=None,max_slots_semantic=0)
        h.supplied_plan='Contextual three-state search only; stop before approach or manipulation.'
        h.initial_task_nodes=[dict(id='locate_target',type='locate',
            goal='Use the episode instruction and observations to identify and localize the currently needed object and interaction part.',
            depends_on=[],inputs={},outputs=['target_ref'],acceptance=dict(kind='target_localized',require_3d=True))]
        result=h.run()
        reports.append(dict(task=task,run_dir=h.run_dir,localization_passed=result.get('localization_passed',False),
                            rounds=len(result['rounds']),scope=result['scope']))
    Path(args.output).mkdir(parents=True,exist_ok=True)
    (Path(args.output)/'latest_summary.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(reports),flush=True)


if __name__=='__main__':
    main()