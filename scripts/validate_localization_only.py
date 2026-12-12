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


def rendering_failure(error):
    return any(marker in str(error) for marker in (
        'Cannot initialize a EGL device display','EGL_BAD_DISPLAY','EGL_NOT_INITIALIZED'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    parser.add_argument('--seed',type=int,default=3)
    parser.add_argument('--rounds',type=int,default=8)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--model',default='qwen3.8-flash')
    parser.add_argument('--output',default='outputs/contextual_localization')
    parser.add_argument('--key-stdin',action='store_true')
    args=parser.parse_args()
    if args.key_stdin:
        os.environ['DASHSCOPE_API_KEY']=sys.stdin.readline().strip()
    if not os.environ.get('HARNESS_MODEL_MAILBOX'):
        from embodied_cap_harness.runtime.credentials import model_key
        model_key() # also supports explicitly authorized stdin/process-memory scope
    from embodied_cap_harness.runtime.harness import Harness
    reports=[]
    if not 1<=args.repeats<=10:raise SystemExit('repeats must be 1..10')
    for repeat,task in ((r,t) for r in range(1,args.repeats+1) for t in args.tasks):
        # Read the benchmark's language after reset. No object IDs/poses are supplied.
        h=Harness(task,'Use the episode instruction to identify the current interaction target.',
            seed=args.seed,max_rounds=args.rounds,out_root=args.output,localization_only=True,
            semantic_labeler=None,max_slots_semantic=0)
        h.supplied_plan='Contextual three-state search only; stop before approach or manipulation.'
        h.offline_evaluation=True
        h.coding_model=args.model
        h.initial_task_nodes=[dict(id='locate_target',type='locate',
            goal='Use the episode instruction and observations to identify and localize the currently needed object and interaction part.',
            depends_on=[],inputs={},outputs=['target_ref'],acceptance=dict(kind='target_localized',require_3d=True))]
        try:
            result=h.run()
            report=dict(task=task,repeat=repeat,run_dir=h.run_dir,
                program_status=result.get('status'),agent_binding_exists=False,
                independent_localization_passed=result.get('independent_localization_passed'),localization_passed=False,
                independent_evaluation=result.get('independent_evaluation'),token_usage_summary=result.get('token_usage_summary'),
                rounds=len(result['rounds']),scope=result['scope'])
            checkpoint=Path(h.run_dir)/'world/world.json'
            if checkpoint.exists():
                state=json.loads(checkpoint.read_text())
                report['agent_binding_exists']=any(t.get('semantic_evidence',{}).get('source')=='workbench_mask_review'
                    and not t.get('semantic_evidence',{}).get('revoked') for t in state.get('target_measurements',[]))
        except Exception as error:
            report=dict(task=task,repeat=repeat,run_dir=h.run_dir,program_status='interrupted',
                error=type(error).__name__+': '+str(error),independent_localization_passed=None,localization_passed=False)
        finally:
            try:h.env.close()
            except Exception:pass
        reports.append(report)
        Path(args.output).mkdir(parents=True,exist_ok=True)
        temporary=Path(args.output)/'latest_summary.tmp'
        temporary.write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf8')
        temporary.replace(Path(args.output)/'latest_summary.json')
        if report.get('program_status')=='evidence_trace_incomplete' or (
            report.get('program_status')=='interrupted' and 'evidence_trace_unavailable' in report.get('error','')):
            raise SystemExit('evidence recording failed; preserve partial effects and stop cohort, no next episode or automatic replay')
        if report.get('program_status')=='interrupted' and rendering_failure(report.get('error','')):
            raise SystemExit('rendering backend initialization failed; preserve evidence and stop batch')
        if report.get('program_status')=='interrupted' and 'local_model_relay' in report.get('error',''):
            raise SystemExit('model transport interrupted; preserve evidence, never replay actions')
    Path(args.output).mkdir(parents=True,exist_ok=True)
    (Path(args.output)/'latest_summary.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(reports),flush=True)


if __name__=='__main__':
    main()
