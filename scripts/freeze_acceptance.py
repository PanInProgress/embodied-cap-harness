"""Create a secret-free reproducible code/config snapshot without changing source."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--name',required=True)
    parser.add_argument('--phase',choices=('diagnostic','formal'),default='formal')
    parser.add_argument('--model',default='qwen3.8-flash')
    args=parser.parse_args()
    if not args.name.replace('_','').isalnum():raise SystemExit('invalid snapshot name')
    root=Path(__file__).resolve().parents[1]
    out=root/'docs/validation/localization_acceptance'/args.name;out.mkdir(parents=True,exist_ok=True)
    files=sorted(p for folder in ('src','scripts','tests') for p in (root/folder).rglob('*.py'))
    files += [root/'pyproject.toml',root/'requirements.txt',root/'docs/localization_acceptance_plan.md',
              root/'docs/validation/localization_acceptance/run_acceptance.sh',root/'scripts/evaluation_targets.json',
              root/'docs/r7_reliability_plan.md',root/'docs/r8_execution_plan.md',root/'docs/r10_execution_plan.md',
              root/'docs/robocasa_full_task_readiness_plan.md',root/'docs/episode_trace_format.md']
    hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    config=dict(tasks=['CloseDrawer','OpenMicrowave','TurnOnSinkFaucet'],seed=3,repeats=3,rounds=18,
        model=args.model,enable_thinking=False,max_tokens=6000,scope='localization_only',
        independent_review_required=True,contact_requires_all_nine_localizations=True)
    config.update(phase=args.phase,repeats=1 if args.phase=='diagnostic' else 3,
        prompt_token_target=30000,evaluator='post_agent_CAD_visible_surface_v1')
    config.update(camera_size=[640,480],sam_checkpoint_name='sam3.pt',sam_worker_environment='hexa',
        trace_schema='episode_trace_v1',candidate_comparison='same_source_local_crop_v1',
        sam_prompt_mode='instance_box_xyxy_pixels_v2',
        environment_versions_required=True,model_transport='cloud_direct',
        entrypoint='scripts/run_cloud_direct.py',credential_mode='stdin_process_memory',
        model_http_timeout_seconds=[10,120],policy_cell_seconds=900,
        geometry_parameters='versioned in geometry_workbench.py and workbench.py')
    fingerprint=hashlib.sha256(json.dumps(dict(files=hashes,config=config),sort_keys=True).encode()).hexdigest()
    manifest=out/'freeze.json';manifest.write_text(json.dumps(dict(fingerprint=fingerprint,files=hashes,config=config),indent=2))
    archive=root/(args.name+'.tar.gz')
    with tarfile.open(archive,'w:gz') as bundle:
        for p in files:bundle.add(p,arcname=p.relative_to(root).as_posix())
        bundle.add(manifest,arcname='freeze.json')
    print(json.dumps(dict(fingerprint=fingerprint,files=len(files),archive=str(archive))))


if __name__=='__main__':main()
