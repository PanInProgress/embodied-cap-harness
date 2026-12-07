"""Real RoboCasa primitive through SDK/HTTP/worker; no model API calls."""
import os
for key, value in dict(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1').items():
    os.environ.setdefault(key, value)
import argparse
import json
from pathlib import Path
import time
import numpy as np
from embodied_cap_harness.runtime.harness import Harness, HarnessApi
from embodied_cap_harness.motion.primitives import PrimitiveContext
from embodied_cap_harness.runtime.execution_journal import ExecutionJournal
from embodied_cap_harness.runtime.python_policy import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['local', 'process'], default='process')
    args = parser.parse_args()
    h = Harness('CloseDrawer', 'Close the left drawer.', seed=3, max_rounds=1, img=640,
        semantic_labeler=None, max_slots_semantic=0,
        out_root=os.environ.get('HARNESS_OUTPUT_ROOT', 'outputs/http_robot_acceptance'))
    journal = None
    started = time.monotonic()
    report = dict(scope='real base-rotation primitive; not drawer-task success', mode=args.mode)
    try:
        h.env.reset()
        ctx = PrimitiveContext(h.env, world=h.world, segment_fn=h._segment,
            observe=lambda obs, step: h._segment(obs, step, force=True),
            check_corridor=h._check_corridor, check_base_path=h._check_base_path,
            visibility_map=h.world, fast_motion_check=h._fast_motion_check)
        before = ctx.base_pose(ctx.observe_now(force=True))
        api = HarnessApi(ctx, h.world)
        api.active_node_type, api.active_node_id = 'act', 'rotation_acceptance'
        api.frame_count = lambda: 0
        api.record = lambda row: None
        journal = ExecutionJournal(Path(h.run_dir) / 'execution.sqlite3', Path(h.run_dir).name)
        api.execution_journal, api.execution_episode_id = journal, Path(h.run_dir).name
        target = np.r_[before[:2], before[2] + np.pi / 3].tolist()
        source = ('def run(api):\n    r = api.move_base(' + repr(target) + ')\n'
                  '    return {"status":"done" if r.ok else "replan", "reason":r.reason}\n')
        (Path(h.run_dir) / 'policy.py').write_text(source)
        outcome = execute(source, api, isolated=args.mode == 'process')
        after = ctx.base_pose(ctx.observe_now(force=True))
        report.update(outcome=outcome, before=before.tolist(), after=after.tolist(),
            yaw_delta_rad=float(np.arctan2(np.sin(after[2]-before[2]), np.cos(after[2]-before[2]))),
            axis_translation_m=float(np.linalg.norm(after[:2]-before[:2])), steps=ctx.step_count,
            task_success=bool(h.env._check_success()), commands=journal.records())
        report['accepted'] = bool(outcome['status'] == 'done' and
            abs(report['yaw_delta_rad'] - np.pi / 3) <= .035)
    except BaseException as error:
        report.update(accepted=False, error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        path = Path(h.run_dir) / 'http_robot_report.json'
        path.write_text(json.dumps(report, indent=2))
        print('REPORT', path, flush=True)
        print(json.dumps({key: report.get(key) for key in ('mode', 'accepted', 'steps', 'yaw_delta_rad', 'elapsed_seconds', 'error')}), flush=True)
        if journal:
            journal.close()
        h.world.close()
        h.env.close()


if __name__ == '__main__':
    main()
