"""Real RoboCasa yaw servo acceptance; does not claim drawer task success."""
import os,json,time
from pathlib import Path
for key,value in dict(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',HARNESS_GPU_PERCEPTION='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1').items():
    os.environ.setdefault(key,value)
import numpy as np
from embodied_cap_harness.runtime.harness import Harness,result_to_dict
from embodied_cap_harness.motion.primitives import PrimitiveContext

h=Harness('CloseDrawer','Close the left drawer.',seed=3,max_rounds=1,img=640,
    semantic_labeler=None,max_slots_semantic=0,out_root=os.environ.get('HARNESS_OUTPUT_ROOT','outputs/base_axis_acceptance'))
obs=h.env.reset()
ctx=PrimitiveContext(h.env,world=h.world,segment_fn=h._segment,
    observe=lambda obs,step:h._segment(obs,step,force=True),
    check_corridor=h._check_corridor,check_base_path=h._check_base_path,
    visibility_map=h.world,fast_motion_check=h._fast_motion_check)
try:
    obs=ctx.observe_now(force=True);initial=ctx.base_pose(obs);start=time.monotonic()
    result=ctx.move_base(np.r_[initial[:2],initial[2]+np.pi/3])
    obs=ctx.observe_now(force=True);final=ctx.base_pose(obs)
    report=dict(scope='real yaw-servo acceptance only; not a drawer task rollout',
        initial_pose=initial.tolist(),final_pose=final.tolist(),
        actual_yaw_delta_rad=float(np.arctan2(np.sin(final[2]-initial[2]),np.cos(final[2]-initial[2]))),
        axis_translation_m=float(np.linalg.norm(final[:2]-initial[:2])),
        elapsed_seconds=time.monotonic()-start,result=result_to_dict(result),
        world_version=h.world.snapshot().version,observations=[f.observation_id for f in h.world.snapshot().current])
    output=Path(h.run_dir)/'rotation_report.json'
    output.write_text(json.dumps(report,indent=2))
    print('REPORT',output,flush=True)
    print(json.dumps({k:report[k] for k in ['initial_pose','final_pose','actual_yaw_delta_rad','axis_translation_m','elapsed_seconds']}))
    print('RESULT',result.ok,result.reason,result.steps,flush=True)
finally:h.world.close();h.env.close()
