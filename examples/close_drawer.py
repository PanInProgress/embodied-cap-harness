"""Typed-node real RoboCasa experiment; task graph supplied, not decomposed again."""
import os
for key,value in dict(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',HARNESS_GPU_PERCEPTION='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1').items():
    os.environ.setdefault(key,value)
from embodied_cap_harness.runtime.harness import Harness

h=Harness('CloseDrawer','Close the left drawer.',seed=3,max_rounds=8,img=640,
    semantic_labeler=None,max_slots_semantic=0,out_root=os.environ.get('HARNESS_OUTPUT_ROOT','outputs/typed_harness'))
h.supplied_plan='Confirm the open left drawer containing aluminium foil; adjust precontact pose; establish contact and push it closed; verify actual task completion.'
h.initial_task_nodes=[
 dict(id='locate_drawer',type='locate',goal='Identify the open left drawer containing aluminium foil; locate its visible front panel or its own handle as the interaction part for pushing it closed.',
      depends_on=[],inputs={},outputs=['target_ref'],acceptance=dict(kind='target_localized',require_3d=True)),
 dict(id='adjust_pose',type='act',goal='Reach a checked preapproach of the target and adjust the end-effector pose.',
      depends_on=['locate_drawer'],inputs={'target_ref':{'node':'locate_drawer','field':'target_ref'}},outputs=[],acceptance=dict(kind='preapproach')),
 dict(id='close_drawer',type='act',goal='Establish contact, push the drawer closed, and verify actual drawer displacement.',
      depends_on=['adjust_pose'],inputs={'target_ref':{'node':'locate_drawer','field':'target_ref'}},outputs=[],acceptance=dict(kind='drawer_motion')),
 dict(id='verify_task',type='terminate',goal='Verify the left drawer is closed using current evidence and check_success.',
      depends_on=['close_drawer'],inputs={},outputs=[],acceptance=dict(kind='task_complete'))]
h.run()
