"""Evidence and recovery contract regression checks; no simulator rollout."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from embodied_cap_harness.motion.preposition import execute_prefix
from embodied_cap_harness.motion.motion_loop import execute_translation


class MotionContracts(unittest.TestCase):
    def test_base_motion_uses_native_mobile_mode_without_arm_countermotion(self):
        from embodied_cap_harness.motion.primitives import PrimitiveContext
        ctx=object.__new__(PrimitiveContext)
        ctx.env=SimpleNamespace(robots=[SimpleNamespace(create_action_vector=lambda p:p)])
        self.assertEqual(ctx._action(base=[0,0,.5],arm6=np.zeros(6))['base_mode'],1)
        self.assertEqual(ctx._action(torso=[.2],arm6=np.zeros(6))['base_mode'],1)
        self.assertNotIn('base_mode',ctx._action(arm6=np.zeros(6)))

    def test_base_pose_uses_yaw_axis_not_offset_support_sensor(self):
        import mujoco
        from embodied_cap_harness.motion.reachability import planar_base_pose,base_configuration_path
        m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="slide" axis="1 0 0"/><geom type="sphere" size=".02"/><body><joint type="slide" axis="0 1 0"/><geom type="sphere" size=".02"/><body><joint type="hinge" axis="0 0 1"/><geom type="sphere" size=".1"/><site name="center" pos=".21 0 0"/></body></body></body></worldbody></mujoco>')
        d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        initial=d.site_xpos[0].copy();d.qpos[2]=.5;mujoco.mj_forward(m,d)
        obs={'robot0_base_pos':d.site_xpos[0].copy(),'robot0_base_quat':[0,0,np.sin(.25),np.cos(.25)]}
        env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=m),data=d),
            robots=[SimpleNamespace(part_controllers={'base':SimpleNamespace(qpos_index=[0,1,2])})],
            _get_observations=lambda:obs)
        self.assertGreater(np.linalg.norm(obs['robot0_base_pos']-initial),.1)
        np.testing.assert_allclose(planar_base_pose(env,obs),[0,0,.5],atol=1e-8)
        old=d.qpos.copy();self.assertEqual(base_configuration_path(env,[0,0,.8])['state'],'clear')
        np.testing.assert_allclose(d.qpos,old)

    def test_yaw_with_small_xy_drift_does_not_request_self_interior_translation(self):
        from embodied_cap_harness.motion.motion_loop import execute_base
        checks=[];commands=[]
        obs={'robot0_base_pos':np.array([.003,0,.7]),'robot0_base_quat':np.array([0.,0.,0.,1.])}
        def check(start,target,step):checks.append(np.asarray(target));return {'state':'clear'}
        ctx=SimpleNamespace(step_count=0,observe_now=lambda **kw:obs,capture_invariants=lambda o:{},
            perception_frame=lambda o:{'world_version':0},check_invariants=lambda *a,**kw:'',
            perception_health=lambda f:'',check_base_path=check,
            step=lambda **kw:commands.append(kw) or obs)
        execute_base(ctx,np.array([0.,0.,1.]),max_steps=1)
        self.assertTrue(checks)
        np.testing.assert_allclose(checks[0][:2],obs['robot0_base_pos'][:2])
        np.testing.assert_allclose(commands[0]['base'][:2],[0,0])

    def test_planning_timeout_keeps_blocking_evidence(self):
        clock=[0.]
        def planner(*a,**kw):
            clock[0]=100.
            return None,{'state':'blocked','occupied':1}
        ctx=SimpleNamespace(step_count=0,observe_now=lambda **kw:{},
            capture_invariants=lambda o:{},perception_frame=lambda o:{'world_version':1,'world_step':0},
            eef_pos=lambda o:np.zeros(3),check_invariants=lambda *a,**kw:'',
            perception_health=lambda f:'',check_corridor=None)
        with patch('embodied_cap_harness.motion.motion_loop.time.monotonic',side_effect=lambda:clock[0]),patch(
                'embodied_cap_harness.motion.motion_loop.route',side_effect=planner):
            result=execute_translation(ctx,np.array([.1,0,0]),lambda p:True)
        self.assertEqual(result.reason,'motion_planning_timeout')
        self.assertEqual(result.checks['blocking_condition']['state'],'blocked')
        self.assertEqual(result.checks['last_planning_seconds'],100.)

    def test_final_pose_requires_orientation_restoration(self):
        q=[np.array([0.,0.,.1,np.sqrt(.99)])]
        ctx=SimpleNamespace(step_count=0,observe_now=lambda **kw:{},eef_pos=lambda o:np.zeros(3),
                            eef_quat=lambda o:q[0])
        def restore(*a,**kw):
            q[0]=np.array([0.,0.,0.,1.])
            return {'ok':True,'reason':'','steps':5}
        with patch('embodied_cap_harness.motion.preposition.restore_goal_orientation',side_effect=restore):
            result=execute_prefix(ctx,lambda:np.zeros(3),lambda:'',goal_quaternion=[0,0,0,1])
        self.assertEqual(result['status'],'achieved')
        self.assertLess(result['completion']['orientation_error_rad'],1e-6)
        self.assertEqual(result['motion_steps'],5)

    def test_last_allowed_waypoint_is_verified_before_budget_exit(self):
        position=[np.zeros(3)]
        def move(target,**kw):
            position[0]=np.asarray(target)
            return SimpleNamespace(ok=True,reason='',steps=1,residual=0.,checks={})
        ctx=SimpleNamespace(env=None,observe_now=lambda **kw:{},eef_pos=lambda o:position[0],
            eef_quat=lambda o:[0,0,0,1],check_corridor=None,step_count=0,move_arm=move)
        with patch('embodied_cap_harness.motion.preposition.plan_prefix',return_value={'waypoints':[[.1,0,0]]}):
            result=execute_prefix(ctx,lambda:np.array([.1,0,0]),lambda:'',max_legs=1)
        self.assertEqual(result['status'],'achieved')

    def test_observation_endpoint_must_really_have_visibility(self):
        from embodied_cap_harness.motion.active_view import execute_checked_view
        ctrl=SimpleNamespace(qpos_index=[0],initial_joint=np.array([0.]))
        env=SimpleNamespace(robots=[SimpleNamespace(part_controllers={'right':ctrl},
            robot_model=SimpleNamespace(arm_joints=['joint']))],sim=SimpleNamespace(
            data=SimpleNamespace(qpos=np.array([0.])),model=SimpleNamespace(
                joint_name2id=lambda n:0,jnt_range=np.array([[-1.,1.]]))))
        seen=[]
        def move(*a,**kw):
            seen.append(float(ctrl.initial_joint[0]))
            return SimpleNamespace(ok=True,reason='',steps=1)
        ctx=SimpleNamespace(env=env,step_count=0,observe_now=lambda **kw:{},move_arm=move)
        proposal={'kind':'translate','checkpoints':[{'position':[.01,0,0],'arm_configuration':[.2]}]}
        with patch('embodied_cap_harness.motion.observation_path.visibility',side_effect=lambda *a,**kw:
                {'in_fov':1,'opportunities':0}):
            result=execute_checked_view(ctx,None,proposal,np.array([[0,0,1.]]))
        self.assertEqual(result['reason'],'observation_endpoint_not_visible')
        self.assertEqual(seen,[.2])
        self.assertEqual(ctrl.initial_joint[0],0.)

    def test_closed_mesh_self_interior_uses_compiled_geometry_frame(self):
        import mujoco
        from embodied_cap_harness.perception.robot_visibility import RobotRayModel
        model=mujoco.MjModel.from_xml_string('<mujoco><asset><mesh name="tetra" vertex="0 0 0 .2 0 0 0 .2 0 0 0 .2" face="0 2 1 0 1 3 0 3 2 1 2 3"/></asset><worldbody><body name="robot0_link" pos="0 0 2"><geom type="mesh" mesh="tetra"/></body></worldbody></mujoco>')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=model),data=data))
        self.assertEqual(RobotRayModel(env).contains(np.array([[.05,.05,2.05],[-.05,.05,2.05]])).tolist(),[True,False])

    def test_actual_observation_visibility_loss_stops_next_checkpoint(self):
        from embodied_cap_harness.motion.active_view import execute_checked_view
        controller=SimpleNamespace(qpos_index=[0],initial_joint=np.zeros(1))
        env=SimpleNamespace(robots=[SimpleNamespace(part_controllers={'right':controller},
            robot_model=SimpleNamespace(arm_joints=['joint']))],
            sim=SimpleNamespace(data=SimpleNamespace(qpos=np.array([0.])),
                model=SimpleNamespace(joint_name2id=lambda name:0,jnt_range=np.array([[-1.,1.]]))))
        calls=[]
        def move(position,**kwargs):
            calls.append(position)
            return SimpleNamespace(ok=False,reason=kwargs['target_check'](),steps=0)
        ctx=SimpleNamespace(env=env,step_count=0,observe_now=lambda **kw:{},move_arm=move)
        proposal={'kind':'translate','checkpoints':[{'position':[.01,0,0]},{'position':[.02,0,0]}]}
        with patch('embodied_cap_harness.motion.observation_path.visibility',side_effect=[
                {'in_fov':1,'opportunities':1},{'in_fov':1,'opportunities':0}]):
            result=execute_checked_view(ctx,None,proposal,np.array([[0,0,1.]]))
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'],'observation_visibility_lost')
        self.assertEqual(len(calls),1)

    def test_observation_path_requires_fov_and_retains_acquisition(self):
        from embodied_cap_harness.motion.observation_path import visibility_contract
        self.assertEqual(visibility_contract([{'in_fov':2,'opportunities':0},
            {'in_fov':2,'opportunities':1}]),'')
        self.assertEqual(visibility_contract([{'in_fov':2,'opportunities':1},
            {'in_fov':2,'opportunities':0}]),'predicted_visibility_lost')
        self.assertEqual(visibility_contract([{'in_fov':0,'opportunities':0},
            {'in_fov':2,'opportunities':1}]),'observation_region_outside_fov')
        self.assertEqual(visibility_contract([{'in_fov':2,'opportunities':0}]),'no_endpoint_visibility')

    def test_pixel_center_projection_and_unprojection_agree(self):
        from embodied_cap_harness.perception.camera import calibrated_world_to_pixel
        with patch('embodied_cap_harness.perception.camera.CU.get_camera_transform_matrix',return_value=np.eye(4)):
            P=calibrated_world_to_pixel(None,'test',8,8)
        point=np.array([.5,.5,1.,1.])
        projected=P@point
        self.assertTrue(np.allclose(projected[:2],[0,0]))
        self.assertTrue(np.allclose(np.linalg.inv(P)@np.array([0,0,1,1]),point))

    def test_robot_only_ray_matches_known_cad_sphere(self):
        import mujoco
        from embodied_cap_harness.perception.robot_visibility import RobotRayModel
        model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="robot0_link" pos="0 0 2"><geom type="sphere" size=".2"/></body></worldbody></mujoco>')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=model),data=data))
        ray=RobotRayModel(env).camera(np.eye(4))
        self.assertAlmostEqual(ray(0,0),1.8,places=6)
        self.assertIsNone(ray(5,5))

    def test_failed_segment_not_resampled_as_full_goal(self):
        audited=[]
        ctx=SimpleNamespace(step_count=1,
            env=SimpleNamespace(_get_observations=lambda:{}),
            observe_now=lambda **kw:{},eef_pos=lambda o:np.zeros(3),
            eef_quat=lambda o:[0,0,0,1],check_corridor=None,
            visibility_map=SimpleNamespace(audit_corridor=lambda start,end,step:
                audited.append(np.asarray(end)) or {'summary':{'state':'unknown'}}),
            move_arm=lambda *a,**kw:SimpleNamespace(ok=False,
                reason='path_evidence_insufficient',residual=.1,steps=1,
                checks={'recovery_request':{'target':[.1,0,0]}}))
        with patch('embodied_cap_harness.motion.preposition.plan_prefix',return_value={'waypoints':[[.1,0,0]]}),patch(
                'embodied_cap_harness.motion.active_view.recover',return_value={'success':False,'reason':'no_checked_viewpoint'}):
            result=execute_prefix(ctx,lambda:np.array([.5,0,0]),lambda:'')
        self.assertEqual(result['reason'],'no_checked_viewpoint')
        self.assertTrue(np.allclose(audited[0],[.1,0,0]))

    def test_unknown_route_yields_to_recovery_without_replan_spin(self):
        class Context:
            step_count=7
            check_corridor=None
            def observe_now(self,**kw): return {}
            def capture_invariants(self,o): return {}
            def perception_frame(self,o):return {'world_version':1,'world_step':7}
            def eef_pos(self,o):return np.zeros(3)
            def check_invariants(self,*a,**kw):return ''
            def perception_health(self,f):return ''
            def step(self,**kw):raise AssertionError('must yield before stepping')
        with patch('embodied_cap_harness.motion.motion_loop.route',return_value=(None,{'state':'unknown','unknown':1})) as planner:
            result=execute_translation(Context(),np.array([.1,0,0]),lambda p:True)
        self.assertEqual(result.reason,'path_evidence_insufficient')
        self.assertEqual(planner.call_count,1)
        self.assertEqual(result.checks['recovery_request']['kind'],'active_observation')

    def test_recovery_replans_from_actual_pose(self):
        class Context:
            env=None; step_count=10; check_corridor=None
            visibility_map=SimpleNamespace(audit_corridor=lambda *a:{'summary':{'unknown':1}})
            def __init__(self): self.position=np.zeros(3)
            def observe_now(self,**kw): return {}
            def eef_pos(self,o): return self.position.copy()
            def eef_quat(self,o): return [0,0,0,1]
            def move_arm(self,p,**kw):
                self.position=np.asarray(p)
                return SimpleNamespace(ok=True,reason='',residual=0,steps=1)
        ctx=Context(); starts=[]
        def plan(env,start,target,*args):
            starts.append(start.copy())
            return ({'waypoints':[],'reason':'remaining_corridor_unknown'} if len(starts)==1
                    else {'waypoints':[[.3,0,0]],'reason':'checked_route'})
        def recover(c,*args,**kwargs):
            c.position=np.array([.1,.1,0])
            return {'success':True,'reason':'corridor_observed_clear'}
        with patch('embodied_cap_harness.motion.preposition.plan_prefix',side_effect=plan),patch('embodied_cap_harness.motion.active_view.recover',side_effect=recover):
            result=execute_prefix(ctx,lambda:np.array([.3,0,0]),lambda:'')
        self.assertEqual(result['status'],'achieved')
        self.assertTrue(np.allclose(starts[1],[.1,.1,0]))

if __name__=='__main__':unittest.main()
