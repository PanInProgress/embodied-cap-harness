"""Short action segments retain low-level feedback and interruption."""
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from embodied_cap_harness.motion.motion_loop import execute_translation


class SegmentContext:
    def __init__(self,block_at=None):
        self.step_count=0;self.position=np.zeros(3);self.flushes=[];self.commands=[]
        self.block_at=block_at;self.full_updates=0;self.world_step=0
        self.env=SimpleNamespace(control_freq=20,robots=[SimpleNamespace(part_controllers={
            'right':SimpleNamespace(input_ref_frame='world')})])
    def observe_now(self,**kw):return {}
    def capture_invariants(self,obs):return {'orientation':np.array([0.,0.,0.,1.])}
    def eef_pos(self,obs):return self.position.copy()
    def eef_quat(self,obs):return np.array([0.,0.,0.,1.])
    def perception_frame(self,obs):return {'world_version':self.world_step,'world_step':self.world_step}
    def check_invariants(self,*a,**kw):return ''
    def perception_health(self,*a):return ''
    def check_corridor(self,*a):return self.fast_motion_check({},self.step_count,None,None)
    def fast_motion_check(self,obs,step,start,end):
        return {'state':'blocked' if self.block_at is not None and step>=self.block_at else 'clear'}
    def step(self,arm6,update_world=True):
        self.commands.append(np.array(arm6));self.position+=np.array(arm6[:3])*.01;self.step_count+=1
        if update_world:self.full_updates+=1;self.world_step=self.step_count
        return {}
    def flush_world(self,obs):self.flushes.append(self.step_count);self.world_step=self.step_count


class TranslationSegments(unittest.TestCase):
    def run_motion(self,ctx,steps):
        def route(start,target,check,*a,**kw):
            evidence=check(start,target,ctx.step_count)
            return ([target] if evidence['state']=='clear' else None),evidence
        with patch.dict(os.environ,{'HARNESS_TRANSLATION_SEGMENT_STEPS':'5'}),patch(
                'embodied_cap_harness.motion.motion_loop.route',side_effect=route),patch(
                'embodied_cap_harness.motion.reachability.validate_cartesian_path',return_value={'ok':True}):
            return execute_translation(ctx,np.array([.05,0,0]),lambda p:True,
                max_steps=steps,wait_budget=0)
    def test_five_steps_one_fusion_and_unchanged_total_step_budget(self):
        ctx=SegmentContext();r=self.run_motion(ctx,5)
        self.assertEqual(ctx.step_count,5);self.assertEqual(ctx.flushes,[5])
        self.assertEqual(ctx.full_updates,0);self.assertEqual(r.reason,'motion_budget_exhausted')
    def test_new_obstacle_interrupts_before_next_command_and_flushes(self):
        ctx=SegmentContext(block_at=2);r=self.run_motion(ctx,10)
        self.assertEqual(ctx.step_count,2);self.assertEqual(ctx.flushes,[2])
        self.assertEqual(r.reason,'path_occluded')
    def test_each_command_uses_new_position(self):
        ctx=SegmentContext()
        with patch.dict(os.environ,{'HARNESS_TRANSLATION_SEGMENT_STEPS':'5'}),patch(
                'embodied_cap_harness.motion.motion_loop.route',return_value=([np.array([.041,0,0])],{'state':'clear'})),patch(
                'embodied_cap_harness.motion.reachability.validate_cartesian_path',return_value={'ok':True}):
            execute_translation(ctx,np.array([.041,0,0]),lambda p:True,max_steps=5)
        # The command becomes smaller after approaching the target; it is not
        # five blind copies of the first command.
        self.assertLess(ctx.commands[-1][0],ctx.commands[0][0])

    def test_no_fast_sensor_adapter_falls_back_to_single_step(self):
        ctx=SegmentContext();ctx.fast_motion_check=None
        ctx.check_corridor=lambda *a:{'state':'clear'}
        self.run_motion(ctx,5)
        self.assertEqual(ctx.full_updates,5);self.assertEqual(ctx.flushes,[])

    def test_sensor_error_flushes_executed_motion_before_propagating(self):
        ctx=SegmentContext();ctx.check_corridor=lambda *a:{'state':'clear'}
        ctx.fast_motion_check=lambda *a:(_ for _ in ()).throw(RuntimeError('sensor failed'))
        with self.assertRaisesRegex(RuntimeError,'sensor failed'):self.run_motion(ctx,5)
        self.assertEqual(ctx.step_count,1);self.assertEqual(ctx.flushes,[1])

    def test_fast_unknown_requests_fusion_without_spending_replan_budget(self):
        ctx=SegmentContext();ctx.check_corridor=lambda *a:{'state':'clear'}
        ctx.fast_motion_check=lambda *a:{'state':'unknown'}
        r=self.run_motion(ctx,10)
        self.assertEqual(ctx.step_count,10)
        self.assertEqual(r.replans,1)
        self.assertEqual(r.reason,'motion_budget_exhausted')

    def test_arrival_stops_with_feedback_and_publishes_final_world(self):
        ctx=SegmentContext();r=self.run_motion(ctx,100)
        self.assertTrue(r.success)
        self.assertLessEqual(r.residual,.012)
        self.assertEqual(ctx.world_step,ctx.step_count)
        self.assertTrue(np.allclose(ctx.commands[-1],0.))
        self.assertLess(ctx.step_count,100)


if __name__=='__main__':unittest.main()
