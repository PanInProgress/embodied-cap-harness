import unittest
from unittest.mock import patch
import numpy as np
from types import SimpleNamespace
from embodied_cap_harness.motion.servo_cadence import servo_cadence


class CadenceContracts(unittest.TestCase):
    def context(self):
        calls=[]
        ctx=SimpleNamespace(step_count=0,_servo_cadence=None,flush_world=lambda obs:calls.append(ctx.step_count),
            env=SimpleNamespace(_get_observations=lambda:{}))
        return ctx,calls
    def test_five_tick_cap_and_final_flush(self):
        ctx,calls=self.context()
        with servo_cadence(ctx,'gripper',5) as cadence:
            for step in range(1,8):ctx.step_count=step;cadence.publish({})
        self.assertEqual(calls,[5,7]);self.assertIsNone(ctx._servo_cadence)
    def test_unknown_falls_back_to_every_tick_without_clearance_claim(self):
        ctx,calls=self.context()
        with servo_cadence(ctx,'torso',3,lambda obs:{'state':'unknown'}) as cadence:
            for step in range(1,4):ctx.step_count=step;cadence.publish({})
        self.assertEqual(calls,[1,2,3]);self.assertEqual(cadence.evidence['state'],'unknown')
    def test_blocked_motion_is_reported_by_guard(self):
        ctx,calls=self.context()
        with servo_cadence(ctx,'orientation',5,lambda obs:dict(state='blocked',reason='new_collision')) as cadence:
            self.assertEqual(cadence.reason({}),'new_collision')
    def test_exception_flushes_partial_execution_and_restores_control(self):
        ctx,calls=self.context()
        with self.assertRaises(RuntimeError):
            with servo_cadence(ctx,'gripper',5):ctx.step_count=2;raise RuntimeError('failure')
        self.assertEqual(calls,[2]);self.assertIsNone(ctx._servo_cadence)
    def test_guard_evaluated_once_per_tick(self):
        ctx,calls=self.context();seen=[]
        with servo_cadence(ctx,'orientation',5,lambda obs:seen.append(ctx.step_count) or {'state':'clear'}) as cadence:
            cadence.check({});cadence.check({});ctx.step_count=1;cadence.check({});cadence.check({})
        self.assertEqual(seen,[0,1])

    def test_full_fusion_invalidates_fast_guard_cache(self):
        ctx,calls=self.context();seen=[]
        with servo_cadence(ctx,'torso',1,lambda obs:seen.append(ctx.step_count) or {'state':'clear'}) as cadence:
            ctx.step_count=1;cadence.publish({});cadence.check({})
        self.assertEqual(seen,[1,1])

    def test_full_robot_collision_rejects_before_visual_query(self):
        from embodied_cap_harness.motion.primitives import PrimitiveContext
        ctx=object.__new__(PrimitiveContext)
        ctx.env=SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(qpos=np.array([0.]))))
        ctx.fast_motion_check=lambda *a:self.fail('must not authorize a colliding configuration')
        with patch('embodied_cap_harness.motion.reachability.joint_path_clear',return_value=False):
            result=ctx._configuration_guard([0],[.1])({})
        self.assertEqual(result['state'],'blocked')
        self.assertEqual(result['source'],'simulation_full_robot_collision_adapter')

    def test_missing_fast_visual_adapter_is_unknown(self):
        from embodied_cap_harness.motion.primitives import PrimitiveContext
        ctx=object.__new__(PrimitiveContext);ctx.fast_motion_check=None
        ctx.env=SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(qpos=np.array([0.]))))
        with patch('embodied_cap_harness.motion.reachability.joint_path_clear',return_value=True):
            result=ctx._configuration_guard([0],[.1])({})
        self.assertEqual(result['state'],'unknown')


if __name__=='__main__':unittest.main()
