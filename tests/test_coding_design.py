import unittest
import numpy as np
from embodied_cap_harness.planning.episode_plan import EpisodePlan, Subgoal
from embodied_cap_harness.perception.geometry_workbench import intersect_plane, triangulate, mask_cloud
from embodied_cap_harness.world.world_types import Observation


def assessment(verdict):
    return dict(verdict=verdict, reason='measured condition', evidence=[dict(kind='measurement', value=1)])


class DesignTests(unittest.TestCase):
    def test_camera_intrinsic_extrinsic_reconstruct_projection(self):
        from embodied_cap_harness.perception.geometry_workbench import camera_calibration
        angle=.7
        transform=np.eye(4)
        transform[:3,:3]=[[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]
        transform[:3,3]=[.2,-.4,1.]
        intrinsic=np.array([[500.,0,319.5],[0,500.,239.5],[0,0,1.]])
        k=np.eye(4);k[:3,:3]=intrinsic
        frame=Observation('a','head',0,0.,np.ones((2,2)),k@transform,
            np.zeros((2,2),bool),np.zeros((2,2),bool))
        result=camera_calibration(frame)
        np.testing.assert_allclose(result['intrinsics'],intrinsic,atol=1e-10)
        np.testing.assert_allclose(result['world_to_camera'],transform,atol=1e-10)
    def test_external_guard_evidence_is_validated(self):
        plan=EpisodePlan(evidence_validator=lambda evidence:False)
        with self.assertRaises(ValueError):
            plan.assessment(assessment('true'))
        self.assertEqual(plan.assessment(assessment('unknown'))['verdict'],'unknown')
    def test_timeout_recovery_and_revision_invalidate_downstream(self):
        now=[0.]
        plan=EpisodePlan(clock=lambda:now[0])
        spec=Subgoal('observed',lambda c:assessment('true'),{},
            {'waiting':lambda c:assessment('unknown')},'waiting',
            lambda c:assessment('false'),lambda c,e:'needs_planning',timeout=1.)
        plan.add('a',spec)
        plan.tick('a',{})
        now[0]=2.
        self.assertEqual(plan.tick('a',{})['status'],'needs_planning')
        child=Subgoal('child',lambda c:assessment('true'),{},spec.states,'waiting',
            lambda c:assessment('false'),spec.recovery,dependencies=('a',))
        plan.add('b',child)
        plan.records['b']['status']='completed'
        plan.revise('a',spec,'new evidence')
        self.assertEqual(plan.records['b']['status'],'pending')
        self.assertEqual(plan.history[-1]['kind'],'revision')

    def test_record_versions_and_observation_bound_cache(self):
        from embodied_cap_harness.world.episode_records import EpisodeRecords
        records = EpisodeRecords(lambda oid: oid in {'a', 'b'})
        row = records.append('ObjectHypothesis', {'category': 'handle'}, ['a'])
        records.reject(row['id'], 'spout, not handle')
        self.assertFalse(records.query()[0]['valid'])
        records.append('ObjectHypothesis', {'category': 'handle'}, ['b'], supersedes=0)
        self.assertEqual(len(records.query()), 2)
        with self.assertRaises(ValueError):
            records.append('Measurement', {}, ['invented'])
        self.assertNotEqual(records.cache_key(['a'], {}, 'v1'), records.cache_key(['b'], {}, 'v1'))

    def test_executable_guards_dependencies_recovery(self):
        plan = EpisodePlan(clock=lambda: 0.)
        calls = []
        spec = Subgoal('held', lambda c: assessment('true'), {},
            {'seek': lambda c: dict(assessment(c['guard']), event='found'),
             'verify': lambda c: calls.append('verify') or assessment('unknown')},
            'seek', lambda c: assessment(c.get('complete', 'false')),
            lambda c, e: 'needs_planning', transitions={('seek', 'found'): 'verify'})
        plan.add('grasp', spec)
        self.assertEqual(plan.tick('grasp', {'guard': 'unknown'})['state'], 'seek')
        self.assertEqual(plan.tick('grasp', {'guard': 'true'})['state'], 'verify')
        plan.tick('grasp', {})
        self.assertEqual(calls, ['verify'])
        self.assertEqual(plan.tick('grasp', {'complete': 'true'})['status'], 'completed')

    def test_geometry_and_degeneracy(self):
        def frame(uid, x):
            p = np.eye(4); p[0, 3] = -x
            return Observation(uid, uid, 0, 0., np.ones((8, 8))*2,
                p, np.zeros((8, 8), bool), np.zeros((8, 8), bool))
        a, b = frame('a', 0), frame('b', 1)
        np.testing.assert_allclose(intersect_plane(a, [2, 2], [0, 0, 1], -2)['position'], [4, 4, 2])
        np.testing.assert_allclose(triangulate([a, b], [[2, 2], [1.5, 2]])['position'], [4, 4, 2])
        with self.assertRaises(ValueError):
            triangulate([a, a], [[2, 2], [2, 2]])
        measured = mask_cloud(a, np.ones((8, 8), bool))
        self.assertFalse(measured['interaction_ready'])
        self.assertEqual(measured['quality']['valid_depth_fraction'], 1.)

    def test_persistent_worker_displays_and_error_recovery(self):
        from embodied_cap_harness.runtime.coding_session import CodingSession
        session = CodingSession(lambda op, args, kwargs: {'ok': True})
        try:
            self.assertTrue(session.execute('value=40\ndef plus(x): return x+2')['ok'])
            result = session.execute('display(plus(value))\ndisplay(Image.new("RGB", (2,2)))')
            self.assertEqual(result['displays'][0]['text'], '42')
            self.assertEqual(result['displays'][1]['type'], 'image')
            result=session.execute('display({"rgb":{"type":"image","mime":"image/png","data":"test"},"depth":[0]*100000,"observation_id":"a"})')
            self.assertEqual(result['displays'][0]['type'],'image')
            self.assertLess(len(result['displays'][1]['text']),1000)
            self.assertFalse(session.execute('raise ValueError("inspect me")')['ok'])
            self.assertEqual(session.execute('display(value)')['displays'][0]['text'], '40')
        finally:
            session.close()
