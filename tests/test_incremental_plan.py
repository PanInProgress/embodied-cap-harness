import unittest
from embodied_cap_harness.planning.episode_plan import EpisodePlan,Subgoal

def guard(value):return dict(verdict=value,reason='test evidence',evidence=[dict(kind='observation',value='a')])

class IncrementalFSMTests(unittest.TestCase):
    def test_declaration_and_cancel_are_recorded_without_tick(self):
        changes=[]
        p=EpisodePlan(on_change=changes.append)
        p.add('inspect',Subgoal('seen',lambda c:guard('true'),{}, {'view':None},'view',lambda c:guard('unknown'),lambda c,e:'failed'))
        self.assertEqual(changes[-1]['records']['inspect']['status'],'pending')
        p.cancel('inspect','task changed')
        self.assertEqual(changes[-1]['records']['inspect']['status'],'cancelled')
    def test_deferred_state_waits_and_can_be_implemented_without_reset(self):
        calls=[];p=EpisodePlan()
        p.add('locate',Subgoal('localized',lambda c:guard('true'),{},
            {'inspect':lambda c:dict(guard('true'),event='ready'),'measure':None},'inspect',
            lambda c:guard('unknown'),lambda c,e:'needs_planning',transitions={('inspect','ready'):'measure',('measure','ready'):'done'}))
        self.assertEqual(p.tick('locate',{})['state'],'measure')
        self.assertEqual(p.tick('locate',{})['status'],'waiting_implementation')
        p.implement('locate','measure',lambda c:calls.append('measured') or dict(guard('true'),event='ready'),'measurement method selected')
        self.assertEqual(p.tick('locate',{})['state'],'done')
        self.assertEqual(calls,['measured'])
        self.assertEqual(p.tick('locate',{})['status'],'waiting_verification')
        self.assertNotEqual(p.records['locate']['status'],'completed')
    def test_true_without_evidence_still_rejected(self):
        p=EpisodePlan()
        with self.assertRaises(ValueError):p.assessment(dict(verdict='true',reason='guess',evidence=[]))
    def test_typo_state_not_automatically_declared(self):
        p=EpisodePlan()
        with self.assertRaisesRegex(ValueError,'meausre'):
            p.add('x',Subgoal('g',lambda c:guard('true'),{}, {'inspect':None},'inspect',lambda c:guard('unknown'),lambda c,e:'failed',transitions={('inspect','ready'):'meausre'}))

if __name__ == '__main__': unittest.main()

