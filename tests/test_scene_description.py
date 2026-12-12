import json
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation


class SceneDescriptionTests(unittest.TestCase):
    def test_neutral_task_free_source_linked_opinion_and_cache(self):
        world=WorldService()
        frames=[]
        for camera in ('left','right'):
            frames.append(Observation(camera,camera,0,0.,np.ones((8,8)),np.eye(4),
                np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8)))
        world.ingest(frames)
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world,active_node_goal='SECRET_TASK_CONTEXT'),root)
            calls=[]
            def client(messages):
                calls.append(messages)
                return {'objects':[dict(label='candidate fixture',camera_id='right',
                    box_normalized_999=[0,0,999,999],visible_features=['glass','controls'])]}
            bench.semantic_client=client
            bench.semantic_model_version='test-model'
            result=bench.call('perception','describe_scene')
            self.assertNotIn('SECRET_TASK_CONTEXT',json.dumps(calls))
            self.assertEqual(sum(p['type']=='image_url' for p in calls[0][0]['content']),2)
            hypothesis=result['hypotheses'][0]
            self.assertEqual(hypothesis['observation_ids'],['right'])
            self.assertEqual(hypothesis['payload']['identity_status'],'unverified_model_opinion')
            self.assertEqual(hypothesis['payload']['coordinate_transform']['box'],[0,0,8,8])
            self.assertFalse(world.target_measurements)
            self.assertEqual(result,bench.call('perception','describe_scene'))
            self.assertEqual(len(calls),1)
            bench.call('world','reject',record_id=hypothesis['id'],reason='contradicted')
            with self.assertRaises(ValueError):bench.call('perception','describe_scene')

    def test_unknown_methods_and_record_types_are_actionable(self):
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=WorldService()),root)
            with self.assertRaisesRegex(ValueError,'available methods:.*segment'):
                bench.call('perception','ground')
            with self.assertRaisesRegex(ValueError,'target_status'):
                bench.call('world','query',kind='target')
