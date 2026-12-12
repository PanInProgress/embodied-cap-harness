import tempfile
import unittest
from dataclasses import dataclass
from enum import Enum
import numpy as np
from embodied_cap_harness.world.world_model import WorldService


class State(Enum):
    ARRIVED = 'arrived'


@dataclass
class Receipt:
    state: State
    position: object


class RecordSerializationTests(unittest.TestCase):
    def test_receipt_checkpoint_and_atomic_rejection(self):
        world = WorldService()
        records = world.episode_records
        row = records.append('ActionRecord', {'receipt': Receipt(State.ARRIVED, np.array([1., 2.])),
                                              'steps': np.int64(3)})
        self.assertEqual(row['payload']['receipt'], {'state': 'arrived', 'position': [1., 2.]})
        with tempfile.TemporaryDirectory() as root:
            world.save(root)
        with self.assertRaises(TypeError):
            records.append('PlanRecord', {'handler': lambda: None})
        self.assertEqual(len(records.rows), 1)

    def test_rejection_invalidates_transitive_measurements(self):
        records = WorldService().episode_records
        mask = records.append('Measurement', {'method': 'sam3_box'})
        cloud = records.append('Measurement', {'source_record_id': mask['id']})
        records.append('Measurement', {'source_record_id': cloud['id']})
        records.reject(mask['id'], 'wrong part')
        self.assertTrue(all(not row['valid'] for row in records.query()))
