"""Caches must never turn a newly observed obstacle into free space."""
import unittest
from unittest.mock import patch
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_queries import WorldQueries
from embodied_cap_harness.world.grid_surfaces import region_surfaces
from embodied_cap_harness.world.world_types import Detection
from tests.test_world_model import frame, plane_points


class ServoCacheContract(unittest.TestCase):
    def test_snapshot_reused_but_old_snapshot_keeps_old_evidence(self):
        world=WorldService();world.ingest([frame(0,2.)])
        before=world.snapshot()
        self.assertIs(before,world.snapshot())
        world.ingest([frame(1,1.)],update_entities=False)
        self.assertIsNot(before,world.snapshot())
        self.assertEqual(world.query_points([[0,0,1.]],before).states,(1,))
        self.assertEqual(world.query_points([[0,0,1.]]).states,(2,))

    def test_corridor_hit_is_defensive_and_new_obstacle_invalidates(self):
        world=WorldService();world.ingest([frame(0,2.)]);query=WorldQueries(world)
        first=query.corridor([0,0,.8],[0,0,1.])
        self.assertEqual(first['state'],'clear')
        first['state']='tampered'
        self.assertEqual(query.corridor([0,0,.8],[0,0,1.])['state'],'clear')
        self.assertEqual(world.performance['corridor_hits'],1)
        world.ingest([frame(1,1.)],update_entities=False)
        self.assertEqual(query.corridor([0,0,.8],[0,0,1.])['state'],'blocked')

    def test_index_matches_full_scan_and_survives_surface_removal(self):
        world=WorldService();world.ingest([frame(0,1.)])
        before=world.snapshot();low=np.array([-.08,-.08,.9]);high=np.array([.08,.08,1.1])
        expected={s.surface_id for s in before.surfaces.values()
                  if np.all(np.asarray(s.position)>=low) and np.all(np.asarray(s.position)<=high)}
        actual={s.surface_id for s in region_surfaces(before.surfaces,low,high)}
        self.assertEqual(actual,expected);self.assertTrue(actual)
        world.ingest([frame(1,2.)],update_entities=False)
        self.assertFalse(list(region_surfaces(world.snapshot().surfaces,low,high)))
        self.assertEqual({s.surface_id for s in region_surfaces(before.surfaces,low,high)},expected)

    def test_skipping_association_does_not_mark_entity_missing(self):
        world=WorldService();f=frame(0)
        world.ingest([f],[Detection(f.observation_id,plane_points(),(.1,.2,.3))])
        entities=dict(world.snapshot().entities)
        with patch.object(world,'_associate',side_effect=AssertionError('slow association ran')):
            world.ingest([frame(1,1.)],update_entities=False)
        self.assertEqual(dict(world.snapshot().entities),entities)
        self.assertEqual(world.query_points([[0,0,1.]]).states,(2,))


if __name__=='__main__':unittest.main()
