"""Independent acceptance of persistent state, not controller workarounds."""
import unittest
import tempfile
from unittest.mock import patch
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation,Detection,RobotRecord


P=np.array([[50.,0,8,0],[0,50.,8,0],[0,0,1,0],[0,0,0,1]])


def frame(step,depth=2.,camera='camera',own=False,projection=P):
    image=np.full((16,16),depth,dtype=float)
    return Observation(f'ob-{step}-{camera}',camera,step,step*.05,image,projection,
                       np.full(image.shape,own,bool),np.zeros(image.shape,bool))


def plane_points(depth=2.,offset=0.):
    return tuple((float(x+offset),float(y),depth) for x in np.linspace(-.12,.12,5) for y in np.linspace(-.12,.12,5))


class WorldAcceptance(unittest.TestCase):
    def test_occlusion_keeps_exact_world_evidence(self):
        world=WorldService();world.ingest([frame(0)]);before=world.snapshot()
        point=np.array([[0,0,1.]])
        self.assertEqual(world.query_points(point,before).verdict,'supported')
        world.ingest([frame(100,.5,own=True)])
        result=world.query_points(point)
        self.assertEqual(result.states,(1,));self.assertEqual(result.knowledge,('remembered',))
        self.assertTrue(result.support_ids)
        self.assertEqual(world.query_points(point,allow_remembered=False).verdict,'insufficient')
        self.assertEqual(len(world.snapshot().surfaces),len(before.surfaces))

    def test_never_seen_and_aged_support_are_distinct(self):
        world=WorldService();world.ingest([frame(0)])
        world.ingest([frame(400,.5,own=True)])
        remembered=world.query_points([[0,0,1.]])
        unseen=world.query_points([[100,100,1.]])
        self.assertEqual(remembered.knowledge,('requires_revalidation',))
        self.assertEqual(unseen.knowledge,('unobserved',))
        self.assertEqual(world.query_points([[0,0,1.]],max_uncertainty=.1).knowledge,('remembered',))

    def test_new_obstacle_overrides_old_free(self):
        world=WorldService();world.ingest([frame(0,2.)]);world.ingest([frame(1,1.)])
        result=world.query_points([[0,0,1.]])
        self.assertEqual(result.verdict,'violated');self.assertEqual(result.knowledge,('observed',))

    def test_removed_surface_is_not_a_ghost_obstacle(self):
        world=WorldService();world.ingest([frame(0,1.)]);world.ingest([frame(1,2.)])
        self.assertEqual(world.query_points([[0,0,1.]]).states,(1,))
        self.assertFalse(any(abs(s.position[2]-1)<.01 for s in world.snapshot().surfaces.values()))
        self.assertTrue(any(c.reason=='surface_removed' for c in world.snapshot().changes))

    def test_current_cross_camera_conflict_never_becomes_free(self):
        world=WorldService();world.ingest([frame(0,1.,'left'),frame(0,2.,'right')])
        result=world.query_points([[0,0,1.]])
        self.assertEqual(result.verdict,'insufficient');self.assertEqual(result.knowledge,('conflicted',))

    def test_external_occlusion_does_not_reuse_free_unconditionally(self):
        world=WorldService();world.ingest([frame(0,2.)]);world.ingest([frame(1,.5)])
        result=world.query_points([[0,0,1.]])
        self.assertEqual(result.verdict,'insufficient')
        self.assertEqual(result.knowledge,('requires_revalidation',))

    def test_snapshot_and_sensor_arrays_are_immutable(self):
        original=np.full((16,16),2.);f=frame(0);world=WorldService();world.ingest([f]);snap=world.snapshot()
        with self.assertRaises(ValueError):f.depth[0,0]=1
        with self.assertRaises(ValueError):f.depth.setflags(write=True)
        with self.assertRaises(TypeError):snap.surfaces[0]=None
        world.ingest([frame(1,1.)])
        self.assertEqual(world.query_points([[0,0,1.]],snap).states,(1,))
        self.assertEqual(world.query_points([[0,0,1.]]).states,(2,))

    def test_failed_ingestion_rolls_back_published_state(self):
        world=WorldService();world.ingest([frame(0)]);before=world.snapshot()
        with patch.object(world,'_cloud',side_effect=RuntimeError('failure')):
            with self.assertRaises(RuntimeError):world.ingest([frame(1,1.)])
        after=world.snapshot()
        self.assertEqual(before.version,after.version);self.assertEqual(before.step,after.step)
        self.assertEqual(tuple(before.surfaces),tuple(after.surfaces))

    def test_bad_order_unknown_detection_and_robot_time_are_rejected(self):
        world=WorldService();world.ingest([frame(1)])
        with self.assertRaises(ValueError):world.ingest([frame(0)])
        with self.assertRaises(ValueError):world.ingest([frame(2)],[Detection('unknown',plane_points())])
        with self.assertRaises(ValueError):world.ingest([frame(2)],robot_state=RobotRecord(0,0.,()))
        self.assertEqual(world.snapshot().step,1)

    def test_identity_survives_fragments_and_keeps_label_when_occluded(self):
        world=WorldService();f=frame(0);points=plane_points()
        world.ingest([f],[Detection(f.observation_id,points,(.1,.2,.3))])
        uid=next(iter(world.snapshot().entities));e=world.snapshot().entities[uid]
        self.assertTrue(world.attach_label(world.writer_token(),0,uid,'panel',world.snapshot().version,np.array(e.position),.05))
        f=frame(1)
        world.ingest([f],[Detection(f.observation_id,points[:15],(.1,.2,.3)),Detection(f.observation_id,points[10:],(.1,.2,.3))])
        self.assertEqual(tuple(world.snapshot().entities),(uid,))
        world.ingest([frame(2,.5,own=True)])
        e=world.snapshot().entities[uid]
        self.assertEqual(e.label,'panel');self.assertEqual(e.status,'remembered')

    def test_multiple_camera_detections_share_one_world_identity(self):
        a,b=frame(0,camera='left'),frame(0,camera='right');world=WorldService()
        world.ingest([a,b],[Detection(a.observation_id,plane_points()),Detection(b.observation_id,plane_points())])
        self.assertEqual(len(world.snapshot().entities),1)

    def test_robot_detection_is_not_an_environment_entity(self):
        f=frame(0,2.,own=True);world=WorldService()
        world.ingest([f],[Detection(f.observation_id,plane_points())])
        self.assertFalse(world.snapshot().entities);self.assertFalse(world.snapshot().surfaces)

    def test_part_is_a_world_reference_and_survives_occlusion(self):
        world=WorldService();world.ingest([frame(0)])
        p=world.create_part([-.04,-.04,2.]);uid=p.part_id;before=p.point.copy()
        world.ingest([frame(1,.5,own=True)])
        self.assertEqual(p.part_id,uid);self.assertTrue(p.update())
        self.assertFalse(p.visible);self.assertTrue(np.allclose(before,p.point))
        world.ingest([frame(2,3.)])
        self.assertFalse(p.update())

    def test_semantic_revision_and_support_are_checked(self):
        f=frame(0);world=WorldService();world.ingest([f],[Detection(f.observation_id,plane_points())])
        uid=next(iter(world.snapshot().entities));e=world.snapshot().entities[uid]
        self.assertFalse(world.attach_label(world.writer_token(),0,uid,'wrong',world.snapshot().version,np.array(e.position),.05,identity_revision=999))
        self.assertFalse(world.attach_label(world.writer_token(),0,uid,'wrong',world.snapshot().version,np.array(e.position),.05,support_ids=['fake']))
        self.assertTrue(world.attach_label(world.writer_token(),0,uid,'panel',world.snapshot().version,np.array(e.position),.05,identity_revision=e.identity_revision))
        self.assertEqual(len(world.snapshot().semantic_assertions),1)

    def test_interaction_receipt_does_not_move_an_entity(self):
        f=frame(0);world=WorldService();world.ingest([f],[Detection(f.observation_id,plane_points())]);before=world.snapshot()
        world.record_interaction('node','move_arm',{'delta':[1,0,0]},'holds','',10)
        after=world.snapshot()
        self.assertEqual(tuple(before.entities.values()),tuple(after.entities.values()))
        self.assertEqual(len(after.interactions),1)

    def test_one_world_supports_region_navigation_and_vlm_reads(self):
        world=WorldService();world.ingest([frame(0)])
        self.assertTrue(world.query_region([-1,-1,1.9],[1,1,2.1])['surfaces'])
        self.assertTrue(world.navigation_view([-1,-1,1.9],[1,1,2.1],height_band=(1.9,2.1))['occupied_cells'])
        context=world.read_context('any task')
        self.assertEqual(context['world_revision'],world.snapshot().version)
        self.assertEqual(world.query_points([[0,0,1.],[0,0,2.]]).states,(1,2))

    def test_checkpoint_roundtrip_keeps_evidence_parts_and_robot(self):
        f=frame(0);world=WorldService()
        world.ingest([f],[Detection(f.observation_id,plane_points())],robot_state=RobotRecord(0,0.,(('joint',(0.,),(1,)),)))
        world.create_part([-.04,-.04,2.]);world.record_interaction('node','read',{},'holds','',0)
        with tempfile.TemporaryDirectory() as folder:
            world.save(folder);loaded=WorldService.load(folder)
            self.assertEqual(loaded.query_points([[0,0,1.],[0,0,2.]]).states,(1,2))
            self.assertEqual(len(loaded.snapshot().parts),1)
            self.assertEqual(loaded.snapshot().robot,world.snapshot().robot)
            self.assertEqual(len(loaded.snapshot().interactions),1)
            self.assertTrue(loaded.snapshot().observations)


if __name__=='__main__':unittest.main()
