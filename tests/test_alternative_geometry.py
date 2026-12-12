import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation
from embodied_cap_harness.runtime.workbench import Workbench


class AlternativeGeometryTests(unittest.TestCase):
    def scene(self,depth_other=np.nan):
        world=WorldService();p=np.eye(4);p[0,0]=p[1,1]=500.;p[0,2]=p[1,2]=256.
        q=p.copy();q[0,3]=-150.
        def frame(uid,matrix,depth):return Observation(uid,uid,0,0.,np.full((512,512),depth),matrix,
            np.zeros((512,512),bool),np.zeros((512,512),bool),np.zeros((512,512,3),np.uint8))
        a=frame('a',p,np.nan);b=frame('b',q,depth_other);world.ingest([a,b])
        return world,a,b

    def candidate(self,bench,frame):
        mask=np.zeros((512,512),bool);mask[250:263,250:263]=True
        bench.regions['target']=(frame,mask);bench.presented_regions.add('target')
        row=bench.world.episode_records.append('Measurement',{'method':'sam3_box','region_id':'target'},['a'])
        h=bench.world.episode_records.append('ObjectHypothesis',{'name':'target part'},['a'])
        return h['id']

    def review(self):return dict(verdict='accepted',evidence='source part and correspondences inspected',
        object_matches_task=True,part_belongs_to_object=True,mask_matches_part=True)

    def test_triangulated_target_can_bind_without_source_depth_and_source_rejection_revokes(self):
        world,a,b=self.scene()
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root);hid=self.candidate(bench,a)
            geometry=bench.call('perception','triangulate',observation_ids=['a','b'],pixels=[[256,256],[106,256]])
            self.assertLess(geometry['quality']['uncertainty_m'],.02)
            bound=bench.call('perception','bind_target',region_id='target',hypothesis_id=hid,
                geometry_record_id=geometry['record_id'],review=self.review())
            self.assertEqual(bound['status'],'localized')
            self.assertEqual(bound['geometry_method'],'triangulation')
            np.testing.assert_allclose(bound['position'],[0,0,1],atol=1e-8)
            self.assertFalse(bound['contact_geometry_supported'])
            assessment=bench.call('perception','assess_geometry',target_ref=bound['target_ref'],interaction_axis=[0,0,1])
            self.assertEqual(assessment['status'],'unknown')
            self.assertFalse(assessment['geometry_supported'])
            self.assertEqual(bench.call('world','target_status',target_ref=bound['target_ref'])['verdict'],'true')
            bench.call('world','reject',record_id=geometry['record_id'],reason='second pixel correspondence contradicted')
            self.assertEqual(bench.call('world','target_status',target_ref=bound['target_ref'])['verdict'],'unknown')

    def test_ray_plane_requires_measured_plane_and_independent_surface(self):
        world,a,b=self.scene(depth_other=1.)
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root);hid=self.candidate(bench,a)
            unsupported=bench.call('perception','intersect_plane',observation_id='a',pixel=[256,256],normal=[0,0,1],offset=-1)
            with self.assertRaisesRegex(ValueError,'measured plane source'):
                bench.call('perception','bind_target',region_id='target',hypothesis_id=hid,
                    geometry_record_id=unsupported['record_id'],review=self.review())
            mask=np.zeros((512,512),bool);mask[250:263,100:113]=True
            bench.regions['plane']=(b,mask)
            world.episode_records.append('Measurement',{'method':'sam3_box','region_id':'plane'},['b'])
            plane=bench.call('perception','measure',region_id='plane')
            geometry=bench.call('perception','intersect_plane',observation_id='a',pixel=[256,256],normal=[0,0,1],offset=-1,
                plane_record_id=plane['record_id'])
            bound=bench.call('perception','bind_target',region_id='target',hypothesis_id=hid,
                geometry_record_id=geometry['record_id'],review=self.review())
            self.assertEqual(bound['status'],'localized')
            self.assertEqual(bound['geometry_method'],'ray_plane')
            with self.assertRaisesRegex(ValueError,'disagree with measured surface'):
                bench.call('perception','intersect_plane',observation_id='a',pixel=[256,256],normal=[1,0,1],offset=-1,
                    plane_record_id=plane['record_id'])
            bench.call('world','reject',record_id=plane['record_id'],reason='plane surface was displaced')
            self.assertEqual(bench.call('world','target_status',target_ref=bound['target_ref'])['verdict'],'unknown')
