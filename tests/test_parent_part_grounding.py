import unittest,threading
import numpy as np
import json
from types import SimpleNamespace
from unittest.mock import patch
from embodied_cap_harness.perception.visual_fallback import parse_parent_box,ProposalFormatError
from embodied_cap_harness.perception.grounding_association import filter_parent_parts,ground_part


class ParentPartGrounding(unittest.TestCase):
    def test_found_part_requires_explicit_parent(self):
        with self.assertRaisesRegex(ProposalFormatError,'requires_parent_box'):
            parse_parent_box('{"status":"found","box":[0.1,0.2,0.3,0.4]}')
    def test_parent_uses_same_declared_scale(self):
        raw='{"status":"found","box":[10,20,30,40],"parent_box":[0,10,50,60],"coordinate_scale":"pixels"}'
        self.assertEqual(parse_parent_box(raw,100,100),[0.,.1,.5,.6])
    def test_neighbour_knob_not_on_open_front_is_rejected(self):
        parent=np.zeros((480,640),bool);parent[425:,0:320]=True
        wrong=np.zeros_like(parent);wrong[390:408,315:324]=True
        self.assertEqual(filter_parent_parts([wrong],parent),[])
    def test_knob_inside_correct_front_remains_eligible(self):
        parent=np.zeros((480,640),bool);parent[425:,0:320]=True
        knob=np.zeros_like(parent);knob[440:448,150:158]=True
        self.assertEqual(len(filter_parent_parts([knob],parent)),1)
    def test_automatic_grounding_rejects_neighbour_before_3d_binding(self):
        parent=np.zeros((40,40),bool);parent[24:,0:20]=True
        knob=np.zeros_like(parent);knob[12:18,16:20]=True
        frame=SimpleNamespace(rgb=np.zeros((40,40,3),np.uint8),depth=np.ones((40,40)),
            self_mask=np.zeros_like(parent),uncertain_mask=np.zeros_like(parent),observation_id='ob')
        box=[.4,.3,.5,.45];parent_box=[0,.6,.5,1.]
        def proposal(view,query,audit=None,**kwargs):
            audit(dict(raw_response=json.dumps(dict(status='found',box=box,parent_box=parent_box))))
            return box,'proposed'
        def sam(backend,payload,**kwargs):
            np.savez_compressed(kwargs['output'],masks=np.stack([knob,parent]),scores=[.9,.9],detection_indices=[0,1])
        with patch('embodied_cap_harness.perception.visual_fallback.propose_box',side_effect=proposal),patch('embodied_cap_harness.runtime.gpu_client.call',side_effect=sam),patch('embodied_cap_harness.perception.target_identity.review_identity',return_value={'status':'verified','reason':'test'}):
            result=ground_part(None,frame,'drawer knob')
        self.assertEqual(result['reason'],'part_not_on_target_front')
    def test_explicit_box_does_not_bypass_parent_evidence(self):
        frame=SimpleNamespace(rgb=np.zeros((40,40,3),np.uint8),observation_id='ob')
        result=ground_part(None,frame,'drawer handle',proposed_box=[.1,.2,.3,.4])
        self.assertEqual(result['reason'],'parent_front_evidence_required')

    def test_visual_identity_does_not_claim_geometric_cluster_as_semantic_parent(self):
        mask=np.zeros((40,40),bool);mask[20:30,10:30]=True
        frame=SimpleNamespace(rgb=np.zeros((40,40,3),np.uint8),depth=np.ones((40,40)),
            self_mask=np.zeros_like(mask),uncertain_mask=np.zeros_like(mask),observation_id='ob')
        world=SimpleNamespace(_lock=threading.RLock(),target_measurements={'target-1':{}},
            read_part=lambda uid:SimpleNamespace(parent_id=6),snapshot=lambda:SimpleNamespace(version=1))
        def proposal(view,query,audit=None,**kw):
            audit(dict(raw_response=json.dumps(dict(box=[.2,.4,.8,.9],parent_box=[0,0,1,1]))))
            return [.2,.4,.8,.9],'proposed'
        def sam(backend,payload,**kw):
            np.savez_compressed(kw['output'],masks=np.stack([mask,np.ones_like(mask)]),scores=[.9,.9],detection_indices=[0,1])
        with patch('embodied_cap_harness.perception.visual_fallback.propose_box',side_effect=proposal),patch('embodied_cap_harness.runtime.gpu_client.call',side_effect=sam),patch(
            'embodied_cap_harness.perception.target_identity.review_identity',return_value={'status':'verified','reason':'own open drawer'}),patch(
            'embodied_cap_harness.perception.target_measurements.measure_mask',return_value=dict(target_ref='target-1',measurement_id='target-1',position=[0,0,1],uncertainty_m=.004)),patch(
            'embodied_cap_harness.perception.grounding_association.bind_part',return_value=dict(status='bound',part_id=3)) as bind:
            result=ground_part(world,frame,'open drawer front panel')
        self.assertEqual(result['status'],'localized')
        self.assertEqual(result['association']['status'],'unassociated')
        self.assertIsNone(result['association']['entity_id'])
        self.assertFalse(bind.call_args.kwargs['register'])


if __name__=='__main__':unittest.main()
