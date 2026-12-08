"""Grounding is geometry/candidate generation, never semantic self-approval."""
from copy import deepcopy
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tests.test_typed_harness import frame
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.perception.task_grounding import ground_task_target,feedback_images
from embodied_cap_harness.perception.target_measurements import resolve_measurement,promote_measurement


def scene():
    world=WorldService()
    f=replace(frame(),rgb=np.zeros((24,24,3),np.uint8))
    g=replace(f,camera_id='right',observation_id='right-0')
    world.ingest([f,g],update_entities=False)
    mask=np.zeros((24,24),bool);mask[7:15,7:15]=True
    return world,(f,g),mask


def decision(frames,situation='visible'):
    ids=[f.observation_id for f in frames]
    d=dict(current_goal=dict(id='drawer-goal',revision=1,object='left open drawer',part='exterior front panel',
             purpose='locate push surface',object_category='drawer',part_category='front_panel'),
           situation=situation,reason='Current images and task context evaluated.',evaluated_observation_ids=ids,
           evidence_ids=[ids[0]],groundings=[],direction_hypothesis=None,observation_need=None)
    if situation=='visible':
        d['groundings']=[dict(observation_id=uid,object_box=[100,100,900,900],part_box=[250,250,700,700],
                              evidence='Exterior panel belongs to open drawer structure.') for uid in ids]
    else:
        d['observation_need']=dict(expected_evidence='Expose drawer exterior',rationale='Unobserved area remains',
                                  action=dict(operation='move_base',arguments={'target_pose':[0,0,.1]}))
        if situation=='inferred_direction':
            d['direction_hypothesis']=dict(direction='below current image',basis='Visible open drawer edge',evidence_ids=[ids[0]])
    return d


class TaskGroundingTests(unittest.TestCase):
    def test_sam_only_produces_candidates_in_every_supported_view(self):
        world,frames,mask=scene();self.addCleanup(world.close)
        with tempfile.TemporaryDirectory() as folder,patch(
            'embodied_cap_harness.perception.task_grounding._segment',return_value=([mask],[mask])) as sam:
            result=ground_task_target(world,decision=decision(frames),frames=frames,artifact_dir=folder)
            self.assertEqual(sam.call_count,2)
            self.assertEqual(result['status'],'candidate')
            self.assertFalse(result['interaction_ready']);self.assertNotIn('target_ref',result)
            feedback=feedback_images(result)
            self.assertEqual(len(feedback),6)
            self.assertEqual([label['mask_index'] for _,label in feedback if label.get('image_kind')=='individual_mask_crop'],[0,0])
            for view in result['views']:
                ref=view['measurements'][0]['candidate_ref']
                self.assertFalse(resolve_measurement(world,ref)['interaction_ready'])
                self.assertEqual(promote_measurement(world,ref)['status'],'ambiguous')
                self.assertTrue((Path(view['artifact_dir'])/'sam_overlay.png').exists())

    def test_both_invisible_states_do_not_run_sam_or_create_measurements(self):
        world,frames,_=scene();self.addCleanup(world.close)
        for situation in ('inferred_direction','unknown'):
            with patch('embodied_cap_harness.perception.task_grounding._segment') as sam:
                result=ground_task_target(world,decision=decision(frames,situation),frames=frames)
            sam.assert_not_called();self.assertFalse(result['interaction_ready'])
        self.assertEqual(world.target_measurements,{})

    def test_no_old_query_driven_vlm_fallback(self):
        world,frames,_=scene();self.addCleanup(world.close)
        result=ground_task_target(world,frames[0],'drawer front')
        self.assertEqual(result['reason'],'contextual_search_decision_required')

    def test_sam_failure_is_not_object_absence(self):
        world,frames,_=scene();self.addCleanup(world.close)
        with tempfile.TemporaryDirectory() as folder,patch(
            'embodied_cap_harness.perception.task_grounding._segment',side_effect=RuntimeError('GPU unavailable')):
            result=ground_task_target(world,decision=decision(frames),frames=frames,artifact_dir=folder)
        self.assertEqual(result['status'],'backend_error');self.assertFalse(result['interaction_ready'])

    def test_missing_part_does_not_get_a_center_mask(self):
        world,frames,_=scene();self.addCleanup(world.close)
        d=decision(frames);d['groundings'][0]['part_box']=None
        with patch('embodied_cap_harness.perception.task_grounding._segment') as sam:
            with self.assertRaises(ValueError):ground_task_target(world,decision=d,frames=frames)
        sam.assert_not_called()
