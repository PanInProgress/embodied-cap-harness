import ast
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

from embodied_cap_harness.runtime.code_protocol import parse_reply,render_reply,prompt_protocol,JSON_INSTRUCTION
from embodied_cap_harness.runtime.coding_session import CodingSession
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation


class R9Diagnostics(unittest.TestCase):
    def setup(self,root):
        f=Observation('now','head',0,0.,np.full((8,8),np.nan),np.eye(4),
            np.zeros((8,8),bool),np.zeros((8,8),bool),np.full((8,8,3),80,np.uint8))
        w=WorldService();w.ingest([f]);return f,w,Workbench(SimpleNamespace(world=w),root)

    def test_bounds_diagnostic_survives_http_without_clamping(self):
        with tempfile.TemporaryDirectory() as root:
            f,w,b=self.setup(root);session=CodingSession(b.handle)
            try:
                result=session.execute("perception.crop(observation_id='now',box=[1,1,7,640])")
                d=result['diagnostic'];self.assertEqual(d['failure_code'],'box_out_of_bounds')
                self.assertEqual(d['image_size'],[8,8]);self.assertEqual(d['source_box'],[1,1,7,640])
                self.assertEqual(d['offending_fields'],['y2']);self.assertEqual(d['maximum_edges'],[8]*4)
                self.assertFalse(w.episode_records.rows)
                recovered=session.execute("o=world.observation(observation_id='now'); display(o); print('unresolved target extent; source size',o['width'],o['height'])")
                self.assertTrue(recovered['ok']);self.assertIn("'width': 8",str(recovered['displays']))
            finally:session.close()

    def test_coordinate_view_and_crop_affine_retain_source_and_clean_rgb(self):
        with tempfile.TemporaryDirectory() as root:
            f,w,b=self.setup(root);original=f.rgb.copy()
            grid=b.call('perception','coordinate_view',observation_id='now')
            self.assertEqual(grid['pixel_to_original'],[[1,0,0],[0,1,0]])
            self.assertEqual(grid['original_size'],[8,8]);self.assertEqual(grid['observation_id'],'now')
            np.testing.assert_array_equal(f.rgb,original)
            crop=b.call('perception','crop',observation_id='now',box=[2,1,6,5],scale=2)
            q=np.asarray(crop['pixel_to_original'])@np.array([.5,.5,1])
            np.testing.assert_allclose(q,[2,1]);self.assertEqual(crop['image_size'],[8,8])

    def test_envelopes_preserve_code_and_do_not_repair_syntax(self):
        code="label='handle'; print(f\"label={label!r}\")"
        for protocol in ('json','python_fence'):
            value=dict(code=code,summary='read only',stop_reason='evidence unknown')
            parsed=parse_reply(render_reply(value,protocol),protocol)
            self.assertEqual(parsed,value);compile(parsed['code'],'<test>','exec')
            broken='print('
            parsed=parse_reply(render_reply(dict(code=broken),protocol),protocol)
            self.assertEqual(parsed['code'],broken)
            with self.assertRaises(SyntaxError):ast.parse(parsed['code'])
        with self.assertRaises(ValueError):parse_reply('```python\nprint(1)\n```\n```python\nprint(2)\n```','python_fence')
        with self.assertRaises(ValueError):parse_reply('```python\nprint(1)\n```\n```json\n{"code":"bad"}\n```','python_fence')
        with self.assertRaises(ValueError):prompt_protocol('missing template','python_fence')
        self.assertNotIn(JSON_INSTRUCTION,prompt_protocol(JSON_INSTRUCTION,'python_fence'))

    def test_fixture_uses_actual_task_and_excludes_unrelated_world_fields(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from fixed_evidence_diagnostics import fixture,visual_content,source_frame_for_code
        with tempfile.TemporaryDirectory() as root:
            path=Path(root);f,w,b=self.setup(path/'workbench');w.save(path/'world')
            world=json.loads((path/'world/world.json').read_text());world['untrusted_oracle']='MUST_NOT_ENTER_INPUT'
            (path/'world/world.json').write_text(json.dumps(world))
            (path/'conversation.json').write_text(json.dumps([{'role':'system','content':'s'},{'role':'user','content':json.dumps({'task':'actual episode task'})}]))
            d=fixture(path);self.assertEqual(d['task'],'actual episode task')
            self.assertNotIn('MUST_NOT_ENTER_INPUT',json.dumps(visual_content(d)))
            other=Observation('other','hand',0,0.,f.depth,f.world_to_pixel,f.self_mask,f.uncertain_mask,f.rgb)
            chosen=source_frame_for_code("# head is in this comment\nuid='other'\nx=world.observation(observation_id=uid)",[f,other])
            self.assertEqual(chosen.observation_id,'other')

    def test_readonly_recovery_denies_motion_and_file_access(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from fixed_evidence_diagnostics import readonly_execution
        with tempfile.TemporaryDirectory() as root:
            path=Path(root);f,w,b=self.setup(path/'bench');data={'frames':[f]}
            good=readonly_execution("o=world.observation(observation_id='now'); print(o['width'])",data,path/'good')
            self.assertTrue(good['ok']);self.assertTrue(good['progress'])
            bad=readonly_execution("api.move_arm(delta=[0,0,.01])",data,path/'bad')
            self.assertFalse(bad['ok']);self.assertTrue(bad['calls'][0]['denied'])
            with self.assertRaises(ValueError):readonly_execution("open('/root/secret')",data,path/'file')

