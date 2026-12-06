import os,unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
import requests
from embodied_cap_harness.perception.visual_fallback import propose_box,parse_proposal,ProposalFormatError

class ProposalContractTests(unittest.TestCase):
    def test_multiple_items_are_format_error_not_identity_ambiguity(self):
        with self.assertRaises(ProposalFormatError):parse_proposal('[{"box":[0,0,1,1]},{"box":[0,0,1,1]}]',640,480)
        self.assertEqual(parse_proposal('{"status":"ambiguous","box":null,"reason":"two identical drawer knobs"}',640,480),(None,'vlm_identity_ambiguous'))
    def test_one_format_repair_and_original_audit(self):
        frame=SimpleNamespace(rgb=np.zeros((8,8,3),np.uint8),observation_id='test')
        def response(content):
            r=Mock();r.status_code=200;r.json.return_value={'choices':[{'message':{'content':content}}]};return r
        audit=[]
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'}),patch('embodied_cap_harness.perception.visual_fallback.requests.post',side_effect=[
            response('[{},{}]'),response('{"status":"found","box":[0.1,0.2,0.3,0.4],"coordinate_scale":"normalized_0_1","reason":"one knob"}')]) as post:
            self.assertEqual(propose_box(frame,'handle',audit.append),([.1,.2,.3,.4],'proposed'))
            self.assertEqual(post.call_count,2);self.assertEqual(audit[0]['raw_response'],'[{},{}]')
            self.assertTrue(audit[1]['repair'])
    def test_invalid_scale_does_not_get_guessed(self):
        with self.assertRaises(ProposalFormatError):parse_proposal('{"box":[100,200,300,400]}',640,480)
        self.assertEqual(parse_proposal('{"status":"found","box":[64,96,192,192],"coordinate_scale":"pixels"}',640,480),([.1,.2,.3,.4],'proposed'))
    def test_connection_retry_preserves_same_image_and_is_not_format_repair(self):
        frame=SimpleNamespace(rgb=np.zeros((8,8,3),np.uint8),observation_id='test')
        response=Mock(status_code=200);response.json.return_value={'choices':[{'message':{'content':'{"status":"not_found","box":null,"reason":"not visible"}'}}]}
        audit=[]
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'}),patch('embodied_cap_harness.perception.visual_fallback.requests.post',side_effect=[requests.ConnectionError('DNS'),response]) as post:
            box,reason=propose_box(frame,'handle',audit.append)
        self.assertEqual(reason,'no_visual_match');self.assertIsNone(box)
        self.assertEqual(post.call_args_list[0].kwargs['json'],post.call_args_list[1].kwargs['json'])
        self.assertFalse(audit[1]['repair']);self.assertTrue(audit[1]['transport_retry'])
    def test_repeated_connection_failure_remains_backend_error(self):
        frame=SimpleNamespace(rgb=np.zeros((8,8,3),np.uint8),observation_id='test')
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'}),patch('embodied_cap_harness.perception.visual_fallback.requests.post',side_effect=requests.ConnectionError('DNS')) as post:
            self.assertEqual(propose_box(frame,'handle'),(None,'vlm_connection_error'))
        self.assertEqual(post.call_count,2)

if __name__=='__main__':unittest.main()
