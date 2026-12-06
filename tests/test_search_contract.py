import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch,Mock
import numpy as np
import requests
from embodied_cap_harness.perception.visual_fallback import propose_box
from embodied_cap_harness.runtime.python_policy import validate

class SearchContract(unittest.TestCase):
    def test_search_api_is_allowed(self):
        validate('def run(api):\n    r = api.find_target(query="drawer handle")\n    return {"status":"replan", "reason":r.reason}\n')
    def test_backend_failures_are_not_visual_absence(self):
        frame=SimpleNamespace(rgb=np.zeros((8,8,3),np.uint8),observation_id='ob-test')
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'test-only'}):
            with patch('embodied_cap_harness.perception.visual_fallback.requests.post',side_effect=requests.Timeout()):
                self.assertEqual(propose_box(frame,'handle'),(None,'vlm_timeout'))
            response=Mock();response.status_code=401
            response.raise_for_status.side_effect=requests.HTTPError(response=response)
            with patch('embodied_cap_harness.perception.visual_fallback.requests.post',return_value=response):
                self.assertEqual(propose_box(frame,'handle'),(None,'vlm_http_401'))
            response=Mock();response.json.return_value={'choices':[{'message':{'content':'{"box":null}'}}]}
            with patch('embodied_cap_harness.perception.visual_fallback.requests.post',return_value=response):
                self.assertEqual(propose_box(frame,'handle'),(None,'no_visual_match'))
            response.json.return_value={'choices':[{'message':{'content':'[{"bbox_2d":[100,200,300,400]}]'}}]}
            with patch('embodied_cap_harness.perception.visual_fallback.requests.post',return_value=response),patch('embodied_cap_harness.perception.visual_fallback.MODEL','qwen3.8-flash'):
                self.assertEqual(propose_box(frame,'handle'),([.1,.2,.3,.4],'proposed'))

if __name__=='__main__':unittest.main()
