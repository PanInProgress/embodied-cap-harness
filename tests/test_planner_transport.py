import os,unittest
from types import SimpleNamespace
from unittest.mock import patch,Mock
import requests,json
from embodied_cap_harness.planning.node_planner import plan_node


class PlannerTransport(unittest.TestCase):
    def test_same_node_mode_rejects_silent_graph_edit(self):
        graph=SimpleNamespace(nodes={'find':{'goal':'original'}},validate=lambda *a:({'find':{'goal':'changed'}},{}));records=[]
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'unit-test'}),patch(
            'embodied_cap_harness.planning.planner_prompts.build',return_value=('node_policy','prompt')),patch(
            'embodied_cap_harness.planning.node_planner.requests.post',return_value=self.reply()):
            with self.assertRaises(RuntimeError):plan_node('task','world','',graph,[],set(),set(),records.append)
        self.assertTrue(all('preserve ALL task nodes' in r['error'] for r in records))

    def test_each_image_has_adjacent_evidence_label(self):
        graph=SimpleNamespace(validate=lambda *a:({},{}));records=[]
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'unit-test'}),patch(
            'embodied_cap_harness.planning.planner_prompts.build',return_value=('node_policy','prompt')),patch(
            'embodied_cap_harness.planning.node_planner.requests.post',return_value=self.reply()) as post:
            plan_node('task','world','',graph,[b'jpeg1',b'jpeg2'],set(),set(),records.append,
                image_labels=[dict(kind='CURRENT',observation_id='now'),dict(kind='HISTORICAL_SEARCH',observation_id='old',heading_rad=1.)])
        parts=post.call_args.kwargs['json']['messages'][0]['content']
        image_indices=[i for i,p in enumerate(parts) if p['type']=='image_url']
        self.assertIn('now',parts[image_indices[0]-1]['text'])
        self.assertIn('HISTORICAL_SEARCH',parts[image_indices[1]-1]['text'])
        self.assertIn('old',parts[image_indices[1]-1]['text'])

    def reply(self):
        body=dict(policy_python='def run(api):\n    return {"status":"blocked","reason":"test"}',
            decision_summary='test',revision_summary='test')
        return Mock(status_code=200,json=lambda:dict(choices=[dict(message=dict(content=json.dumps(body)))]))
    def test_dns_retry_does_not_become_schema_repair(self):
        graph=SimpleNamespace(validate=lambda *a:({},{}));records=[]
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'unit-test'}),patch(
                'embodied_cap_harness.planning.planner_prompts.build',return_value=('node_policy','original prompt')),patch(
                'embodied_cap_harness.planning.node_planner.requests.post',side_effect=[requests.ConnectionError('DNS'),self.reply()]) as post:
            plan_node('task','world','',graph,[],set(),set(),records.append)
        first=post.call_args_list[0].kwargs['json']['messages']
        second=post.call_args_list[1].kwargs['json']['messages']
        self.assertEqual(first,second)
        self.assertEqual(records[0]['failure_category'],'transport');self.assertTrue(records[-1]['accepted'])
    def test_dns_does_not_overwrite_existing_schema_feedback(self):
        graph=SimpleNamespace(validate=lambda *a:({},{}));records=[]
        invalid=self.reply();body=dict(policy_python='def run(api):\n    return {"status":"needs_recovery"}',
            decision_summary='test',revision_summary='test')
        invalid.json=lambda:dict(choices=[dict(message=dict(content=json.dumps(body)))])
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'unit-test'}),patch(
                'embodied_cap_harness.planning.planner_prompts.build',return_value=('node_policy','original prompt')),patch(
                'embodied_cap_harness.planning.node_planner.requests.post',side_effect=[invalid,requests.ConnectionError('DNS'),self.reply()]) as post:
            plan_node('task','world','',graph,[],set(),set(),records.append)
        second=post.call_args_list[1].kwargs['json']['messages']
        third=post.call_args_list[2].kwargs['json']['messages']
        self.assertEqual(second,third)
        self.assertIn('MISSING',second[-1]['content'][-1]['text'])
    def test_invalid_python_is_repaired_before_any_execution(self):
        graph=SimpleNamespace(validate=lambda *a:({},{}));records=[]
        invalid=self.reply();body=dict(policy_python='def run(api):\n    return {',
            decision_summary='test',revision_summary='test')
        invalid.json=lambda:dict(choices=[dict(message=dict(content=json.dumps(body)))])
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'unit-test'}),patch(
                'embodied_cap_harness.planning.planner_prompts.build',return_value=('node_policy','original prompt')),patch(
                'embodied_cap_harness.planning.node_planner.requests.post',side_effect=[invalid,self.reply()]) as post:
            plan_node('task','world','',graph,[],set(),set(),records.append)
        self.assertEqual(records[0]['failure_category'],'schema')
        self.assertIn('never closed',records[0]['error'])
        self.assertTrue(records[1]['accepted'])

    def test_identical_failed_search_policy_is_rejected_before_execution(self):
        same='def run(api):\n    return {"status":"blocked","reason":"test"}'
        graph=SimpleNamespace(validate=lambda *a:({},{}),previous_policy=same,
            recent={'reason_code':'local_search_incomplete'});records=[]
        changed=self.reply();body=dict(policy_python='def run(api):\n    api.observe()\n    return {"status":"blocked","reason":"test"}',
            decision_summary='test',revision_summary='test')
        changed.json=lambda:dict(choices=[dict(message=dict(content=json.dumps(body)))])
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'unit-test'}),patch(
                'embodied_cap_harness.planning.planner_prompts.build',return_value=('node_policy','original prompt')),patch(
                'embodied_cap_harness.planning.node_planner.requests.post',side_effect=[self.reply(),changed]):
            plan_node('task','world','',graph,[],set(),set(),records.append)
        self.assertIn('SAME failed policy',records[0]['error'])
        self.assertTrue(records[1]['accepted'])


if __name__=='__main__':unittest.main()
