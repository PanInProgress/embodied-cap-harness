"""Real RoboCasa sensor/transport smoke, explicitly not VLM localization acceptance."""
import json
import os
from pathlib import Path
from embodied_cap_harness.runtime.harness import Harness


def main():
    reports = []
    for task in ['CloseDrawer', 'OpenMicrowave', 'TurnOnSinkFaucet']:
        count = [0]
        def model(messages):
            count[0] += 1
            if count[0] == 1:
                return dict(summary='inspect all measured camera views', code='''
views=world.latest_observations()
assert len(views)==3
selected=views[0].observation_id
display(perception.crop(observation_id=selected,box=[0,0,64,64]))
world.append(kind='SearchRecord',payload={'purpose':'transport smoke only','covered':[v.camera_id for v in views]},observation_ids=[v.observation_id for v in views])
''')
            assert any(isinstance(m.get('content'),list) and any(p.get('type')=='image_url' for p in m['content']) for m in messages)
            return dict(summary='verify persistent session and refresh measured state', code='''
assert len(views)==3
state=api.observe()
display(state)
world.append(kind='PlanRecord',payload={'status':'sensor_smoke_completed','localization_verified':False},observation_ids=[selected])
''')
        h = Harness(task,'Inspect current sensors; no manipulation.',seed=3,max_rounds=2,
            img=256,out_root='outputs/coding_loop_smoke',localization_only=True,max_slots_semantic=0,
            inject_synthetic_depth_noise=False)
        h.coding_model_client = model
        result = h.run()
        reports.append(dict(task=task, run_dir=h.run_dir,
            code_passed=all(r['code_ok'] for r in result['rounds']),
            localization_verified=False, task_success=False))
    Path('outputs/coding_loop_smoke/report.json').write_text(json.dumps(reports,indent=2))
    print(json.dumps(reports),flush=True)


if __name__ == '__main__':
    main()
