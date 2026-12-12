"""Offline-only CAD reference inspection; no VLM, no goal-directed interaction."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='outputs/evaluator_calibration')
    args=parser.parse_args()
    from embodied_cap_harness.runtime.harness import Harness,CAMERAS
    from embodied_cap_harness.world.world_input import current_robot_frames
    from offline_acceptance import Recorder
    for task in ('CloseDrawer','OpenMicrowave','TurnOnSinkFaucet'):
        h=Harness(task,'offline evaluator calibration',seed=3,max_rounds=1,
            out_root=args.output,localization_only=True,semantic_labeler=None,max_slots_semantic=0)
        try:
            obs=h.env.reset()
            for _ in range(9):obs,_,_,_=h.env.step(np.zeros(h.env.action_dim))
            h.env.sim.forward();obs=h.env._get_observations(force_update=True)
            frames=current_robot_frames(h.env,obs,9,CAMERAS,h._camera_image)
            h.world.ingest(frames,update_entities=False)
            recorder=Recorder(h);recorder.capture();regions={}
            for frame in frames:
                region='calibration_'+frame.camera_id;regions[region]=(frame,np.ones(frame.depth.shape,bool))
                h.world.episode_records.append('Measurement',dict(method='sam3_box',region_id=region,candidate_index=0),[frame.observation_id])
            path=Path(args.output)/task;path.mkdir(parents=True,exist_ok=True)
            recorder.finish(SimpleNamespace(world=h.world,regions=regions),path,agent_closed=True)
            print(task,'reference maps exported',flush=True)
        finally:h.env.close();h.world.close()


if __name__=='__main__':main()
