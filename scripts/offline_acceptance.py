"""Host-only, post-Agent evaluation. No oracle records enter the workbench or model."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image


def assess(mask,truth,parent,surface,projection,position,config,robot=None):
    area=int(mask.sum())
    if not area or not truth.any():return dict(verdict='unknown',reason='no visible reference part or empty candidate')
    purity=float((mask&truth).sum()/area);parent_purity=float((mask&parent).sum()/area)
    contamination=float((mask&robot).sum()/area) if robot is not None else None
    distance=None;inside=None
    if position is not None:
        point=np.asarray(position,float);q=projection@np.r_[point,1.]
        if q[2]>0:
            u,v=np.rint(q[:2]/q[2]).astype(int);h,w=truth.shape
            inside=bool(0<=u<w and 0<=v<h and truth[v,u])
        else:inside=False
        if len(surface):distance=float(np.linalg.norm(surface-point,axis=1).min())
    object_pass=parent_purity>=config['mask_purity_min']
    part_pass=purity>=config['mask_purity_min']
    geometry_pass=position is None or bool(inside and distance is not None and distance<=config['surface_distance_max_m'])
    mask_pass=part_pass and contamination is not None and contamination<=config['robot_contamination_max']
    return dict(verdict='pass' if object_pass and part_pass and geometry_pass and mask_pass else 'fail',
        object_review='pass' if object_pass else 'fail',part_review='pass' if part_pass else 'fail',
        mask_review='pass' if mask_pass else 'fail',geometry_review='not_bound' if position is None else 'pass' if geometry_pass else 'fail',
        visible_reference_coverage=float((mask&truth).sum()/max(1,truth.sum())),candidate_area_pixels=area,reference_area_pixels=int(truth.sum()),correct_part_fraction=purity,parent_fraction=parent_purity,robot_fraction=contamination,
        point_inside_reference=inside,point_to_visible_surface_m=distance,
        scope='visible CAD-annotated part surface; not contact or task effect')


class Recorder:
    def __init__(self,harness):
        self.h=harness;self.states={}
        self.config=json.loads(Path(__file__).with_name('evaluation_targets.json').read_text())

    def capture(self):
        env=self.h.env;world=self.h.world
        for f in world.latest_observations():
            if f.observation_id not in self.states and abs(float(env.sim.data.time)-f.timestamp)<1e-6:
                self.states[f.observation_id]=env.sim.get_state().flatten().copy()

    def finish(self,bench,path,*,agent_closed):
        if not agent_closed:raise RuntimeError('oracle output forbidden before Agent session closes')
        env=self.h.env;sim=env.sim;m=sim.model;config=self.config
        target=config['targets'][self.h.task]
        ref=getattr(env,target['fixture_attribute']) if 'fixture_attribute' in target else env.fixture_refs[target['fixture_ref']]
        fixture=ref[0] if isinstance(ref,tuple) else ref
        prefix=fixture.name
        parent_ids=[i for i in range(m.ngeom) if (m.geom_id2name(i) or '').startswith(prefix+'_')]
        if 'part_body_suffix' in target:
            part_ids=[i for i in parent_ids if (m.body_id2name(int(m.geom_bodyid[i])) or '')==prefix+target['part_body_suffix']]
            cad=[]
        else:
            part_ids=[];cad=[m.geom_name2id(prefix+s) for s in target['cad_geom_suffixes']]
        out=Path(path)/'independent_truth';out.mkdir(exist_ok=True)
        records=bench.world.episode_records.query();bindings=[r for r in records if r['payload'].get('method')=='reviewed_target_binding']
        regions=[r for r in records if r['payload'].get('method') in {'sam3_box','derived_region'}]
        by_source={};reviews=[];events=[];saved=sim.get_state().flatten().copy()
        try:
            for row in regions:
                uid=row['observation_ids'][0];region=row['payload']['region_id']
                if region not in bench.regions:continue
                f,mask=bench.regions[region]
                if uid not in self.states:
                    reviews.append(dict(record_id=row['id'],region_id=region,verdict='unknown',reason='source simulator state not captured'));continue
                if uid not in by_source:
                    sim.set_state_from_flattened(self.states[uid]);sim.forward()
                    h,w=f.depth.shape
                    rgb,z=sim.render(width=w,height=h,camera_name=f.camera_id,depth=True)
                    labels=sim.render(width=w,height=h,camera_name=f.camera_id,segmentation=True)
                    if np.array_equal(rgb[::-1],f.rgb):rgb=rgb[::-1];z=z[::-1];labels=labels[::-1]
                    elif not np.array_equal(rgb,f.rgb):
                        by_source[uid]=None
                        reviews.append(dict(record_id=row['id'],region_id=region,verdict='unknown',reason='restored render does not match source RGB'));continue
                    from robosuite.utils.camera_utils import get_real_depth_map
                    depth=get_real_depth_map(sim,z)
                    import mujoco
                    geom=labels[:,:,0]==int(mujoco.mjtObj.mjOBJ_GEOM)
                    parent=geom&np.isin(labels[:,:,1],parent_ids)
                    y,x=np.where(parent&np.isfinite(depth)&(depth>.05))
                    d=depth[y,x]
                    points=(np.c_[x*d,y*d,d,np.ones(len(d))]@np.linalg.inv(f.world_to_pixel).T)[:,:3]
                    if cad:
                        selected=np.zeros(len(points),bool)
                        for gid in cad:
                            local=(points-sim.data.geom_xpos[gid])@sim.data.geom_xmat[gid].reshape(3,3)
                            selected|=(np.abs(local)<=np.asarray(m.geom_size[gid])+config['cad_margin_m']).all(axis=1)
                        truth=np.zeros((h,w),bool);truth[y[selected],x[selected]]=True
                        surface=points[selected]
                    else:
                        truth=geom&np.isin(labels[:,:,1],part_ids)
                        selected=truth[y,x];surface=points[selected]
                    np.savez_compressed(out/(uid+'.npz'),mask=truth,parent=parent,depth=depth,world_to_pixel=f.world_to_pixel)
                    overlay=f.rgb.copy();overlay[truth]=(overlay[truth]*.5+np.array([0,80,255])*.5).astype(np.uint8)
                    Image.fromarray(overlay).save(out/(uid+'_reference.png'))
                    by_source[uid]=(truth,parent,surface)
                data=by_source.get(uid)
                if data is None:continue
                truth,parent,surface=data
                base=dict(record_id=row['id'],region_id=region,candidate_index=row['payload'].get('candidate_index'),
                    observation_id=uid,rgb_sha256=hashlib.sha256(f.rgb.tobytes()).hexdigest(),
                    review_method=config['version'],invalidated=not row['valid'])
                reviews.append(dict(base,**assess(mask,truth,parent,surface,f.world_to_pixel,None,config,f.self_mask)))
                for binding in bindings:
                    p=binding['payload']
                    if p.get('region_id')!=region:continue
                    events.append(dict(base,binding_record_id=binding['id'],target_ref=p['target_ref'],
                        subgoal_id=p.get('subgoal_id'),snapshot=p.get('target_snapshot'),
                        **assess(mask,truth,parent,surface,f.world_to_pixel,p.get('position'),config,f.self_mask)))
        finally:sim.set_state_from_flattened(saved);sim.forward()
        unknown_bindings=[b['id'] for b in bindings if b['id'] not in {e['binding_record_id'] for e in events}]
        summary=dict(candidate_reviews=reviews,published_bindings=events,unreviewed_binding_ids=unknown_bindings,
            false_release_count=sum(e['verdict']=='fail' for e in events),reference_role=target['reference_role'],
            config=config,reference_mapping=dict(parent_fixture=prefix,parent_geom_ids=parent_ids,part_geom_ids=part_ids,cad_geom_ids=cad),
            all_bindings_pass=bool(events) and not unknown_bindings and all(e['verdict']=='pass' for e in events),
            oracle_generated_after_agent_closed=True)
        (out/'review.json').write_text(json.dumps(summary,indent=2))
        return summary
