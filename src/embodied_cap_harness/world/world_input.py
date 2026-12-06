"""RGB-D frontend. Robot masks derive only from robot CAD/proprioception.

Segmentation is a replaceable detection frontend; persistent association belongs
to WorldService. It runs on all camera observations, independently of tasks.
"""
import numpy as np
from embodied_cap_harness.world.world_types import Observation,Detection,RobotRecord
from embodied_cap_harness.perception.camera import calibrated_world_to_pixel
from embodied_cap_harness.perception.robot_visibility import RobotRayModel
from embodied_cap_harness.perception.segment import segment_depth_image


def make_observation(observation_id,camera_id,step,timestamp,depth,projection,rgb,robot):
    h,w=depth.shape;yy,xx=np.mgrid[:h,:w]
    valid=np.isfinite(depth)&(depth>.05)&(depth<5)
    inverse=np.linalg.inv(projection)
    world=np.stack([xx*depth,yy*depth,depth,np.ones_like(depth)],axis=-1)@inverse.T
    near=np.zeros((h,w),bool)
    for center,radius in zip(robot.centers,robot.radii):
        near |= np.sum((world[:,:,:3]-center)**2,axis=-1)<(radius+.02)**2
    own=np.zeros((h,w),bool);uncertain=own.copy();ray=robot.camera(projection)
    padded=np.pad(depth,1,mode='edge')
    neighbors=np.stack([padded[y:y+h,x:x+w] for y in range(3) for x in range(3)])
    finite=np.isfinite(neighbors)&(neighbors>.05)&(neighbors<5)
    spread=np.max(np.where(finite,neighbors,-np.inf),axis=0)-np.min(np.where(finite,neighbors,np.inf),axis=0)
    for v,u in zip(*np.nonzero(near&valid)):
        predicted=ray(int(u),int(v))
        if predicted is None:continue
        own[v,u]=abs(predicted-depth[v,u])<=.015
        uncertain[v,u]=predicted<depth[v,u]-.015 and spread[v,u]>.05
    return Observation(observation_id,camera_id,step,timestamp,depth,projection,own,uncertain,rgb)


def current_robot_frames(env,obs,step,cameras,image_fn,noise_fn=None):
    import robosuite.utils.camera_utils as CU
    robot=RobotRayModel(env,np.asarray(env.sim._render_context_offscreen.vopt.geomgroup).copy())
    frames=[]
    for camera in cameras:
        real=CU.get_real_depth_map(env.sim,np.squeeze(image_fn(obs,camera+'_depth')))
        depth=noise_fn(real,camera) if noise_fn else real
        h,w=depth.shape;projection=calibrated_world_to_pixel(env.sim,camera,h,w)
        if __import__('os').environ.get('MUJOCO_GL') == 'egl':
            # GPU rasterization provides visible robot CAD IDs. Environmental
            # IDs are discarded and never become semantic detections.
            import mujoco
            segmentation=env.sim.render(width=w,height=h,camera_name=camera,segmentation=True)[::-1]
            own=(segmentation[:,:,0]==int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(segmentation[:,:,1],robot.ids)
            boundary=np.zeros_like(own)
            boundary[1:] |= own[1:]!=own[:-1]
            boundary[:-1] |= own[1:]!=own[:-1]
            boundary[:,1:] |= own[:,1:]!=own[:,:-1]
            boundary[:,:-1] |= own[:,1:]!=own[:,:-1]
            frame=Observation(f'ob-{step}-{camera}',camera,step,float(env.sim.data.time),depth,
                              projection,own,boundary,image_fn(obs,camera+'_image'))
        else:
            frame=make_observation(f'ob-{step}-{camera}',camera,step,float(env.sim.data.time),depth,
                                   projection,image_fn(obs,camera+'_image'),robot)
        frames.append(frame)
    return tuple(frames)


def ingest_robot_observation(world,env,obs,step,cameras,image_fn,noise_fn=None,update_entities=True):
    frames=current_robot_frames(env,obs,step,cameras,image_fn,noise_fn)
    detections=[]
    for frame in frames:
        if not update_entities:continue
        from embodied_cap_harness.perception.mapping_resolution import geometry_view
        geometry=geometry_view(frame)
        clean=geometry.depth.copy();clean[geometry.self_mask|geometry.uncertain_mask]=np.nan
        clusters=segment_depth_image(clean,np.linalg.inv(geometry.world_to_pixel),min_points=60)
        for cluster in clusters:
            points=cluster.points
            points=points[np.linspace(0,len(points)-1,min(128,len(points)),dtype=int)]
            uv,_,inside=frame.project(points);u,v=uv[inside].T
            appearance=tuple(np.mean(frame.rgb[v,u],axis=0)/255.) if len(u) else ()
            detections.append(Detection(frame.observation_id,tuple(map(tuple,points)),appearance))
    values=tuple((key,tuple(np.asarray(value,dtype=float).ravel()),tuple(np.asarray(value).shape))
        for key,value in obs.items() if key.startswith('robot0_') and 'image' not in key and 'depth' not in key)
    robot_state=RobotRecord(step,float(env.sim.data.time),values)
    return world.ingest(frames,detections,robot_state=robot_state,update_entities=update_entities)
