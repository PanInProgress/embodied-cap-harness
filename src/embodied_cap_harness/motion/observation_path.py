"""Sampled observation-path contracts, not a continuous visibility proof."""
import numpy as np
from embodied_cap_harness.perception.robot_visibility import RobotRayModel


def visibility(ctx, local_map, targets, qpos, cloud=None):
    """Predict calibrated FoV, exact self occlusion, and known surface occlusion.

    Unknown external sight lines remain opportunities, never verified free.
    Multiple cameras may jointly cover the observation region.
    """
    env=ctx.env; sim=env.sim
    groups=np.asarray(sim._render_context_offscreen.vopt.geomgroup).copy()
    robot=RobotRayModel(env,groups,qpos=qpos)
    in_fov=np.zeros(len(targets),bool); visible=in_fov.copy(); cameras=[]
    for view in local_map.views:
        if not view.camera_id or not 0<=ctx.step_count-view.step<=3:
            continue
        cid=sim.model.camera_name2id(view.camera_id)
        old=np.eye(4);new=np.eye(4)
        old[:3,:3]=sim.data.cam_xmat[cid].reshape(3,3);old[:3,3]=sim.data.cam_xpos[cid]
        new[:3,:3]=robot.data.cam_xmat[cid].reshape(3,3);new[:3,3]=robot.data.cam_xpos[cid]
        # Proposals require current views; this transform is relative to their
        # captured camera pose. Capture the old transform through inverse P.
        # Camera extrinsics are not available separately in legacy frames:
        # callers refresh views immediately before planning/execution.
        P=view.world_to_pixel@old@np.linalg.inv(new)
        projected=np.c_[targets,np.ones(len(targets))]@P.T
        z=projected[:,2];uv=projected[:,:2]/np.maximum(z[:,None],1e-9)
        h,w=view.depth.shape
        inside=(z>.08)&(z<3.5)&(uv[:,0]>2)&(uv[:,0]<w-3)&(uv[:,1]>2)&(uv[:,1]<h-3)
        in_fov |= inside
        ray=robot.camera(P); opportunity=np.zeros(len(targets),bool)
        zbuf=np.full((h,w),np.inf)
        if cloud is not None and len(cloud):
            pc=cloud@P.T; depth=pc[:,2]
            pix=np.rint(pc[:,:2]/np.maximum(depth[:,None],1e-9)).astype(int)
            valid=(depth>0)&(pix[:,0]>=0)&(pix[:,0]<w)&(pix[:,1]>=0)&(pix[:,1]<h)
            np.minimum.at(zbuf,(pix[valid,1],pix[valid,0]),depth[valid])
        self_hidden=0;external_hidden=0
        for index in np.flatnonzero(inside):
            u,v=np.rint(uv[index]).astype(int)
            own_depth=ray(u,v)
            if own_depth is not None and own_depth<z[index]+.015:
                self_hidden+=1;continue
            if np.min(zbuf[max(0,v-1):v+2,max(0,u-1):u+2])<z[index]-.015:
                external_hidden+=1;continue
            opportunity[index]=True
        visible |= opportunity
        cameras.append(dict(camera_id=view.camera_id,in_fov=int(inside.sum()),
                            self_hidden=self_hidden,known_surface_hidden=external_hidden))
    return dict(in_fov=int(in_fov.sum()),opportunities=int(visible.sum()),
                samples=len(targets),cameras=cameras,
                interpretation='predicted_opportunity_not_measurement')


def visibility_contract(profile):
    """Permit initial acquisition, but reject loss after acquisition.

    Require a region sample in a camera FoV at every checkpoint and at least
    one unoccluded opportunity at the endpoint. This does not prove all unknown
    points can be measured; actual fixed-point depth acceptance is still needed.
    """
    acquired=False
    if not profile:return 'missing_trajectory_visibility'
    for row in profile:
        if row['in_fov']==0:return 'observation_region_outside_fov'
        if acquired and row['opportunities']==0:return 'predicted_visibility_lost'
        acquired |= row['opportunities']>0
    return '' if acquired and profile[-1]['opportunities']>0 else 'no_endpoint_visibility'
