"""Robot-only CAD ray evidence, captured at the observation timestamp.

Never intersects scene geoms. Uses robot kinematics/model as proprioceptive
evidence, not simulator object identity or environmental ground truth.
"""
import numpy as np
import mujoco


class RobotRayModel:
    _mesh_cache = {}
    def __init__(self, env, visible_groups=None, qpos=None):
        self.model = env.sim.model._model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = env.sim.data.qpos if qpos is None else qpos
        mujoco.mj_forward(self.model, self.data)
        self.ids = np.array([i for i,b in enumerate(self.model.geom_bodyid)
            if (mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,int(b)) or '')
                .startswith(('robot0_','gripper0_','mobilebase0_'))
            and (visible_groups is None or bool(visible_groups[self.model.geom_group[i]]))],dtype=int)
        self.centers = self.data.geom_xpos[self.ids].copy()
        self.radii = self.model.geom_rbound[self.ids].copy()
        physical=[i for i,b in enumerate(self.model.geom_bodyid)
            if (mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,int(b)) or '')
                .startswith(('robot0_','gripper0_','mobilebase0_'))
            and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])
            and int(self.model.geom_type[i]) in [int(x) for x in
                (mujoco.mjtGeom.mjGEOM_SPHERE,mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_CAPSULE)]]
        # Optical rays use rendered geometry; known physical interiors also
        # use the robot's actual analytic collision solids, never bound spheres.
        self.volume_ids=np.union1d(self.ids,np.asarray(physical,dtype=int))

    def contains(self, points, margin=.003):
        """Known self interior, never an environmental free-space measurement.

        Only exact primitive interiors or closed, consistently oriented mesh
        interiors qualify. Open meshes and boundary points remain unconfirmed.
        """
        points=np.asarray(points,float);inside=np.zeros(len(points),bool)
        for gid in self.volume_ids:
            center=self.data.geom_xpos[gid];radius=self.model.geom_rbound[gid]
            possible=np.flatnonzero((~inside)&(np.sum((points-center)**2,axis=1)<radius**2))
            if not len(possible):continue
            local=(points[possible]-center)@self.data.geom_xmat[gid].reshape(3,3)
            size=self.model.geom_size[gid];kind=int(self.model.geom_type[gid])
            selected=np.zeros(len(local),bool)
            if kind==int(mujoco.mjtGeom.mjGEOM_SPHERE):
                selected=np.linalg.norm(local,axis=1)<size[0]-margin
            elif kind==int(mujoco.mjtGeom.mjGEOM_BOX):
                selected=np.all(np.abs(local)<size-margin,axis=1)
            elif kind==int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                delta=local.copy();delta[:,2]-=np.clip(delta[:,2],-size[1],size[1])
                selected=np.linalg.norm(delta,axis=1)<size[0]-margin
            elif kind==int(mujoco.mjtGeom.mjGEOM_MESH):
                mid=int(self.model.geom_dataid[gid]);key=(self.model,mid)
                if key not in self._mesh_cache:
                    va=int(self.model.mesh_vertadr[mid]);vn=int(self.model.mesh_vertnum[mid])
                    fa=int(self.model.mesh_faceadr[mid]);fn=int(self.model.mesh_facenum[mid])
                    vertices=np.asarray(self.model.mesh_vert[va:va+vn],float)
                    faces=np.asarray(self.model.mesh_face[fa:fa+fn],int)
                    # Rendering meshes may duplicate coordinates at UV/normal
                    # seams. Weld exact coordinates for topology checking only;
                    # do not bridge geometric gaps or invent missing faces.
                    _,welded=np.unique(vertices,axis=0,return_inverse=True)
                    topology=welded[faces]
                    edges=np.concatenate([topology[:,[0,1]],topology[:,[1,2]],topology[:,[2,0]]])
                    _,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
                    directed,dc=np.unique(edges,axis=0,return_counts=True)
                    opposite={tuple(e):int(c) for e,c in zip(directed,dc)}
                    closed=bool(len(counts) and np.all(counts==2) and
                        all(opposite.get((int(e[1]),int(e[0])),0)==c for e,c in zip(directed,dc)))
                    if closed:
                        triangles=vertices[faces]
                        normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
                        norm=np.linalg.norm(normal,axis=1);valid=norm>1e-10
                        self._mesh_cache[key]=(triangles[valid],normal[valid]/norm[valid,None])
                    else:self._mesh_cache[key]=None
                geometry=self._mesh_cache[key]
                if geometry is not None:
                    triangles,normal=geometry
                    for j,p in enumerate(local):
                        # Infinite face-plane distance is a conservative lower
                        # bound on distance to triangle surfaces.
                        if np.min(np.abs(np.sum((p-triangles[:,0])*normal,axis=1)))<margin:continue
                        a,b,c=(triangles-p).transpose(1,0,2)
                        la,lb,lc=np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1),np.linalg.norm(c,axis=1)
                        numerator=np.sum(a*np.cross(b,c),axis=1)
                        denominator=la*lb*lc+np.sum(a*b,axis=1)*lc+np.sum(b*c,axis=1)*la+np.sum(c*a,axis=1)*lb
                        winding=np.sum(2*np.arctan2(numerator,denominator))/(4*np.pi)
                        selected[j]=abs(abs(winding)-1)<1e-3
            inside[possible[selected]]=True
        return inside

    def camera(self, world_to_pixel, pixel_offset=(0.,0.)):
        transform = np.asarray(world_to_pixel).copy()
        inverse = np.linalg.inv(transform)
        origin = inverse[:3,3].copy()
        cache = {}
        hit_info = {}
        def depth(u,v):
            key = (int(u),int(v))
            if key in cache:
                return cache[key]
            vector = inverse[:3,:3] @ np.array([u+pixel_offset[0],v+pixel_offset[1],1.])
            vector /= np.linalg.norm(vector)
            delta = self.centers-origin
            along = delta @ vector
            perpendicular = np.sum(delta*delta,axis=1)-along*along
            possible = np.flatnonzero((along+self.radii>0)&(perpendicular<=self.radii**2))
            nearest = float('inf')
            nearest_gid = None
            for index in possible:
                gid = int(self.ids[index]); kind = int(self.model.geom_type[gid])
                if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
                    hit = mujoco.mj_rayMesh(self.model,self.data,gid,origin,vector)
                elif kind in [int(x) for x in (mujoco.mjtGeom.mjGEOM_SPHERE,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                        mujoco.mjtGeom.mjGEOM_CYLINDER,mujoco.mjtGeom.mjGEOM_BOX)]:
                    hit = mujoco.mju_rayGeom(self.data.geom_xpos[gid],
                        self.data.geom_xmat[gid],self.model.geom_size[gid],origin,vector,kind)
                else:
                    continue
                if hit >= 0:
                    if hit < nearest:
                        nearest,nearest_gid = hit,gid
            value = None if not np.isfinite(nearest) else float(
                (transform @ np.r_[origin+nearest*vector,1.])[2])
            cache[key] = value
            hit_info[key] = dict(geom_id=nearest_gid,
                geom_name=(mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,nearest_gid)
                           if nearest_gid is not None else None))
            return value
        depth.hit_info = hit_info
        return depth
