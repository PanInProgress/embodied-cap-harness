"""Batch surface-cell records. Cells describe measured surfaces, not occupancy."""
from collections.abc import MutableMapping
import numpy as np
from embodied_cap_harness.world.world_types import Surface

class GridSurfaces(MutableMapping):
    def __init__(self,resolution=.015):
        self.records={};self.index={};self.keys={};self.spatial={};self.resolution=resolution
    def _add_spatial(self,uid,key):
        cell=key[:3];self.spatial[cell]=self.spatial.get(cell,frozenset())|{uid}
    def _key(self,p,n):
        return tuple(np.r_[np.floor(np.asarray(p)/self.resolution).astype(np.int64),(np.asarray(n)>=0).astype(np.int64)])
    def __len__(self):return len(self.records)
    def __iter__(self):return iter(self.records)
    def __delitem__(self,key):
        old=self.keys.pop(key,None)
        if old is not None and self.index.get(old)==key:self.index.pop(old)
        if old is not None:
            cell=old[:3];remaining=self.spatial.get(cell,frozenset())-{key}
            if remaining:self.spatial[cell]=remaining
            else:self.spatial.pop(cell,None)
        del self.records[key]
    def __setitem__(self,key,value):
        if key in self.records:del self[key]
        self.records[key]=value
        cell=self._key(value.position,value.normal);self.keys[key]=cell;self.index[cell]=key
        self._add_spatial(key,cell)
    def __getitem__(self,key):
        value=self.records[key]
        if isinstance(value,Surface):return value
        batch,index=value
        surface=Surface(key,tuple(batch['points'][index]),tuple(batch['normals'][index]),
            int(batch['weights'][index]),batch['supports'][index],batch['step'],
            owner_id=None if batch['owners'][index]<0 else int(batch['owners'][index]))
        self.records[key]=surface
        return surface
    def copy(self):
        other=GridSurfaces(self.resolution);other.records=self.records.copy()
        other.index=self.index.copy();other.keys=self.keys.copy();other.spatial=self.spatial.copy();return other
    def commit(self,ids,points,normals,weights,supports,step,owners):
        batch=dict(points=points.copy(),normals=normals.copy(),weights=weights.copy(),
                   supports=tuple(supports),step=step,owners=owners.copy())
        cells=np.c_[np.floor(points/self.resolution).astype(np.int64),(normals>=0).astype(np.int64)]
        for row,uid in enumerate(ids):
            uid=int(uid)
            if uid in self.records:del self[uid]
            self.records[uid]=(batch,row)
            key=tuple(cells[row]);self.keys[uid]=key;self.index[key]=uid
            self._add_spatial(uid,key)

    def region(self,low,high):
        import itertools
        low,high=np.asarray(low),np.asarray(high)
        a=np.floor(low/self.resolution).astype(int);b=np.floor(high/self.resolution).astype(int)
        if np.prod(b-a+1)<=max(1,len(self.spatial)*2):
            cells=itertools.product(*(range(int(x),int(y)+1) for x,y in zip(a,b)))
        else:
            cells=(cell for cell in self.spatial if np.all(np.asarray(cell)>=a)&np.all(np.asarray(cell)<=b))
        for cell in cells:
            for uid in self.spatial.get(tuple(cell),()):
                surface=self[uid]
                if np.all(np.asarray(surface.position)>=low)&np.all(np.asarray(surface.position)<=high):yield surface

from collections.abc import Mapping
class SurfaceView(Mapping):
    def __init__(self,store):self._store=store
    def __iter__(self):return iter(self._store)
    def __len__(self):return len(self._store)
    def __getitem__(self,key):return self._store[key]
    def region(self,low,high):return self._store.region(low,high)

def region_surfaces(surfaces,low,high):
    if hasattr(surfaces,'region'):return surfaces.region(low,high)
    return (s for s in surfaces.values() if np.all(np.asarray(s.position)>=low)&np.all(np.asarray(s.position)<=high))

def fuse(world,frame,points,normals,owners):
    """One representative per spatial cell and normal octant; bounded weights."""
    keys=np.c_[np.floor(points/world.resolution).astype(np.int64),(normals>=0).astype(np.int64)]
    _,first=np.unique(keys,axis=0,return_index=True)
    points,normals,owners,keys=points[first],normals[first],owners[first],keys[first]
    index=world._surfaces.index
    ids=np.array([index.get(tuple(key),-1) for key in keys],dtype=np.int64)
    weights=np.ones(len(ids),dtype=np.int64);supports=[(frame.observation_id,)]*len(ids)
    rows=np.flatnonzero(ids>=0)
    if len(rows):
        old=[world._surfaces[int(ids[i])] for i in rows]
        oldp=np.array([s.position for s in old]);oldn=np.array([s.normal for s in old])
        valid=(np.linalg.norm(points[rows]-oldp,axis=1)<world.resolution)&(np.sum(normals[rows]*oldn,axis=1)>.8)
        ids[rows[~valid]]=-1
        rows=rows[valid];old=[s for s,v in zip(old,valid) if v]
        if len(rows):
            w=np.array([min(s.weight,31) for s in old]);weights[rows]=w+1
            points[rows]=(np.array([s.position for s in old])*w[:,None]+points[rows])/(w[:,None]+1)
            normals[rows]+=np.array([s.normal for s in old])*w[:,None]
            normals[rows]/=np.linalg.norm(normals[rows],axis=1)[:,None]
            for row,s in zip(rows,old):
                supports[row]=tuple(dict.fromkeys(s.support_ids+(frame.observation_id,)))[-4:]
                if owners[row]<0 and s.owner_id is not None:owners[row]=s.owner_id
    new=np.flatnonzero(ids<0)
    ids[new]=np.arange(world._next_surface,world._next_surface+len(new));world._next_surface+=len(new)
    oldcells={int(uid):world._surfaces.keys.get(int(uid)) for uid in ids}
    world._surfaces.commit(ids,points,normals,weights,supports,world._step,owners)
    for uid in ids:
        uid=int(uid);old=oldcells[uid];new=world._surfaces.keys[uid][:3]
        if old is not None and old[:3]!=new:
            bucket=world._cells.get(old[:3],[])
            if uid in bucket:bucket.remove(uid)
        bucket=world._cells[new]
        if uid not in bucket:bucket.append(uid)
