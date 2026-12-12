"""Owner-thread evidence workbench; perception is separate from motion."""
import base64
from dataclasses import asdict, is_dataclass
import io
from pathlib import Path
from uuid import uuid4
import numpy as np
from PIL import Image, ImageDraw
from .sdk_contract import fault


def _mask_connected_components(mask):
    try:
        from scipy.ndimage import label as nd_label
        return int(nd_label(mask)[1])
    except Exception:
        # Pure-Python 4-connected BFS fallback on bounding-box crop
        ys, xs = np.where(mask)
        if not len(ys):
            return 0
        sub = mask[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        h, w = sub.shape
        visited = np.zeros_like(sub, dtype=bool)
        count = 0
        for r in range(h):
            for c in range(w):
                if sub[r, c] and not visited[r, c]:
                    count += 1
                    stack = [(r, c)]
                    visited[r, c] = True
                    while stack:
                        cr, cc = stack.pop()
                        for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                            if 0 <= nr < h and 0 <= nc < w and sub[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                stack.append((nr, nc))
        return count


def image_payload(image):
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format='PNG')
    return dict(type='image', mime='image/png', data=base64.b64encode(buffer.getvalue()).decode())


def region_detail(rgb,overlay,box):
    h,w=rgb.shape[:2]
    margin=max(48,int(.5*min(box[2]-box[0],box[3]-box[1])))
    bounds=[max(0,int(box[0])-margin),max(0,int(box[1])-margin),
            min(w,int(np.ceil(box[2]))+margin),min(h,int(np.ceil(box[3]))+margin)]
    sheet=Image.new('RGB',(800,430),(35,35,35));draw=ImageDraw.Draw(sheet)
    for index,array in enumerate((rgb,overlay)):
        crop=Image.fromarray(array).crop(bounds)
        scale=min(390/crop.width,390/crop.height)
        crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.NEAREST)
        sheet.paste(crop,(index*400+5,35))
    draw.text((5,5),'RGB context; original xyxy='+str(bounds),fill='white')
    draw.text((405,5),'SAM: green = annotation, NOT object color',fill='white')
    return dict(image_payload(sheet),kind='region_detail',original_box=bounds)


def candidate_comparison(frame,masks,scores,box):
    """Identical source-local crops; full-scene thumbnails hide thin parts."""
    h,w=frame.depth.shape
    margin=48
    bounds=[max(0,int(box[0])-margin),max(0,int(box[1])-margin),
            min(w,int(np.ceil(box[2]))+margin),min(h,int(np.ceil(box[3]))+margin)]
    sheet=Image.new('RGB',(900,300*((len(masks)+2)//3)),(30,30,30));draw=ImageDraw.Draw(sheet)
    summaries=[];panels=[]
    for i,(candidate,score) in enumerate(zip(masks,scores)):
        mask=np.asarray(candidate,bool).squeeze();area=int(mask.sum())
        y,x=np.where(mask);valid=mask&np.isfinite(frame.depth)&(frame.depth>.05)&(frame.depth<5)&~frame.self_mask&~frame.uncertain_mask
        summaries.append(dict(candidate_index=i,score=float(score),area_pixels=area,
            mask_bbox_pixels=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if area else None,
            valid_depth_fraction=float(valid.sum()/max(1,area)),
            robot_fraction=float((mask&frame.self_mask).sum()/max(1,area)),
            uncertain_fraction=float((mask&frame.uncertain_mask).sum()/max(1,area)),
            semantic_identity='unknown; SAM score is not part identity'))
        overlay=frame.rgb.copy();overlay[mask]=(overlay[mask]*.5+np.array([0,255,0])*.5).astype(np.uint8)
        preview=Image.fromarray(overlay).crop(bounds)
        preview.thumbnail((292,238))
        left,top=(i%3)*300,(i//3)*300
        draw.text((left+3,top+3),f'candidate {i}; SAM={float(score):.3f}',fill='white')
        draw.text((left+3,top+19),'annotation, not identity; same crop',fill='white')
        sheet.paste(preview,(left+4,top+43))
        sx=preview.width/(bounds[2]-bounds[0]);sy=preview.height/(bounds[3]-bounds[1])
        panels.append(dict(candidate_index=i,panel_box=[left+4,top+43,left+4+preview.width,top+43+preview.height],
            gallery_pixel_to_original=[[1/sx,0,bounds[0]+.5/sx-.5-(left+4)/sx],
                                       [0,1/sy,bounds[1]+.5/sy-.5-(top+43)/sy]]))
    return dict(image_payload(sheet),kind='candidate_gallery',observation_id=frame.observation_id,
        camera_id=frame.camera_id,original_box=bounds,original_size=[w,h],
        panels=panels,
        view_scope='source-local comparison; clean RGB is in region_detail; no new viewpoint'),summaries


class Workbench:
    MOTION_METHODS=frozenset({'move_arm','set_eef_orientation','set_gripper','move_base',
        'move_torso','compliant_contact','observe','contact_status'})
    METHODS={'world':('clock','latest_observations','observation','query','validate_evidence','append',
        'reject','get_hypothesis','robot','observation_status','target_status','execution','describe_api',
        'check_arm_path','check_base_path'),
        'perception':('to_pixels','coordinate_view','crop','segment','region','components','derive_region','measure','diagnose','inspect_target','bind_target','assess_geometry','compare_measurements','triangulate','intersect_plane','describe_scene')}
    def __init__(self, api, root):
        self.api, self.world, self.root = api, api.world, Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.regions = {}
        self.presented_regions = set()
        self.cache = {}
        self.sam_batches = {}
        self.binding_failures={}
        self.current_cell={}
        self.crop_queries={}
        self.segment_queries={}
        self.trace=None

    def region_record(self,uid):
        return next((r for r in self.world.episode_records.query('Measurement')
            if r['payload'].get('method') in {'sam3_box','derived_region'} and r['payload'].get('region_id')==uid),None)

    def frame(self, uid):
        frame = self.world._raw.get(uid)
        if frame is None:
            frame = next((f for f in self.world.snapshot().current if f.observation_id == uid), None)
        if frame is None:
            meta=self.world._observations.get(uid,{})
            blob=meta.get('blob')
            if blob and self.world.evidence_root:
                self.world.flush_evidence()
                from embodied_cap_harness.world.world_types import Observation
                with np.load(self.world.evidence_root/blob,allow_pickle=False) as data:
                    frame=Observation(uid,meta['camera_id'],meta['step'],meta['timestamp'],
                        data['depth'],data['world_to_pixel'],data['self_mask'],data['uncertain_mask'],
                        data['rgb'] if data['rgb'].size else None)
        if frame is None:
            raise ValueError('observation not available in this episode')
        return frame

    def handle(self, operation, args, kwargs):
        if self.trace:
            return self.trace.tool(operation,args,kwargs,lambda:self._handle(operation,args,kwargs),
                                   after=lambda:self.trace.sync_world(self.world))
        return self._handle(operation,args,kwargs)

    def _handle(self, operation, args, kwargs):
        capture=getattr(self.api,'evaluation_capture',None)
        if capture:capture()
        if operation == 'workbench':
            try:
                return self.call(*args, **kwargs)
            except KeyError as error:
                location=str(kwargs.get('domain',''))+'.'+str(kwargs.get('method',''))
                raise ValueError('Unknown or missing reference in '+location+': '+repr(error.args)) from None
        if operation not in self.MOTION_METHODS:
            raise ValueError('Coding SDK exposes motion and measured observations only; benchmark truth and legacy perception protocols are not agent tools')
        if kwargs.get('target_ref') and getattr(self.api,'require_stage_contract',False):
            ref=kwargs['target_ref']
            rows=[r for r in self.world.episode_records.query('Measurement') if r['payload'].get('target_ref')==ref and r['payload'].get('method')=='reviewed_target_binding']
            from .stage_contract import current_binding
            if not rows or not current_binding(self.world.episode_records,rows[-1],rows[-1]['payload'].get('subgoal_id')):
                raise ValueError('target no longer matches current stage roles; rebind or replan')
        from embodied_cap_harness.runtime.python_policy import PolicyAPI
        if operation=='compliant_contact':
            ref=kwargs.get('target_ref')
            if ref is None and kwargs.get('part_id') is not None:
                ref=next((key for key,t in reversed(list(self.world.target_measurements.items()))
                    if t.get('association',{}).get('part_id')==kwargs['part_id']),None)
            target=self.world.target_measurements.get(ref,{})
            if target.get('semantic_evidence',{}).get('source')=='workbench_mask_review':
                from embodied_cap_harness.perception.target_measurements import resolve_measurement
                current=resolve_measurement(self.world,ref)
                if not target.get('contact_geometry_supported') or current.get('status')!='localized' or not current.get('interaction_ready'):
                    raise ValueError('coarse localization is not current contact geometry; reassess current geometry and interaction direction before contact')
        before = [f.observation_id for f in self.world.latest_observations()]
        start=getattr(self.api.ctx,'step_count',0)
        try:
            result = getattr(PolicyAPI(self.api), operation)(*args, **kwargs)
        except Exception as error:
            executed=getattr(self.api.ctx,'step_count',start)-start
            after=[f.observation_id for f in self.world.latest_observations()]
            self.world.episode_records.append('ActionRecord',dict(operation=operation,
                arguments=dict(args=args,kwargs=kwargs),before=before,after=after,
                error=type(error).__name__+': '+str(error),executed_steps=executed,
                partial_execution=executed>0,effect_confirmed=False),after)
            if executed>0:self.invalidate_motion_measurements()
            raise
        data = dict(asdict(result), ok=result.ok) if is_dataclass(result) else result
        after = [f.observation_id for f in self.world.latest_observations()]
        self.world.episode_records.append('ActionRecord', dict(operation=operation,
            arguments=dict(args=args, kwargs=kwargs), result=data,
            before=before, after=after, effect_confirmed=False), after)
        if getattr(self.api.ctx,'step_count',start)>start and operation in {
            'move_arm','set_eef_orientation','move_base','move_torso','set_gripper','compliant_contact'}:
            self.invalidate_motion_measurements()
        return data

    def invalidate_motion_measurements(self):
        for row in self.world.episode_records.query('Measurement'):
            self.world.episode_records.invalid[row['id']] = 'robot_or_object_may_have_moved; remeasure'
        for measured in self.world.target_measurements.values():
            evidence=measured.get('semantic_evidence',{})
            if evidence.get('source') == 'workbench_mask_review':
                evidence['revoked']=True
                measured.update(contact_geometry_supported=False,usable_for=['historical_search'])

    def _measurement(self,uid):
        self._check_ledger_id(uid,'record_id')
        row=next((r for r in self.world.episode_records.query('Measurement') if r['id']==uid and r['valid']),None)
        if row is None:raise ValueError('valid measurement record required')
        return row

    @staticmethod
    def _check_ledger_id(value,field):
        if type(value) is not int:
            raise fault('invalid_record_id_type','expected integer ledger record ID; use the returned record id field',
                field=field,actual_type=type(value).__name__,expected='integer ledger ID, not a record dict or string target_ref')

    def _plane_geometry(self,frame,pixel,normal,offset,plane_record_id=None):
        from embodied_cap_harness.perception.geometry_workbench import intersect_plane,mask_cloud,ray,camera_calibration
        result=intersect_plane(frame,pixel,normal,offset)
        result.update(pixel=list(pixel),plane_normal=list(normal),plane_offset=float(offset))
        if plane_record_id is None:return result
        row=self._measurement(plane_record_id);region=row['payload'].get('region_id')
        if region not in self.regions:raise ValueError('measured plane must reference an available region')
        pf,pm=self.regions[region];plane=mask_cloud(pf,pm);quality=plane['quality']
        n=np.asarray(normal,float);length=np.linalg.norm(n)
        if length<1e-9:raise ValueError('nonzero plane normal required')
        n=n/length;offset=float(offset)/length
        if (quality['point_count']<20 or quality['self_overlap_fraction']>.05 or
            abs(np.dot(n,plane['normal']))<np.cos(np.deg2rad(5)) or
            abs(np.dot(n,plane['centroid'])+offset)>.005+3*quality['plane_rms_m']):
            raise ValueError('plane parameters disagree with measured surface')
        origin,direction=ray(frame,pixel);incidence=abs(np.dot(n,direction))
        focal=min(abs(camera_calibration(frame)['intrinsics'][j][j]) for j in (0,1))
        uncertainty=max(.004,3*quality['plane_rms_m']/max(incidence,1e-9)+np.linalg.norm(np.asarray(result['position'])-origin)/max(focal,1e-9))
        result.update(plane_record_id=plane_record_id,source_record_ids=[plane_record_id],normal=n.tolist(),
            observation_ids=list(dict.fromkeys([frame.observation_id]+row['observation_ids'])))
        result['quality'].update(requires_valid_plane=False,uncertainty_m=float(uncertainty),plane_rms_m=quality['plane_rms_m'],
            assumption='selected target point lies on measured plane; semantic assumption requires review')
        return result

    def _validated_geometry(self,uid):
        from embodied_cap_harness.perception.geometry_workbench import triangulate
        row=self._measurement(uid);p=row['payload']
        current={f.observation_id for f in self.world.latest_observations()}
        if not set(row['observation_ids'])<=current:raise ValueError('alternative geometry requires current source observations')
        if p.get('method')=='triangulation':
            if 'pixels' not in p:raise ValueError('triangulation needs source pixel correspondences')
            result=triangulate([self.frame(oid) for oid in row['observation_ids']],p['pixels'])
            q=result['quality']
            if not q['consistent'] or not q['synchronized'] or q['max_camera_baseline_m']<.03 or not q.get('visible_correspondences_supported'):
                raise ValueError('independent synchronized triangulation support required')
        elif p.get('method')=='ray_plane':
            if p.get('plane_record_id') is None:raise ValueError('measured plane source required before binding')
            result=self._plane_geometry(self.frame(p['observation_ids'][0]),p['pixel'],p['plane_normal'],p['plane_offset'],p['plane_record_id'])
        else:raise ValueError('alternative binding supports measured triangulation or measured ray-plane geometry')
        if result['quality'].get('uncertainty_m',float('inf'))>.02:raise ValueError('alternative geometry uncertainty exceeds coarse requirement')
        return result

    def call(self, domain, method, **kw):
        if method not in self.METHODS.get(domain,()):
            raise ValueError('unsupported '+str(domain)+'.'+str(method)+'; available methods: '+', '.join(self.METHODS.get(domain,())))
        if domain == 'perception' and method == 'bind_target':
            from copy import deepcopy
            before=deepcopy(self.world.target_measurements)
            sequence=self.world._next_measurement
            from embodied_cap_harness.runtime.execution_journal import encode
            import hashlib,json
            from .stage_contract import latest_plan
            signature=hashlib.sha256(encode(dict(kwargs=kw,
                current=[f.observation_id for f in self.world.latest_observations()],
                invalid=self.world.episode_records.invalid,presented=sorted(self.presented_regions),
                stage_definitions=latest_plan(self.world.episode_records).get('definitions',{}))).encode()).hexdigest()
            if signature in self.binding_failures:
                from embodied_cap_harness.perception.diagnostics import EvidenceDiagnostic
                prior=self.binding_failures[signature]
                raise EvidenceDiagnostic(dict(prior,repeat_rejected=True,
                    recovery='same parameters and evidence already rejected; query diagnostics/compute new point or reobserve; do not replay the cell'))
            try:
                return self._call(domain,method,**kw)
            except Exception as error:
                self.world.target_measurements.clear()
                self.world.target_measurements.update(before)
                self.world._next_measurement=sequence
                if isinstance(error,ValueError):
                    self.binding_failures[signature]=getattr(error,'diagnostic',dict(failure_code='binding_contract_or_geometry',message=str(error)))
                    self.world.episode_records.append('Measurement',dict(method='binding_rejection',signature=signature,
                        parameters=kw,diagnostic=self.binding_failures[signature]),
                        [f.observation_id for f in self.world.latest_observations()])
                raise
        return self._call(domain,method,**kw)

    def _call(self, domain, method, **kw):
        records = self.world.episode_records
        if domain == 'world':
            if method=='describe_api':
                from .sdk_contract import CONTRACTS
                return CONTRACTS
            if method=='execution':
                import json
                number=kw['round_number']
                if type(number) is not int or not 1<=number<=1000:raise ValueError('valid round_number required')
                folder=self.root.parent/('round_'+str(number).zfill(3))
                return dict(round_number=number,code=(folder/'cell.py').read_text() if (folder/'cell.py').exists() else None,
                    result=json.loads((folder/'cell_result.json').read_text()) if (folder/'cell_result.json').exists() else None)
            if method == 'clock':
                snapshot=self.world.snapshot()
                return dict(timestamp=snapshot.timestamp,step=snapshot.step,source='measured_observation_time')
            if method == 'latest_observations':
                return [dict(observation_id=f.observation_id, camera_id=f.camera_id,
                    step=f.step, timestamp=f.timestamp, current=True, shape=list(f.depth.shape))
                    for f in self.world.latest_observations()]
            if method == 'observation':
                f = self.frame(kw['observation_id'])
                from embodied_cap_harness.perception.geometry_workbench import camera_calibration
                depth=f.depth.astype(object)
                depth[~np.isfinite(f.depth)]=None
                return dict(observation_id=f.observation_id, camera_id=f.camera_id, step=f.step,
                    timestamp=f.timestamp, depth=depth.tolist(), world_to_pixel=f.world_to_pixel.tolist(),
                    self_mask=f.self_mask.tolist(), uncertain_mask=f.uncertain_mask.tolist(),
                    rgb=image_payload(f.rgb) if f.rgb is not None else None,
                    robot_state=self.world._observations.get(f.observation_id,{}).get('robot_state'),
                    current=f.observation_id in {x.observation_id for x in self.world.latest_observations()},
                    height=f.depth.shape[0],width=f.depth.shape[1],**camera_calibration(f))
            if method == 'query':
                unsupported=sorted(set(kw)-{'kind','record_id'})
                if unsupported:raise fault('unsupported_query_filter','world.query supports kind and record_id only',unsupported=unsupported,supported=['kind','record_id'])
                kind=kw.get('kind')
                if 'record_id' in kw:
                    value=kw['record_id']
                    if kind=='Observation' and not isinstance(value,str):
                        raise fault('invalid_record_id_type','Observation record_id must be an observation ID string',field='record_id',actual_type=type(value).__name__)
                    if kind not in (None,'Observation'):self._check_ledger_id(value,'record_id')
                    if kind is None and type(value) not in (int,str):self._check_ledger_id(value,'record_id')
                if kind is not None and kind not in records.KINDS|{'Observation'}:
                    raise ValueError('unknown record kind; use Observation/Measurement/ObjectHypothesis/SearchRecord/ActionRecord/PlanRecord; reviewed geometry: world.target_status(target_ref=...)')
                if kind is None or kind=='Observation':
                    current={f.observation_id for f in self.world.latest_observations()}
                    observations=[dict(id=oid,record_id=oid,kind='Observation',payload=dict(meta),
                        current=oid in current,valid=True) for oid,meta in self.world._observations.items()]
                    result=observations if kind=='Observation' else observations+records.query()
                    return [r for r in result if r['id']==kw['record_id']] if 'record_id' in kw else result
                rows=records.query(kw.get('kind'))
                return [r for r in rows if r['id']==kw['record_id']] if 'record_id' in kw else rows
            if method == 'validate_evidence':
                valid=True
                for evidence in kw['evidence']:
                    kind,value=evidence.get('kind'),evidence.get('value')
                    if kind=='observation':
                        valid &= isinstance(value,str) and value in self.world._observations
                    elif kind in {'measurement','hypothesis','action','plan'}:
                        expected={'measurement':'Measurement','hypothesis':'ObjectHypothesis',
                                  'action':'ActionRecord','plan':'PlanRecord'}[kind]
                        valid &= any(r['id']==value and r['valid'] for r in records.query(expected))
                    elif kind=='task':
                        valid &= bool(value) and value==getattr(self.api,'active_node_goal',None)
                    else:
                        valid=False
                return dict(valid=bool(valid),supported_kinds=['observation','measurement','hypothesis','action','plan','task'])
            if method == 'append':
                if kw.get('kind') in {'ActionRecord', 'Observation'}:
                    raise ValueError('ActionRecord and Observation are system-authored; call api.* motion/observe primitives instead')
                if kw.get('kind')=='Measurement' and kw.get('payload',{}).get('method') in {
                    'sam3_box','derived_region','reviewed_target_binding','binding_rejection','contact_geometry_assessment'}:
                    raise ValueError('runtime-authored measurement method; append your Python computation under its own method name')
                prior=kw.get('supersedes')
                if kw.get('kind')=='ObjectHypothesis' and prior is not None:
                    self._check_ledger_id(prior,'supersedes')
                    if type(prior) is not int or not 0<=prior<len(records.rows) or records.rows[prior]['kind']!='ObjectHypothesis':
                        raise ValueError('hypothesis supersedes must reference another ObjectHypothesis by integer ID')
                row=records.append(**kw)
                if kw.get('kind')=='ObjectHypothesis' and kw.get('supersedes') is not None:
                    prior=kw['supersedes']
                    records.invalid[prior]='superseded by hypothesis '+str(row['id'])
                    for measured in self.world.target_measurements.values():
                        evidence=measured.get('semantic_evidence',{})
                        if evidence.get('hypothesis_id')==prior:
                            evidence['revoked']=True;measured['usable_for']=['historical_search']
                            measured['contact_geometry_supported']=False
                if kw.get('kind')=='PlanRecord' and getattr(self.api,'require_stage_contract',False):
                    from .stage_contract import current_binding
                    for binding in records.query('Measurement'):
                        p=binding['payload']
                        if p.get('method')=='reviewed_target_binding' and not current_binding(records,binding,p.get('subgoal_id')):
                            target=self.world.target_measurements.get(p['target_ref'])
                            if target:target['semantic_evidence']['revoked']=True;target['usable_for']=['historical_search']
                return row
            if method == 'reject':
                self._check_ledger_id(kw.get('record_id'),'record_id')
                if not 0<=kw['record_id']<len(records.rows):
                    raise fault('record_not_found','existing ledger record ID required',record_id=kw['record_id'])
                if records.rows[kw['record_id']]['kind']=='ActionRecord':
                    raise ValueError('actual action receipts cannot be invalidated by Agent; append a separate interpretation')
                records.reject(**kw)
                rejected=records.rows[kw['record_id']]
                region_id=rejected['payload'].get('region_id') if rejected['kind']=='Measurement' else None
                for target in self.world.target_measurements.values():
                    evidence=target.get('semantic_evidence',{})
                    if evidence.get('source')=='workbench_mask_review' and (
                        evidence.get('hypothesis_id')==kw['record_id'] or
                        kw['record_id'] in evidence.get('identity_lineage',[]) or
                        (region_id is not None and evidence.get('region_id')==region_id)):
                        evidence['revoked']=True
                return dict(ok=True)
            if method == 'get_hypothesis':
                rows = [r for r in records.query('ObjectHypothesis')
                        if r['payload'].get('name') == kw['name']]
                return rows[-1] if rows else None
            if method == 'robot':
                return self.api.ctx.perception_frame(self.api.ctx.observe_now(force=True))
            if method == 'check_arm_path':
                ctx=self.api.ctx
                obs=ctx.observe_now(force=True)
                start=np.asarray(ctx.eef_pos(obs),dtype=float)
                quat=ctx.eef_quat(obs).copy()
                if 'position' in kw and kw['position'] is not None:
                    target=np.asarray(kw['position'],dtype=float)
                elif 'delta' in kw and kw['delta'] is not None:
                    target=start+np.asarray(kw['delta'],dtype=float)
                else:
                    raise ValueError('check_arm_path requires position=[x,y,z] or delta=[dx,dy,dz]')
                if target.shape!=(3,) or not np.all(np.isfinite(target)):
                    raise ValueError('check_arm_path target must be a finite 3D vector')
                dist=float(np.linalg.norm(target-start))
                within_budget=dist<=0.45
                from embodied_cap_harness.motion.reachability import can_reach_pose, pose_configuration
                from embodied_cap_harness.motion.motion_loop import _clear_prefix
                reachable_fn=lambda p: (pose_configuration(ctx.env,p,quat) is not None or can_reach_pose(ctx.env,p,quat))
                reachable=bool(within_budget and reachable_fn(target))
                if ctx.check_corridor is None:
                    return dict(state='unknown',reachable=reachable,distance_m=round(dist,4),within_budget=within_budget,
                        reason='no_motion_evidence',start=start.tolist(),target=target.tolist(),clear_prefix_point=None)
                ev=ctx.check_corridor(start,target,ctx.step_count)
                samples=max(1,int(ev.get('samples',0)))
                unknown=int(ev.get('unknown',0));occupied=int(ev.get('occupied',0))
                prefix=None if ev.get('state')=='clear' else _clear_prefix(start,target,ctx.check_corridor,ctx.step_count,reachable_fn)
                return dict(state=ev.get('state','unknown'),reachable=reachable,distance_m=round(dist,4),
                    within_budget=within_budget,samples=samples,unknown=unknown,occupied=occupied,
                    unknown_fraction=round(unknown/samples,3),start=start.tolist(),target=target.tolist(),
                    clear_prefix_point=prefix,
                    note='read-only precheck; execution gates still run when api.move_arm is called')
            if method == 'check_base_path':
                ctx=self.api.ctx
                obs=ctx.observe_now(force=True)
                start=np.asarray(ctx.base_pose(obs),dtype=float)
                yaw=float(start[2])
                if 'target_pose' in kw and kw['target_pose'] is not None:
                    target=np.asarray(kw['target_pose'],dtype=float)
                elif 'delta_pose' in kw and kw['delta_pose'] is not None:
                    target=start+np.asarray(kw['delta_pose'],dtype=float)
                elif 'local_delta' in kw and kw['local_delta'] is not None:
                    ld=np.asarray(kw['local_delta'],dtype=float)
                    if ld.shape!=(3,) or not np.all(np.isfinite(ld)):
                        raise ValueError('local_delta must be [forward_m, left_m, delta_yaw_rad]')
                    fwd=np.array([np.cos(yaw),np.sin(yaw)])
                    left=np.array([-np.sin(yaw),np.cos(yaw)])
                    xy=start[:2]+ld[0]*fwd+ld[1]*left
                    target=np.array([xy[0],xy[1],yaw+ld[2]],dtype=float)
                else:
                    raise ValueError('check_base_path requires target_pose=[x,y,yaw], delta_pose=[dx,dy,dyaw], or local_delta=[forward,left,dyaw]')
                if target.shape!=(3,) or not np.all(np.isfinite(target)):
                    raise ValueError('check_base_path target must be a finite [x,y,yaw] vector')
                dist=float(np.linalg.norm(target[:2]-start[:2]))
                within_budget=dist<=1.0
                if ctx.check_base_path is None:
                    return dict(state='unknown',blocking_source='no_base_motion_evidence',distance_m=round(dist,4),
                        within_budget=within_budget,start=start.tolist(),target=target.tolist(),clear_prefix_pose=None)
                ev=ctx.check_base_path(start,target,ctx.step_count)
                prefix=None
                if ev.get('state')!='clear' and dist>=0.04:
                    for alpha in (0.75,0.5,0.25):
                        cand=np.array([start[0]+alpha*(target[0]-start[0]),start[1]+alpha*(target[1]-start[1]),start[2]+alpha*(target[2]-start[2])],dtype=float)
                        if ctx.check_base_path(start,cand,ctx.step_count).get('state')=='clear':
                            prefix=cand.tolist();break
                return dict(state=ev.get('state','unknown'),blocking_source=ev.get('reason') or ev.get('state'),
                    distance_m=round(dist,4),within_budget=within_budget,start=start.tolist(),target=target.tolist(),
                    clear_prefix_pose=prefix,
                    note='read-only precheck; execution gates still run when api.move_base is called')
            if method == 'observation_status':
                current=self.world.latest_observations()
                return dict(verdict='true' if current else 'unknown',reason='current observations available' if current else 'observations unavailable',
                    evidence=[dict(kind='observation',value=f.observation_id) for f in current])
            if method == 'target_status':
                from embodied_cap_harness.perception.target_measurements import resolve_measurement
                ref=kw.get('target_ref')
                state=resolve_measurement(self.world,ref) if ref else dict(status='unknown_target')
                bindings=[r for r in records.query('Measurement') if r['valid'] and
                    r['payload'].get('method')=='reviewed_target_binding' and
                    r['payload'].get('target_ref')==ref and
                    r['payload'].get('measurement_id')==state.get('measurement_id')]
                ready=bool(bindings and state.get('status')=='localized' and state.get('interaction_ready'))
                if getattr(self.api,'require_stage_contract',False):
                    from .stage_contract import current_binding
                    ready=ready and current_binding(records,bindings[-1],kw.get('subgoal_id'))
                return dict(verdict='true' if ready else 'unknown',reason='current reviewed geometry supported' if ready else state.get('reason') or state['status'],
                    evidence=[dict(kind='measurement',value=bindings[-1]['id'])] if ready else [],
                    target_ref=ref,position=state.get('position'),normal=state.get('normal'),
                    usable_for=state.get('usable_for',[]) if ready else ['historical_search'] if ref else [],
                    contact_geometry_supported=bool(ready and state.get('contact_geometry_supported',False)))
        if domain == 'perception':
            from embodied_cap_harness.perception.geometry_workbench import mask_cloud, intersect_plane, triangulate, image_coordinates, crossview_support
            if method in {'region','components','derive_region'}:
                uid=kw.get('region_id',kw.get('source_region_id'));source=self.region_record(uid)
                if source is None or uid not in self.regions:raise fault('region_missing','known region_id required',region_id=uid)
                f,mask=self.regions[uid];current=f.observation_id in {v.observation_id for v in self.world.latest_observations()}
                if method=='components':
                    from embodied_cap_harness.perception.mask_components import describe_components
                    _,description=describe_components(f,mask,kw.get('position'))
                    return dict(description,region_id=uid,record_id=source['id'],observation_id=f.observation_id,current=current,valid=source['valid'])
                if method=='region':
                    result=dict(region_id=uid,record_id=source['id'],observation_id=f.observation_id,current=current,
                        valid=source['valid'],invalid_reason=source.get('invalid_reason'),candidate_index=source['payload'].get('candidate_index'),
                        mask=mask.tolist(),support_mask=(mask&~f.self_mask&~f.uncertain_mask).tolist(),
                        lineage=source['payload'],meaning='part_mask is a claim; support_mask only filters known invalid geometric support; neither proves identity')
                    if kw.get('include_components'):
                        from embodied_cap_harness.perception.mask_components import describe_components
                        labels,description=describe_components(f,mask)
                        result.update(component_labels=labels.tolist(),component_summary=description)
                    return result
                if not source['valid'] or not current:
                    raise fault('region_stale_or_rejected','current valid parent region required',source_record_id=source['id'],current=current,invalid_reason=source.get('invalid_reason'))
                from .mask_wire import unpack_mask
                derived=unpack_mask(kw['mask'],mask.shape) if isinstance(kw.get('mask'),dict) else np.asarray(kw.get('mask'))
                if derived.dtype!=np.bool_ or derived.shape!=mask.shape or int(derived.sum())<20:
                    raise ValueError('derived mask must be boolean, source-sized, with at least 20 supported pixels; this minimum is not semantic coverage certification')
                if (derived&~mask).any():raise ValueError('derived subset cannot invent pixels outside its source region; obtain a new segmentation instead')
                if any(not kw.get(k) for k in ('derivation_method','reason','purpose','claimed_extent')) or kw['claimed_extent'] not in {'visible_part','partial_visible_part'}:
                    raise ValueError('method, reason, purpose and claimed_extent=visible_part|partial_visible_part required; do not relabel a tiny support/contact patch as a complete part')
                from copy import deepcopy
                derived=derived.copy();derived.setflags(write=False);newid=uuid4().hex
                self.regions[newid]=(f,derived);folder=self.root/newid;folder.mkdir()
                Image.fromarray(f.rgb).save(folder/'raw.png');np.savez_compressed(folder/'masks.npz',masks=derived[None],scores=np.array([1.]))
                box=source['payload'].get('box',[0,0,mask.shape[1],mask.shape[0]])
                (folder/'boxes.json').write_text(__import__('json').dumps(dict(method='derived_region',detections=[dict(xyxy_pixels=box)])))
                payload=dict(method='derived_region',region_id=newid,parent_region_id=uid,parent_record_id=source['id'],
                    box=box,candidate_index=0,sam_candidate_index=source['payload'].get('candidate_index'),source_record_id=source['id'],source_record_ids=[source['id']],
                    derivation_method=kw['derivation_method'],parameters=kw.get('parameters',{}),reason=kw['reason'],purpose=kw['purpose'],
                    claimed_extent=kw['claimed_extent'],cell=deepcopy(self.current_cell),
                    original_area_pixels=int(mask.sum()),area_pixels=int(derived.sum()),retained_fraction=float(derived.sum()/mask.sum()),
                    semantic_identity='unverified',model_version='source-linked-python-v1')
                row=records.append('Measurement',payload,[f.observation_id]);overlay=f.rgb.copy()
                if self.trace:
                    self.trace.write('perception/'+newid+'/derived.json',dict(
                        observation_id=f.observation_id,mask=derived,lineage=payload))
                overlay[derived]=(overlay[derived]*.5+np.array([0,255,0])*.5).astype(np.uint8)
                return dict(region_id=newid,record_id=row['id'],lineage=payload,observation_id=f.observation_id,
                    overlay=dict(image_payload(overlay),region_id=newid),detail=dict(region_detail(f.rgb,overlay,box),region_id=newid))
            if method in {'diagnose','inspect_target'}:
                from embodied_cap_harness.perception.diagnostics import diagnose
                f,mask=self.regions[kw['region_id']]
                diagnostic=diagnose(f,mask,kw['position']) if kw.get('position') is not None else None
                if diagnostic:diagnostic['region_id']=kw['region_id']
                if method=='diagnose':return diagnostic
                rgb=f.rgb.copy();rgb[mask]=(rgb[mask]*.5+np.array([0,255,0])*.5).astype(np.uint8)
                panel=Image.fromarray(rgb);draw=ImageDraw.Draw(panel)
                if kw.get('parent_box'):draw.rectangle(kw['parent_box'],outline='yellow',width=2)
                if diagnostic and diagnostic['inside_image']:
                    x,y=diagnostic['projected_uv'];draw.ellipse((x-4,y-4,x+4,y+4),outline='red',width=2)
                source=next(r for r in records.query('Measurement') if r['payload'].get('method') in {'sam3_box','derived_region'} and r['payload'].get('region_id')==kw['region_id'])
                return dict(region_id=kw['region_id'],record_id=source['id'],candidate_index=source['payload'].get('candidate_index'),
                    observation_id=f.observation_id,diagnostic=diagnostic,parent_box=kw.get('parent_box'),
                    current=f.observation_id in {v.observation_id for v in self.world.latest_observations()},
                    overlay=dict(image_payload(np.asarray(panel)),region_id=kw['region_id']),
                    detail=dict(region_detail(f.rgb,np.asarray(panel),kw.get('parent_box',[0,0,f.depth.shape[1],f.depth.shape[0]])),region_id=kw['region_id']))
            if method=='compare_measurements':
                ids=kw['record_ids'];hypothesis_id=kw['hypothesis_id'];description=kw.get('point_description')
                tolerance=float(kw.get('tolerance_m',.02))
                if not description or not isinstance(ids,list) or len(set(ids))<2 or not 0<tolerance<=.05:
                    raise ValueError('describe the same physical point, cite at least two measurements, tolerance in (0,.05] metres')
                hypotheses=records.query('ObjectHypothesis')
                self._check_ledger_id(kw.get('hypothesis_id'),'hypothesis_id')
                if not any(r['id']==hypothesis_id and r['valid'] for r in hypotheses):raise ValueError('valid hypothesis required')
                measurements={r['id']:r for r in records.query('Measurement') if r['valid']}
                positions=[];sources=[];methods=[]
                for uid in ids:
                    if uid not in measurements:raise ValueError('valid measurement references required')
                    row=measurements[uid];payload=row['payload']
                    point=np.asarray(payload.get('position',payload.get('centroid')),float)
                    if payload.get('frame')!='world' or point.shape!=(3,) or not np.isfinite(point).all():
                        raise ValueError('each measurement must supply a finite world position/centroid')
                    positions.append(point);sources.extend(row['observation_ids']);methods.append(payload.get('method','caller_computation'))
                differences=[dict(record_ids=[ids[i],ids[j]],distance_m=float(np.linalg.norm(positions[i]-positions[j])))
                    for i in range(len(ids)) for j in range(i+1,len(ids))]
                conflicts=[d for d in differences if d['distance_m']>tolerance]
                result=dict(method='geometry_comparison',hypothesis_id=hypothesis_id,point_description=description,
                    source_record_ids=ids,source_methods=methods,positions=[p.tolist() for p in positions],
                    differences=differences,conflicts=conflicts,tolerance_m=tolerance,
                    status='conflict' if conflicts else 'numerically_consistent',
                    warning='same-point correspondence is an Agent hypothesis; consistency does not prove identity; no averaged point generated')
                record=records.append('Measurement',result,sorted(set(sources)))
                return dict(result,record_id=record['id'])
            if method=='assess_geometry':
                from embodied_cap_harness.perception.target_measurements import resolve_measurement
                state=resolve_measurement(self.world,kw['target_ref'])
                if state.get('status')!='localized' or not state.get('interaction_ready'):raise ValueError('current reviewed target required')
                evidence=state['semantic_evidence'];frame,mask=self.regions[evidence['region_id']]
                try:cloud=mask_cloud(frame,mask)
                except ValueError:
                    result=dict(method='contact_geometry_assessment',target_ref=kw['target_ref'],
                        geometry_supported=False,status='unknown',unresolved=['new_local_surface_measurement_required'],
                        contact_confirmed=False,effect_confirmed=False)
                    row=records.append('Measurement',result,[frame.observation_id])
                    self.world.target_measurements[kw['target_ref']].update(contact_geometry_supported=False,
                        usable_for=['observation','coarse_approach'])
                    return dict(result,record_id=row['id'])
                quality=cloud['quality']
                checks=crossview_support(self.world.latest_observations(),state['position'],frame.observation_id)
                axis=np.asarray(kw.get('interaction_axis'),float)
                if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-9:raise ValueError('measured interaction_axis required')
                normal=state.get('normal');alignment=None if normal is None else float(abs(np.dot(normal,axis/np.linalg.norm(axis))))
                failures=[]
                if alignment is None or alignment<np.cos(np.deg2rad(20)):failures.append('normal_axis_mismatch_or_unknown')
                if quality['plane_rms_m']>.005:failures.append('contact_surface_fit_insufficient')
                if quality['valid_depth_fraction']<.8:failures.append('depth_support_insufficient')
                source=next((c for c in checks if c['is_source']),{})
                if source.get('residual_m') is None or abs(source['residual_m'])>.01:failures.append('contact_source_depth_insufficient')
                if np.min(np.linalg.norm(np.asarray(cloud['points'])-np.asarray(state['position']),axis=1))>.005:failures.append('contact_point_surface_support_insufficient')
                if not any(c['independent_view'] and c['classification']=='depth_consistent' for c in checks):failures.append('independent_support_missing')
                result=dict(method='contact_geometry_assessment',target_ref=kw['target_ref'],quality=quality,
                    normal_axis_alignment=alignment,crossview_support=checks,unresolved=failures,
                    geometry_supported=not failures,effect_confirmed=False,contact_confirmed=False,
                    source_record_id=next(r['id'] for r in records.query('Measurement') if r['payload'].get('region_id')==evidence['region_id']))
                row=records.append('Measurement',result,[frame.observation_id])
                self.world.target_measurements[kw['target_ref']].update(contact_geometry_supported=not failures,
                    usable_for=['observation','coarse_approach']+(['contact_planning'] if not failures else []))
                return dict(result,record_id=row['id'])
            if method == 'describe_scene':
                import json
                current=self.world.latest_observations()
                if not current:raise ValueError('current observations unavailable')
                client=getattr(self,'semantic_client',None)
                if client is None:raise ValueError('scene description model unavailable')
                ids=[f.observation_id for f in current]
                version=getattr(self,'semantic_model_version','unspecified')
                key=records.cache_key(ids,{'method':'neutral_scene_description_v1'},version)
                if key in self.cache:
                    prior=self.cache[key]
                    if any(r['record_id'] in records.invalid for r in prior['hypotheses']):
                        raise ValueError('scene description rejected; new evidence required')
                    return prior
                content=[dict(type='text',text='Describe ALL distinct visible objects, appliances, and fixtures across ALL images. '
                    'Do not infer any robot task, select an interaction target, or give an action plan. '
                    'Explicitly distinguish similar objects by mounting location (wall-mounted / above-stove / countertop / under-counter / sink-mounted) '
                    'and visible control hardware (numeric keypad, rotary dials/knobs, vertical/horizontal pull handle, lever handle, spout). '
                    'Return JSON {"objects":[{"label":"...","mounting_location":"...","description":"...","visible_features":[], '
                    '"camera_id":"...","box_normalized_999":[x1,y1,x2,y2],"uncertainties":[]}]}. '
                    'Boxes are optional, normalized to [0,999]; unresolved identity is unknown. '
                    'No task, robot action history or benchmark object information is provided.')]
                for frame in current:
                    content.append(dict(type='text',text=frame.camera_id+' '+frame.observation_id))
                    payload=image_payload(frame.rgb)
                    content.append(dict(type='image_url',image_url=dict(url='data:'+payload['mime']+';base64,'+payload['data'])))
                raw=client([dict(role='user',content=content)])
                answer=json.loads(raw) if isinstance(raw,str) else raw
                objects=answer if isinstance(answer,list) else answer.get('objects') if isinstance(answer,dict) else None
                if not isinstance(objects,list) or any(not isinstance(o,dict) or not isinstance(o.get('label'),str) for o in objects):
                    raise ValueError('scene description requires an objects list with labels; no hypotheses accepted')
                hypotheses=[]
                for index,item in enumerate(objects):
                    frames=[f for f in current if f.camera_id==item.get('camera_id')]
                    sources=[f.observation_id for f in frames] or ids
                    payload=dict(item,name='scene_candidate_'+str(index),origin='neutral_scene_description_v1',
                        model_version=version,identity_status='unverified_model_opinion',geometry_status='not_measured')
                    if item.get('box_normalized_999') is not None and frames:
                        try:payload['coordinate_transform']=image_coordinates(frames[0],item['box_normalized_999'],'normalized_999')
                        except ValueError as error:payload['box_error']=str(error)
                    hypotheses.append(records.append('ObjectHypothesis',payload,sources))
                result=dict(hypotheses=hypotheses,observation_ids=ids,
                    status='unverified_model_opinions',method='neutral_scene_description_v1',model_version=version)
                self.cache[key]=result
                return result
            if method == 'to_pixels':
                return image_coordinates(self.frame(kw['observation_id']),kw['box'],kw['coordinate_space'])
            if method == 'coordinate_view':
                f=self.frame(kw['observation_id']);h,w=f.depth.shape
                image=Image.fromarray(f.rgb).copy();draw=ImageDraw.Draw(image)
                for x in range(0,w,100):
                    draw.line((x,0,x,h-1),fill=(220,220,220),width=1)
                    draw.text((x+2,4),str(x),fill='white',stroke_width=1,stroke_fill='black')
                for y in range(0,h,100):
                    draw.line((0,y,w-1,y),fill=(220,220,220),width=1)
                    draw.text((2,y+15),str(y),fill='white',stroke_width=1,stroke_fill='black')
                return dict(image_payload(image),kind='coordinate_view',observation_id=f.observation_id,camera_id=f.camera_id,
                    image_size=[w,h],original_size=[w,h],original_box=[0,0,w,h],
                    pixel_to_original=[[1,0,0],[0,1,0]],current=f.observation_id in {x.observation_id for x in self.world.latest_observations()},
                    annotation_legend='Artificial pixel grid on a copy. Coordinates refer to original pixels; no resizing. Clean RGB remains available via world.observation.')
            if method == 'bind_target':
                f,mask=self.regions[kw['region_id']]
                if kw['region_id'] not in self.presented_regions:
                    raise fault('region_not_presented','display this region overlay and inspect the returned image in the next Agent turn before semantic binding',
                        requested_region_id=kw['region_id'],active_region_ids=sorted(self.presented_regions),
                        observation_id=f.observation_id,recovery='Redisplay the requested region and clean parent context; binding in the same new-display cell is not visual review.')
                if f.observation_id not in {v.observation_id for v in self.world.latest_observations()}:
                    raise fault('region_stale_or_rejected','historical region requires reobservation',region_id=kw['region_id'],region_observation_id=f.observation_id,current_observation_ids=[v.observation_id for v in self.world.latest_observations()])
                hypotheses=records.query('ObjectHypothesis')
                hypothesis=next((r for r in hypotheses if type(kw.get('hypothesis_id')) is int and r['id']==kw['hypothesis_id']),None)
                if hypothesis is None:
                    raise fault('hypothesis_missing','current supported object hypothesis required',hypothesis_id=kw['hypothesis_id'])
                if not hypothesis['valid']:
                    raise fault('hypothesis_invalidated','current supported object hypothesis required',hypothesis_id=hypothesis['id'],invalid_reason=hypothesis.get('invalid_reason'))
                if f.observation_id not in hypothesis['observation_ids']:
                    raise fault('hypothesis_source_mismatch','current supported object hypothesis required',hypothesis_id=hypothesis['id'],
                        hypothesis_observation_ids=hypothesis['observation_ids'],region_observation_id=f.observation_id,
                        current_observation_ids=[v.observation_id for v in self.world.latest_observations()],
                        recovery='Inspect new clean parent/part images. Reject wrong candidate, or revise hypothesis with actual new evidence using supersedes; update plan.bind_roles. Do not merely relabel old evidence.')
                contract={}
                if getattr(self.api,'require_stage_contract',False):
                    from .stage_contract import binding_contract
                    contract=binding_contract(records,kw.get('subgoal_id'),hypothesis,kw.get('part_role'))
                    review=kw.get('review',{})
                    if any(not review.get(k) for k in ('identity_evidence','part_relationship','alternatives')) or 'remaining_uncertainties' not in review:
                        raise ValueError('review needs identity_evidence, part_relationship, alternatives and remaining_uncertainties; numerical consistency is not identity evidence')
                    alt_text=str(review.get('alternatives','')).strip().lower()
                    if alt_text in {'none','n/a','na','nothing','no','no alternatives'}:
                        raise fault('alternatives_missing','review.alternatives must cite actual visible competing objects/regions and why they were excluded',
                            alternatives=review.get('alternatives'))
                    if getattr(self,'require_scene_inventory',False) and getattr(self,'semantic_client',None) is not None and not any(
                            r['payload'].get('origin')=='neutral_scene_description_v1' for r in hypotheses):
                        raise fault('scene_inventory_missing',
                            'Call perception.describe_scene() first to obtain a task-free inventory of visible objects/fixtures before binding a target',
                            recovery='Call perception.describe_scene(), compare plausible competing parent objects on clean RGB crops, then bind_target with concrete review.alternatives.')
                unresolved=[r['id'] for r in records.query('Measurement') if r['valid']
                    and r['payload'].get('method')=='geometry_comparison'
                    and r['payload'].get('hypothesis_id')==hypothesis['id'] and r['payload'].get('status')=='conflict']
                if unresolved:raise ValueError('unresolved geometric conflict records '+str(unresolved)+'; inspect sources and remeasure, do not silently average')
                review=kw['review']
                if (review.get('verdict')!='accepted' or not review.get('evidence') or
                    any(review.get(k) is not True for k in ('object_matches_task','part_belongs_to_object','mask_matches_part'))):
                    raise ValueError('explicit object, part and displayed mask assessment required')
                region_record=next((r for r in records.query('Measurement') if r['payload'].get('region_id')==kw['region_id']),None)
                if region_record is None or not region_record['valid']:
                    raise fault('region_stale_or_rejected','rejected or stale region cannot be bound',region_id=kw['region_id'],source_record_id=region_record['id'] if region_record else None,invalid_reason=region_record.get('invalid_reason') if region_record else None)
                from embodied_cap_harness.perception.target_measurements import measure_mask,resolve_measurement
                geometry_id=kw.get('geometry_record_id')
                geometry=self._validated_geometry(geometry_id) if geometry_id is not None else None
                position=np.asarray(kw.get('position',geometry['position'] if geometry else None),float)
                if position.shape!=(3,) or not np.isfinite(position).all():
                    raise ValueError('explicit computed interaction position required; mask center is not automatically a contact point')
                if geometry and np.linalg.norm(position-np.asarray(geometry['position']))>.001:
                    raise ValueError('chosen point disagrees with referenced geometric measurement')
                if not mask.any():raise ValueError('nonempty source mask required')
                try:cloud=mask_cloud(f,mask)
                except ValueError:
                    if geometry is None:raise
                    cloud=dict(points=[],quality=dict(area_pixels=int(mask.sum()),valid_depth_fraction=0.,
                        self_overlap_fraction=float((mask&f.self_mask).sum()/mask.sum()),
                        uncertain_fraction=float((mask&f.uncertain_mask).sum()/mask.sum())))
                if self.trace:
                    artifact='geometry/'+uuid4().hex+'.json'
                    self.trace.write(artifact,dict(observation_id=f.observation_id,region_id=kw['region_id'],
                        position=position,cloud=cloud,geometry_record_id=geometry_id))
                    self.trace.event('geometry_computed',region_id=kw['region_id'],artifact=artifact)
                if cloud['quality']['self_overlap_fraction']>.05:
                    raise ValueError('SAM region is contaminated by robot pixels ('+
                        format(cloud['quality']['self_overlap_fraction'],'.1%')+
                        '); repeated crops or box tweaks cannot remove robot self-occlusion. '
                        'Use world.check_arm_path / world.check_base_path to plan a short occlusion-clearing move '
                        '(or inspect another unoccluded view), then api.observe() and resegment before binding.')
                projection=f.world_to_pixel@np.r_[position,1.]
                if projection[2]<=0:raise ValueError('interaction position behind source camera')
                u,v=np.rint(projection[:2]/projection[2]).astype(int);height,width=mask.shape
                from embodied_cap_harness.perception.diagnostics import diagnose,EvidenceDiagnostic
                diagnostic=diagnose(f,mask,position)
                diagnostic['region_id']=kw['region_id']
                nearest=float(np.min(np.linalg.norm(np.asarray(cloud['points'])-position,axis=1))) if cloud['points'] else None
                diagnostic['nearest_clean_point_dist_m']=nearest
                if diagnostic['failure_code']:raise EvidenceDiagnostic(diagnostic)
                if nearest is not None and nearest>.015:
                    raise EvidenceDiagnostic(dict(diagnostic,failure_code='masked_surface_depth_unsupported',
                        message='interaction position lacks masked surface depth support'))
                # A point in front of a measured surface is inconsistent, not
                # merely occluded. Also reject tiny far-view masks with zero
                # independent multi-view depth confirmation. Do both before creating any target record.
                current_views=self.world.latest_observations()
                crossview=crossview_support(current_views,position,source_observation_id=f.observation_id)
                for check in crossview:
                    if check['classification']=='depth_conflict_point_in_free_space':
                        raise ValueError('interaction point conflicts with current camera depth: '+check['camera_id'])
                other_checks=[c for c in crossview if not c['is_source']]
                source_check=next((c for c in crossview if c['is_source']),None)
                source_depth=source_check['expected_depth_m'] if source_check else cloud['quality'].get('median_depth_m',float('inf'))
                if (other_checks and cloud['quality']['area_pixels']<400 and source_depth>1.2 and
                    not any(c['classification']=='depth_consistent' and c['independent_view'] for c in other_checks) and
                    not (geometry and geometry['method']=='triangulation')):
                    raise ValueError('small far-view mask lacks independent multi-view or close-range depth support '+
                        f"(area={cloud['quality']['area_pixels']}px, depth={source_depth:.2f}m); "+
                        'move closer (e.g. eye_in_hand view) or confirm from another unoccluded view before binding')
                if geometry and geometry['method']=='ray_plane' and not any(c['independent_view'] and c['classification']=='depth_consistent' for c in crossview):
                    raise ValueError('conditional plane intersection requires independent surface support')
                if geometry:
                    from embodied_cap_harness.perception.target_measurements import register_geometric_target
                    measured=register_geometric_target(self.world,f,geometry,geometry_id,str(hypothesis['payload']))
                    cloud['quality']['alternative_geometry']=geometry['quality']
                else:measured=measure_mask(self.world,f,mask,str(hypothesis['payload']))
                if measured is None:raise ValueError('insufficient depth')
                self.world.target_measurements[measured['target_ref']]['position']=position.tolist()
                semantic_evidence=dict(
                    source='workbench_mask_review',observation_id=f.observation_id,
                    goal_id='hypothesis-'+str(hypothesis['id']),goal_revision=0,review=review,
                    hypothesis_id=hypothesis['id'],region_id=kw['region_id'])
                if geometry_id is not None:semantic_evidence['geometry_record_id']=geometry_id
                target_ref=measured['target_ref']
                previous_ref=kw.get('previous_target_ref')
                if previous_ref:
                    previous=self.world.target_measurements.get(previous_ref)
                    previous_evidence=(previous or {}).get('semantic_evidence',{})
                    lineage={hypothesis['id']}
                    ancestor=hypothesis.get('supersedes')
                    while ancestor is not None:
                        row=records.rows[ancestor]
                        if ancestor in records.invalid:raise ValueError('rejected identity cannot be used for continuity')
                        lineage.add(ancestor);ancestor=row.get('supersedes')
                    if (previous is None or review.get('same_instance_as_previous') is not True or
                        previous_evidence.get('source')!='workbench_mask_review' or
                        previous_evidence.get('hypothesis_id') not in lineage):
                        raise ValueError('continuity requires explicit same-instance review and hypothesis revision lineage')
                    part_id=previous.get('association',{}).get('part_id')
                    part_state=self.world.resolve_part(part_id) if part_id is not None else {}
                    old_normal=previous.get('normal')
                    fresh=self.world.target_measurements[target_ref]
                    if (part_state.get('verdict')!='supported' or
                        np.linalg.norm(np.asarray(previous['position'])-position)>.025 or
                        old_normal is None or fresh.get('normal') is None or
                        np.dot(old_normal,fresh['normal'])<np.cos(np.deg2rad(20))):
                        raise ValueError('continuity geometry unsupported; bind a new target and establish a new approach')
                    # Stable target identity, new immutable measurement version.
                    # Existing controller handles keep the same ref and retain
                    # their approach only while normal/path checks still hold.
                    part=part_state['part']
                    fresh['association']=dict(previous['association'],
                        measurement_offset=(position-np.asarray(part.position)).tolist(),
                        binding_normal=list(part.normal))
                    fresh['previous_measurement_id']=previous.get('measurement_id',previous_ref)
                    fresh['target_ref']=previous_ref
                    self.world.target_measurements[previous_ref]=fresh
                    self.world.target_measurements.pop(target_ref)
                    target_ref=previous_ref
                    semantic_evidence['identity_lineage']=sorted(lineage)
                self.world.target_measurements[target_ref]['semantic_evidence']=semantic_evidence
                self.world.target_measurements[target_ref]['semantic_evidence'].update(contract)
                self.world.target_measurements[target_ref].update(usable_for=['observation','coarse_approach'],
                    contact_geometry_supported=False,localization_quality=cloud['quality'],crossview_support=crossview,
                    identity_status='agent_reviewed_hypothesis',part_status='agent_reviewed_hypothesis')
                current=resolve_measurement(self.world,target_ref)
                if current.get('status')!='localized' or not current.get('interaction_ready'):
                    raise fault('binding_not_current_or_qualified',
                        'measurement does not qualify for current coarse localization; no target published',
                        status=current.get('status'),measurement_reason=current.get('reason'),
                        currentness_diagnostic=current.get('currentness_diagnostic'),
                        uncertainty_m=current.get('uncertainty_m'),
                        max_uncertainty_m=current.get('max_uncertainty_m',.02),
                        observation_id=f.observation_id,region_id=kw['region_id'],
                        recovery='inspect quality and current clean views; improve support or reobserve, then revise evidence; do not replay unchanged binding')
                binding=records.append('Measurement',dict(method='reviewed_target_binding',target_ref=target_ref,
                    region_id=kw['region_id'],source_record_id=region_record['id'],
                    source_record_ids=[region_record['id']]+([geometry_id] if geometry_id is not None else []),
                    measurement_id=current.get('measurement_id'),position=current.get('position'),
                    normal=current.get('normal'),**dict(contract,hypothesis_id=hypothesis['id']),
                    target_snapshot={k:current.get(k) for k in ('position','normal','observation_id','status','usable_for','uncertainty_m','semantic_evidence','geometry_method')},
                    previous_target_ref=previous_ref,interaction_ready=current.get('interaction_ready',False)),
                    [f.observation_id])
                return dict(current,record_id=binding['id'],crossview_support=crossview)
            if method == 'crop':
                f = self.frame(kw['observation_id'])
                coordinates=image_coordinates(f,kw['box'],kw.get('coordinate_space','original_pixels'))
                box = np.asarray(coordinates['box'], float)
                h, w = f.depth.shape
                if box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
                    raise ValueError('crop uses pixel xyxy inside original image')
                bounds=[round(float(x)) for x in box]
                if bounds[0]>=bounds[2] or bounds[1]>=bounds[3]:raise ValueError('crop must contain at least one source pixel')
                scale=float(kw.get('scale',1))
                if not np.isfinite(scale) or not 1<=scale<=4:raise ValueError('crop scale must be in [1,4]')
                image=Image.fromarray(f.rgb).crop(bounds)
                source_width,source_height=image.size
                if scale!=1:image=image.resize((round(source_width*scale),round(source_height*scale)),Image.Resampling.NEAREST)
                sx,sy=image.width/source_width,image.height/source_height
                signature=(f.observation_id,tuple(bounds),scale)
                self.crop_queries[signature]=self.crop_queries.get(signature,0)+1
                return dict(image_payload(image),kind='crop',observation_id=f.observation_id,camera_id=f.camera_id,
                    original_box=bounds,original_size=[w,h],image_size=list(image.size),
                    query_count=self.crop_queries[signature],new_physical_observation=False,
                    repeated_identical_crop=self.crop_queries[signature]>1,
                    evidence_note='same source pixels; zooming or redisplaying cannot reveal occluded surfaces',
                    pixel_to_original=[[1/sx,0,bounds[0]+.5/sx-.5],[0,1/sy,bounds[1]+.5/sy-.5]])
            if method == 'segment':
                f = self.frame(kw['observation_id'])
                coordinates=image_coordinates(f,kw['box'],kw.get('coordinate_space','original_pixels'))
                box = np.asarray(coordinates['box'], float)
                h, w = f.depth.shape
                if box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
                    raise ValueError('segment uses pixel xyxy inside original image')
                # This SAM adapter consumes only the geometric box; label is
                # metadata and must not bypass a rejected-mask cache entry.
                batch_key = records.cache_key([f.observation_id], {'box':box.tolist()}, 'sam3_box_v1')
                from embodied_cap_harness.runtime.gpu_client import call
                import json
                if batch_key not in self.sam_batches:
                    folder = self.root / uuid4().hex
                    folder.mkdir()
                    Image.fromarray(f.rgb).save(folder/'raw.png')
                    source, output = folder/'boxes.json', folder/'masks.npz'
                    source.write_text(json.dumps(dict(image=str((folder/'raw.png').resolve()),
                        detections=[dict(label=kw.get('label','candidate'), xyxy_pixels=box.tolist())])), encoding='utf8')
                    call('semantic', {}, kind='sam', output=str(output.resolve()),
                         argv=['sam3_box_infer.py', str(source.resolve()), str(output.resolve())])
                    with np.load(output) as batch:
                        self.sam_batches[batch_key]=(batch['masks'].copy(),batch['scores'].copy())
                    if self.trace:
                        self.trace.write('perception/'+batch_key+'/sam_batch.json',dict(
                            observation_id=f.observation_id,box=box,masks=self.sam_batches[batch_key][0],
                            scores=self.sam_batches[batch_key][1],model='sam3_instance_box_v2'))
                masks,scores=self.sam_batches[batch_key]
                if not len(masks):raise ValueError('SAM produced no region')
                index=kw.get('candidate_index')
                if index is None:index=int(np.argmax(scores))
                if type(index) is not int or not 0<=index<len(masks):raise ValueError('candidate_index outside SAM candidate pool')
                key=records.cache_key([f.observation_id],{'box':box.tolist(),'candidate_index':index},'sam3_instance_box_v2')
                self.segment_queries[key]=self.segment_queries.get(key,0)+1
                if key in self.cache:
                    row=self.cache[key]
                    if row['record_id'] in records.invalid:raise ValueError('candidate rejected; provide new evidence or changed prompt')
                    return dict(row,query_evidence=dict(new_observation=False,new_inference=False,
                        repeated_query_count=self.segment_queries[key]-1,
                        recovery='Cached result is not new evidence. Compare other candidates, inspect clean context, or obtain a checked physical viewpoint if identity remains unclear.'))
                mask = np.asarray(masks[index], bool).squeeze()
                if mask.shape != f.depth.shape:
                    raise ValueError('SAM mask dimensions mismatch')
                uid = uuid4().hex
                self.regions[uid] = (f, mask)
                overlay = f.rgb.copy()
                overlay[mask] = (overlay[mask]*.5 + np.array([0,255,0])*.5).astype(np.uint8)
                record = records.append('Measurement', dict(method='sam3_box', box=box.tolist(),
                    sam_batch_key=batch_key,
                    candidate_index=index,candidate_count=len(masks),score=float(scores[index]),
                    coordinate_transform=coordinates,region_id=uid, semantic_identity='unverified', model_version='sam3_instance_box_v2',
                    prompt_mode='instance_box_xyxy_pixels',checkpoint_name='sam3.pt'), [f.observation_id])
                my,mx=np.where(mask)
                mask_bbox=[int(mx.min()),int(my.min()),int(mx.max()),int(my.max())] if len(mx) else None
                bbox_area=((mask_bbox[2]-mask_bbox[0]+1)*(mask_bbox[3]-mask_bbox[1]+1)) if mask_bbox else 0
                bbox_fill_ratio=round(float(mask.sum())/max(1,bbox_area),4) if mask_bbox else 0.0
                connected_components=_mask_connected_components(mask)
                clipped_edges=[]
                if mask_bbox is not None:
                    bx1,by1,bx2,by2=box.tolist()
                    if bx1>1 and mask_bbox[0]<=bx1+1:clipped_edges.append('left')
                    if bx2<w-2 and mask_bbox[2]>=bx2-1:clipped_edges.append('right')
                    if by1>1 and mask_bbox[1]<=by1+1:clipped_edges.append('top')
                    if by2<h-2 and mask_bbox[3]>=by2-1:clipped_edges.append('bottom')
                result = dict(region_id=uid, record_id=record['id'], overlay=dict(image_payload(overlay),region_id=uid),
                              detail=dict(region_detail(f.rgb,overlay,box),region_id=uid,observation_id=f.observation_id),
                              mask_quality=dict(area_pixels=int(mask.sum()),
                                  mask_bbox_pixels=mask_bbox,
                                  mask_bbox_convention='inclusive integer pixel centers',
                                  bbox_fill_ratio=bbox_fill_ratio,
                                  connected_components=connected_components,
                                  touches_prompt_box_edges=clipped_edges,
                                  self_overlap_fraction=float((mask&f.self_mask).sum()/max(1,mask.sum())),
                                  uncertain_fraction=float((mask&f.uncertain_mask).sum()/max(1,mask.sum())),
                                  touches_image_edge=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())),
                              observation_id=f.observation_id, identity_verified=False)
                result['coordinate_transform']=coordinates
                result.update(candidate_index=index,candidate_count=len(masks),scores=np.asarray(scores).tolist())
                result['selection_method']='explicit_index' if 'candidate_index' in kw else 'highest_sam_score_default_not_semantic_verification'
                if len(masks)>1:
                    result['candidate_gallery'],result['candidate_summaries']=candidate_comparison(f,masks,scores,box)
                self.cache[key] = result
                return result
            if method == 'measure':
                f, mask = self.regions[kw['region_id']]
                result = mask_cloud(f, mask)
                source=next((r for r in records.query('Measurement') if r['payload'].get('method') in {'sam3_box','derived_region'}
                    and r['payload'].get('region_id')==kw['region_id']),None)
                if source is None or not source['valid']:raise ValueError('region source is missing or rejected')
                result['quality']['crossview_support']=crossview_support(
                    self.world.latest_observations(),result['centroid'],source_observation_id=f.observation_id)
                result.update(region_id=kw['region_id'],source_record_id=source['id'])
            elif method == 'intersect_plane':
                result = self._plane_geometry(self.frame(kw.pop('observation_id')), **kw)
            elif method == 'triangulate':
                result = triangulate([self.frame(uid) for uid in kw.pop('observation_ids')], **kw)
            else:
                raise ValueError('unknown perception method')
            record = records.append('Measurement', result, result['observation_ids'])
            return dict(result, record_id=record['id'])
        raise ValueError('unknown workbench method')
