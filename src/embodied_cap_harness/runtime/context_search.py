"""Dispatch the contextual visible / directed-observation / exploration loop."""
from copy import deepcopy
import json
from embodied_cap_harness.contracts.search_decision import validate_decision,bundle_key,recognition_key,OBSERVATION_OPS


class ContextSearch:
    def _context_state(self):
        progress=self._search_progress()
        return progress.node(self.active_node_id) if progress else None

    def search_feedback(self,node_id):
        """Parent-only: retrieve masks for the next planner request, not the policy SDK."""
        from embodied_cap_harness.perception.task_grounding import feedback_images
        result=self.search_session.progress.node(node_id).get('last_result') or {}
        images=feedback_images(result)
        goal=self.search_session.progress.node(node_id).get('current_goal') or {}
        fresh=(set(result.get('observation_ids',[]))=={f.observation_id for f in self.world.snapshot().current}
               and result.get('goal_id')==goal.get('id') and result.get('goal_revision')==goal.get('revision'))
        if not fresh:
            for _,label in images:label['kind']='HISTORICAL_GROUNDING'
        self._shown_candidates={label['candidate_id'] for _,label in images if label['kind']=='GROUNDING_FEEDBACK'}
        return images

    def apply_search_decision(self,decision):
        p=self._search_progress(); s=p.node(self.active_node_id)
        frames=tuple(self.world.snapshot().current); ids=[f.observation_id for f in frames]
        history=[e['observation_id'] for e in self.search_session.select(self.active_node_id)]
        d=validate_decision(decision,ids,previous=s['current_goal'],historical_ids=history,
                            candidates=getattr(self,'_shown_candidates',set()))
        d['owner_node_id']=self.active_node_id
        old=s['current_goal']; candidate=s.get('last_result') or {}
        review=d.get('mask_review')
        if review:
            if (candidate.get('candidate_id')!=review['candidate_id'] or
                candidate.get('goal_id')!=d['current_goal']['id'] or
                candidate.get('goal_revision')!=d['current_goal']['revision'] or
                set(candidate.get('observation_ids',[]))!=set(ids)):
                raise ValueError('mask feedback is stale or belongs to a different goal version')
            if review['verdict']=='accepted' and not any(
                v['observation_id']==review.get('observation_id') and
                any(m['mask_index']==review.get('mask_index') for m in v['measurements']) for v in candidate['views']):
                raise ValueError('accepted review must select an actual displayed mask and observation')
        if old and old!=d['current_goal']:
            for record in self.world.target_measurements.values():
                semantic=record.get('semantic_evidence',{})
                if semantic.get('goal_id')==old['id'] and semantic.get('goal_node_id')==self.active_node_id:
                    semantic['revoked']=True
        p.apply_decision(self.active_node_id,d)
        self._decision_motion_attempted=False
        self.context_search_enabled=True
        review=d.get('mask_review')
        if review:
            if review['verdict']=='accepted':
                self._accept_mask(candidate,review,d['current_goal'])
            else:
                s['last_result']=dict(candidate,status='ambiguous',interaction_ready=False,
                                      reason='contextual_mask_'+review['verdict'],visual_reason=review['evidence'])
        return d

    def _accept_mask(self,candidate,review,goal):
        from embodied_cap_harness.perception.target_measurements import resolve_measurement
        view=next((v for v in candidate['views'] if v['observation_id']==review.get('observation_id')),None)
        measurement=next((m for m in (view or {}).get('measurements',[])
                          if m['mask_index']==review.get('mask_index')),None)
        if measurement is None:
            raise ValueError('accepted review must select an actual displayed mask and observation')
        ref=measurement['candidate_ref']
        record=self.world.target_measurements[ref]
        from embodied_cap_harness.perception.task_grounding import cross_view_support
        valid,checks=cross_view_support(self.world,candidate,record['position'])
        record.update(cross_view_valid=valid,cross_view_checks=checks)
        record['semantic_evidence']=dict(source='contextual_mask_review',goal_id=goal['id'],
            goal_node_id=self.active_node_id,
            goal_revision=goal['revision'],current_goal=deepcopy(goal),review=deepcopy(review),
            observation_id=view['observation_id'],candidate_id=candidate['candidate_id'])
        current=resolve_measurement(self.world,ref)
        # Never convert semantic acknowledgement into a geometry success.
        result=dict(candidate,status=current['status'],reason=current.get('reason',''),
                    interaction_ready=bool(current.get('interaction_ready')),measurement=current,cross_view_checks=checks)
        if result['interaction_ready']:
            result.update(target_ref=ref,observation_id=view['observation_id'],camera_id=view['camera_id'])
        self._context_state()['last_result']=result
        self._record_context_result(result)

    def _context_bundle(self,goal_id,goal_revision,observation_ids):
        s=self._context_state(); d=(s or {}).get('decision')
        if not d:
            raise ValueError('contextual_search_decision_required')
        goal=d['current_goal']
        if goal_id!=goal['id'] or goal_revision!=goal['revision']:
            raise ValueError('goal_version_not_current')
        frames=tuple(self.world.snapshot().current); ids=[f.observation_id for f in frames]
        if (not isinstance(observation_ids,list) or len(observation_ids)!=len(set(observation_ids))
            or set(observation_ids)!=set(ids) or set(d['evaluated_observation_ids'])!=set(ids)):
            raise ValueError('complete_current_bundle_and_new_contextual_decision_required')
        if d['situation']!='visible' or d.get('observation_need'):
            raise ValueError('invisible_branch_cannot_localize')
        return s,deepcopy(d),frames,recognition_key(d)

    def _record_context_result(self,result):
        s=self._context_state()
        s['last_result']=dict(result)
        candidate_id=result.get('candidate_id')
        if candidate_id:
            s['candidates'][candidate_id]=dict(result)
            while len(s['candidates'])>4:s['candidates'].pop(next(iter(s['candidates'])))
        ids=result.get('observation_ids',[])
        frame=next((f for f in self.world.snapshot().current if f.observation_id in ids),None)
        self.search_session.progress.outcome(self.active_node_id,s['current_goal']['object'],
            frame.observation_id if frame else None,frame.camera_id if frame else None,
            frame.step if frame else None,result,current=frame is not None)
        if result['status']=='candidate':s['phase']='review_masks'
        self.search_history.append(dict(outcome=result['status'],reason=result.get('reason',''),
            observation_ids=result.get('observation_ids',[]),goal_id=result.get('goal_id'),
            goal_revision=result.get('goal_revision'),candidate_id=result.get('candidate_id')))
        if getattr(self,'record_target',None):
            self.record_target(dict(query=s['current_goal']['object']+' / '+s['current_goal']['part'],result=result))

    def resolve_target(self,goal_id=None,goal_revision=None,observation_ids=None,**legacy):
        if not getattr(self,'context_search_enabled',False):
            return self._legacy_resolve_target(goal_id,**legacy)
        from embodied_cap_harness.runtime.harness import TargetResolution
        try:
            s,d,frames,key=self._context_bundle(goal_id,goal_revision,observation_ids)
        except (ValueError,TypeError) as error:
            return TargetResolution(status='invalid_input',reason=str(error),interaction_ready=False)
        last=s.get('last_result') or {}
        if last.get('target_ref') and self.target_state(last['target_ref']).get('interaction_ready'):
            return TargetResolution(last)
        if last.get('bundle_key')==key or last.get('bundle_key')==list(key):
            return TargetResolution(last)
        # A synchronous call consumes an existing asynchronous job, never duplicates SAM.
        rid=getattr(self.target_requests,'keys',{}).get(key)
        if rid:
            return self.target_result(rid,timeout=60)
        p=self.search_session.progress
        if self.target_budget<=0 or not p.charge(self.active_node_id,goal_id,str(key),goal_revision):
            return TargetResolution(status='budget_exhausted',reason='search_recognition_budget_exhausted')
        self.target_budget-=1
        from embodied_cap_harness.perception.task_grounding import ground_task_target
        result=ground_task_target(self.world,decision=d,frames=frames)
        self._record_context_result(result)
        return TargetResolution(result)

    def request_target(self,goal_id=None,goal_revision=None,observation_ids=None,**legacy):
        if not getattr(self,'context_search_enabled',False):
            observation_id=legacy.pop('observation_id',goal_revision)
            return self._legacy_request_target(goal_id,observation_id,**legacy)
        from embodied_cap_harness.runtime.harness import TargetResolution
        try:
            s,d,frames,key=self._context_bundle(goal_id,goal_revision,observation_ids)
        except (ValueError,TypeError) as error:
            return TargetResolution(status='invalid_input',reason=str(error),interaction_ready=False)
        if key not in self.target_requests.keys:
            p=self.search_session.progress
            if self.target_budget<=0 or not p.charge(self.active_node_id,goal_id,str(key),goal_revision):
                return TargetResolution(status='budget_exhausted',reason='search_recognition_budget_exhausted')
            self.target_budget-=1
        from embodied_cap_harness.perception.task_grounding import ground_task_target
        rid=self.target_requests.submit_job(key,lambda:ground_task_target(self.world,decision=d,frames=frames))
        if not hasattr(self,'_context_requests'):self._context_requests={}
        self._context_requests[rid]=(self.active_node_id,key)
        s['pending_request_id']=rid
        return TargetResolution(status='pending',ok=True,accepted=True,request_id=rid,goal_id=goal_id,goal_revision=goal_revision)

    def target_result(self,request_id,timeout=0):
        rid=request_id.get('request_id') if isinstance(request_id,dict) else request_id
        metadata=getattr(self,'_context_requests',{}).get(rid)
        if metadata is None:
            return self._legacy_target_result(rid,timeout)
        from embodied_cap_harness.runtime.harness import TargetResolution
        node,key=metadata; s=self._context_state()
        current_goal=(s or {}).get('current_goal')
        ids=[f.observation_id for f in self.world.snapshot().current]
        if (node!=self.active_node_id or not current_goal or bundle_key(current_goal,ids)!=key[:3]
            or recognition_key(s['decision'])!=key):
            return TargetResolution(status='stale_evidence',reason='request_goal_or_observation_bundle_changed',interaction_ready=False)
        result=self.target_requests.result(rid,timeout)
        if result['status']!='pending':
            s['pending_request_id']=None
            if rid not in self._logged_requests:
                self._logged_requests.add(rid); self._record_context_result(result)
        return TargetResolution(result)

    def find_target(self,query=None,*,goal_id=None,goal_revision=None):
        if not getattr(self,'context_search_enabled',False):
            return self._legacy_find_target(query)
        from embodied_cap_harness.runtime.harness import TargetResolution
        s=self._context_state()
        if not s:
            return TargetResolution(status='not_found',reason='no_active_search_goal')
        goal=s.get('current_goal') or {}
        if (goal_id is not None and goal_id!=goal.get('id')) or (goal_revision is not None and goal_revision!=goal.get('revision')):
            return TargetResolution(status='invalid_input',reason='goal_version_not_current')
        last=s.get('last_result') or {}; ref=last.get('target_ref')
        current=self.target_state(ref) if ref else {}
        if current.get('interaction_ready') and current['status']=='localized':
            return TargetResolution(last)
        return TargetResolution(status='not_found',reason='no_current_accepted_target',interaction_ready=False)

    def context_motion_allowed(self,operation,arguments):
        s=self._context_state(); d=(s or {}).get('decision')
        if not d:
            return False,'contextual_search_decision_required'
        ids={f.observation_id for f in self.world.snapshot().current}
        if s['required_after_step'] is not None or ids!=set(d['evaluated_observation_ids']):
            return False,'search_decision_required_after_observation'
        if d['situation']=='visible' and not d.get('observation_need'):
            return False,'visible_branch_must_localize_before_motion'
        if getattr(self,'_decision_motion_attempted',False):
            return False,'one_observation_attempt_per_contextual_decision'
        if s['observation_attempts']>=self.search_session.progress.motion_limit or s['exhausted']:
            s.update(exhausted=True,phase='blocked')
            return False,'search_session_budget_exhausted'
        action=d['observation_need']['action']
        if operation!=action['operation'] or json.dumps(arguments,sort_keys=True)!=json.dumps(action['arguments'],sort_keys=True):
            return False,'observation_motion_does_not_match_contextual_decision'
        self._decision_motion_attempted=True
        s['observation_attempts']+=1
        return True,''

    def advance_search(self,outcome):
        if getattr(self,'active_node_type',None) not in {'locate','recover'}:
            return outcome
        if not getattr(self,'context_search_enabled',False):
            return self._legacy_advance_search(outcome)
        if outcome.get('status')=='abort':return outcome
        s=self._context_state(); p=self.search_session.progress
        last=s.get('last_result') or {}; ref=last.get('target_ref')
        current=self.target_state(ref) if ref else {}
        if current.get('status')=='localized' and current.get('interaction_ready'):
            return dict(status='done',reason_code='target_localized',reason='Contextual mask review and current geometry supported.',
                        outputs={'target_ref':ref},evidence_ids=last.get('observation_ids',[]),search_progress=p.readout(self.active_node_id))
        p.finish_policy(self.active_node_id)
        if s['exhausted']:
            return dict(status='blocked',reason_code='search_session_budget_exhausted',reason='Persistent search budget exhausted.',outputs={})
        if last.get('status')=='backend_error':
            return dict(status='blocked',reason_code='backend_error',reason=last.get('reason','SAM unavailable'),outputs={})
        code=('search_observation_complete' if getattr(self,'_decision_motion_attempted',False) else
              'search_mask_feedback' if last.get('candidate_id') else 'search_decision_required')
        if code=='search_observation_complete' and getattr(self,'ctx',None):
            # Capture every current camera as history. Current images are also always shown next round.
            for frame in tuple(self.world.snapshot().current):
                self.capture_view(frame.camera_id,note='Observation outcome; re-evaluate all views with context.')
        return dict(status='needs_planning',reason_code=code,reason='Return new observations/masks and actual receipts to the contextual planner.',
            outputs={},evidence_ids=[],search_progress=p.readout(self.active_node_id))
