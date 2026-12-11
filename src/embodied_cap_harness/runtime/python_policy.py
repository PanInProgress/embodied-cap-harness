"""Direct model-written Python policies with bounded interpreter execution.

This is an API restriction for trusted experiment code, not an OS sandbox.
"""
import ast
import sys
import time
import os

OPS = {'move_arm','set_eef_orientation','set_gripper','move_base','move_torso',
       'compliant_contact','reobserve','observe_path','verify_effect','check_success'}


def validate(source, candidates=None, paths=None):
    if not isinstance(source, str) or len(source) > 20000:
        raise ValueError('policy_python must be a Python string under 20000 characters')
    tree = ast.parse(source)
    assignments = {}
    for item in ast.walk(tree):
        if isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    assignments.setdefault(target.id, []).append(item.value)
    def literal(value):
        if isinstance(value, ast.Constant):
            return value.value
        if isinstance(value, ast.Name) and len(assignments.get(value.id, [])) == 1:
            assigned = assignments[value.id][0]
            if isinstance(assigned, ast.Constant):
                return assigned.value
        return None
    forbidden = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.With,
                 ast.AsyncFunctionDef, ast.Global, ast.Nonlocal)
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
            if isinstance(node.func.value,ast.Name) and node.func.value.id=='api':
                name=node.func.attr
                if name not in (OPS - {'reobserve','observe_path'}) | {'observe','capture_view','search_state','find_target','resolve_target','node_output','node_inputs','request_target','target_result','wait_target','target_state','verify_recovery'}:
                    raise ValueError('unknown API method: '+name)
                for keyword in node.keywords:
                    if name == 'verify_effect' and keyword.arg != 'kind':
                        raise ValueError('verify_effect accepts only kind')
                    if name=='verify_effect' and keyword.arg=='kind':
                        effect=literal(keyword.value)
                        if effect is not None and effect not in {'contact','follow','release','drawer_motion'}:
                            raise ValueError('unsupported effect kind; preapproach is verified by a successful move_arm receipt')
                    if keyword.arg in {'candidate_id', 'path_id'}:
                        raise ValueError('Use a resolved part_id. Temporary motion plans are internal.')
                    catalog = candidates if keyword.arg == 'candidate_id' else paths if keyword.arg == 'path_id' else None
                    value = literal(keyword.value)
                    if catalog is not None and value is not None and value not in catalog:
                        raise ValueError(f'unknown {keyword.arg}: {value!r}; available={sorted(catalog)}; return replan when no supported recovery exists, never invent IDs')
                if name=='compliant_contact':
                    for keyword in node.keywords:
                        if keyword.arg=='distance' and isinstance(keyword.value,ast.Constant):
                            value=keyword.value.value
                            if type(value) not in (int,float) or not 0<value<=.20:
                                raise ValueError('contact distance must be in (0, .20] metres; use bounded verified increments')
        if isinstance(node, forbidden):
            raise ValueError('unsupported Python statement')
        if isinstance(node, ast.Name) and node.id != '_' and node.id.startswith('_'):
            raise ValueError('private names are forbidden')
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            raise ValueError('private attributes are forbidden')
    if not any(isinstance(n, ast.FunctionDef) and n.name == 'run'
               for n in tree.body):
        raise ValueError('define run(api)')
    recovery_errors=[]
    for function in tree.body:
        if isinstance(function,ast.FunctionDef) and function.name=='run':
            for node in ast.walk(function):
                if isinstance(node,ast.Return) and isinstance(node.value,ast.Dict):
                    keys={key.value for key in node.value.keys if isinstance(key,ast.Constant)}
                    if 'status' not in keys:raise ValueError('Every literal return from run(api) must contain status, including success: status="done"')
                    fields={key.value:value for key,value in zip(node.value.keys,node.value.values) if isinstance(key,ast.Constant)}
                    status=fields.get('status')
                    recovery=fields.get('recovery_need')
                    if isinstance(status,ast.Constant) and status.value=='needs_recovery' and not isinstance(recovery,(ast.Dict,ast.Name)):
                        detail='MISSING recovery_need field' if recovery is None else 'recovery_need must be an object, not '+type(recovery).__name__
                        recovery_errors.append(f'line {node.lineno}, reason_code={literal(fields.get("reason_code"))!r}: {detail}')
    if recovery_errors:
        raise ValueError('needs_recovery requires recovery_need object in EVERY such return branch. '
            +' ; '.join(recovery_errors)
            +'. Add recovery_need={"kind":"new_view"} to EACH listed return; fixing only the final return is insufficient. Use needs_planning for missing upstream inputs.')
    defined={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    defined.update(n.arg for n in ast.walk(tree) if isinstance(n,ast.arg))
    defined.update(n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef))
    defined.update(n.name for n in ast.walk(tree) if isinstance(n,ast.ExceptHandler) and n.name)
    unknown={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}-defined-set(POLICY_BUILTINS)
    if unknown:raise ValueError('undefined or unsupported policy names: '+', '.join(sorted(unknown))+'; use supported builtins or define a local helper')
    return source


class CapabilityUnavailable(ValueError):
    pass

class PolicyContractError(ValueError):
    pass

_NO_DEFAULT=object()
def public_getattr(value,name,default=_NO_DEFAULT):
    if not isinstance(name,str) or name.startswith('_'):
        raise ValueError('getattr accepts public attribute names only')
    if default is _NO_DEFAULT:return getattr(value,name)
    return getattr(value,name,default)

POLICY_BUILTINS={
    'range':range,'len':len,'min':min,'max':max,'abs':abs,'sum':sum,
    'enumerate':enumerate,'zip':zip,'bool':bool,'float':float,'int':int,
    'str':str,'list':list,'dict':dict,'tuple':tuple,'set':set,'sorted':sorted,
    'hasattr':hasattr,'getattr':public_getattr,'isinstance':isinstance,
    'next':next,'iter':iter,'all':all,'any':any,'round':round,'reversed':reversed,
    'Exception':Exception,'ValueError':ValueError,'TypeError':TypeError,
    'KeyError':KeyError,'RuntimeError':RuntimeError,'StopIteration':StopIteration,
}

class PublicRecord(dict):
    """Read public fields using either mapping or attribute syntax."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if 'status' in self:
            self.setdefault('ok',dict.get(self,'status') in {'localized','bound','found','holds'})
            self.setdefault('reason','' if self['ok'] else self['status'])
    def __getattr__(self,name):
        if name.startswith('_') or name not in self:raise AttributeError(name)
        return self[name]
    @property
    def ok(self):return self.get('ok',self.get('status') in {'bound','localized'})
    @property
    def reason(self):return self.get('reason') or ('' if self.ok else self.get('status','unknown'))
    @property
    def target_ref(self):return self.get('target_ref')
    @property
    def observation_id(self):return self.get('observation_id')
    @property
    def request_id(self):return self.get('request_id')
    def __bool__(self):
        if 'status' in self:return self.get('status') in {'bound','localized','found','pending','holds'}
        return len(self)>0

def public_record(value):
    if isinstance(value,dict):return PublicRecord({key:public_record(item) for key,item in value.items()})
    if isinstance(value,(list,tuple)):return [public_record(item) for item in value]
    return value


class PolicyAPI:
    def __init__(self, api):
        self._api = api
        self._calls = 0
        self._recognition_reads=[]
        self._view_motion_attempts=0

    def __getattr__(self, name):
        kind=getattr(self._api,'active_node_type',None)
        if getattr(self._api,'localization_only',False) and name in {'set_gripper','compliant_contact','verify_effect','check_success'}:
            raise CapabilityUnavailable('localization-only scope prohibits manipulation and full-task checks')
        if kind=='terminate' and name not in {'observe','node_output','node_inputs','find_target','target_state','verify_effect','check_success'}:
            raise CapabilityUnavailable('terminate nodes cannot issue motion or start recognition')
        if kind=='locate' and name in {'compliant_contact','set_gripper'}:
            raise CapabilityUnavailable('locate nodes can change viewpoint but cannot manipulate objects')
        if kind=='act' and name in {'request_target','resolve_target'}:
            raise CapabilityUnavailable('act nodes consume target_ref; use a locate/recover node for semantic recognition')
        if name in {'capture_view','search_state'} and kind not in {'locate','recover'}:
            raise CapabilityUnavailable('visual search APIs belong to locate/recover nodes')
        if name in {'capture_view','search_state','find_target', 'resolve_target', 'node_output','node_inputs','request_target','target_result','wait_target','target_state','verify_recovery'}:
            def query(*args,**kwargs):
                result=public_record(getattr(self._api,name)(*args,**kwargs))
                if name=='request_target' and result.get('status')=='invalid_input':
                    raise PolicyContractError(result.reason+'; '+result.get('next_action','')
                        +'; current observations='+str(result.get('observations',[])))
                if name=='target_state':
                    self._api.last_target_feedback=dict(status=result.get('status'),
                        target_ref=kwargs.get('target_ref',args[0] if args else result.get('target_ref')))
                if name in {'resolve_target','wait_target','target_result','verify_recovery'} and result.get('status')!='pending':
                    self._recognition_reads.append({**{key:result.get(key) for key in
                        ('camera_id','observation_id','reason','visual_reason','view_need','parent_box','view_limitation')},'outcome':result.get('status')})
                return result
            return query
        if name == 'observe':
            def observe(camera_id=None):
                ctx = self._api.ctx
                frame = ctx.perception_frame(ctx.observe_now(force=True))
                snapshot = self._api.world.snapshot()
                if camera_id is not None and camera_id not in {x.camera_id for x in snapshot.current}:
                    raise ValueError('unknown observation camera')
                frame["observations"] = [
                    dict(camera_id=item.camera_id, observation_id=item.observation_id, step=item.step)
                    for item in snapshot.current if camera_id is None or item.camera_id==camera_id]
                frame['observation_ids']=[item['observation_id'] for item in frame['observations']]
                frame['ok']=bool(frame['observations'])
                frame['reason']='' if frame['ok'] else 'no_current_observations'
                frame['search_history']=list(self._api.search_history[-12:])
                graph=self._api.world.memory_readout()
                frame['world_memory']={key:graph[key] for key in ('version','places','entities','parts','edges','geometry')}
                frame['observation_memory']=graph['observation_memory'][-8:]
                frame['failure_memory']=graph['failure_memory'][-8:]
                frame['camera_mounts']=getattr(self._api,'camera_mounts',{})
                return public_record({k: (v.tolist() if hasattr(v, 'tolist') else v)
                        for k,v in frame.items()})
            return observe
        if name not in OPS | {'contact_status'}:
            raise AttributeError('unsupported policy API')
        def call(*args,**kwargs):
            if args:
                import inspect
                parameters=[p.name for p in inspect.signature(getattr(self._api,name)).parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD)]
                parameters=['target_ref' if p=='candidate_id' and name in {'move_arm','set_eef_orientation','compliant_contact'} else p for p in parameters]
                if len(args)>len(parameters) or any(k in kwargs for k in parameters[:len(args)]):
                    raise PolicyContractError('invalid or duplicate positional arguments for '+name)
                kwargs={**dict(zip(parameters,args)),**kwargs}
            if name in {'move_arm','set_eef_orientation','move_base','move_torso'}:self._view_motion_attempts+=1
            if 'target_ref' in kwargs and name in {'move_arm','set_eef_orientation','compliant_contact'}:
                self._calls+=1
                if self._calls>24:raise RuntimeError('primitive call budget exhausted')
                return self._api.invoke('python_'+str(self._calls),name,kwargs,1,
                    lambda:self._api.execute_for_target(name,**kwargs))
            if 'part_id' in kwargs and name in {'move_arm','set_eef_orientation','compliant_contact'}:
                self._calls += 1
                if self._calls > 24:
                    raise RuntimeError('primitive call budget exhausted')
                return self._api.invoke('python_'+str(self._calls), name, kwargs, 1,
                                        lambda: self._api.execute_for_part(name, **kwargs))
            if name == 'compliant_contact' or any(key in kwargs for key in ('candidate_id', 'path_id')):
                raise CapabilityUnavailable('Target-specific execution requires a resolved part_id')
            for field, catalog in (('candidate_id', self._api.candidates), ('path_id', self._api.unknown_paths)):
                if field in kwargs and kwargs[field] not in catalog:
                    raise CapabilityUnavailable(
                        f'missing_action_capability: {name} {field}={kwargs[field]!r}; '
                        f'available_candidates={sorted(self._api.candidates)}; '
                        f'available_paths={sorted(self._api.unknown_paths)}; '
                        'need checked target geometry or supported recovery; refused before invocation')
            if name == 'contact_status':
                return self._api.contact_status(**kwargs)
            self._calls += 1
            if self._calls > 24:
                raise RuntimeError('primitive call budget exhausted')
            return self._api.invoke('python_'+str(self._calls), name, kwargs, 1,
                                    lambda: getattr(self._api,name)(**kwargs))
        return call


def execute(source, api, *, isolated=False):
    """Bound computation separately from motion; persist policy identity first."""
    from uuid import uuid4
    from embodied_cap_harness.runtime.policy_budget import policy_scope, PolicyBudgetExceeded
    import hashlib
    policy_id = uuid4().hex
    links = dict(policy_request_id=policy_id,
                 task_node_id=getattr(api, 'active_node_id', None),
                 model_request_id=getattr(api, 'model_request_id', None),
                 tool_call_id=getattr(api, 'tool_call_id', None))
    journal = getattr(api, 'execution_journal', None)
    if journal is not None:
        journal.event('policy_prepared', dict(links=links,
            source_sha256=hashlib.sha256(source.encode('utf-8')).hexdigest()))
    motion_start = len(getattr(getattr(api, 'ctx', None), 'motion_events', []))
    try:
        with policy_scope(float(os.environ.get('HARNESS_POLICY_MAX_SECONDS', '300')), links):
            result = _execute(source, api, isolated=isolated)
    except PolicyBudgetExceeded as error:
        result = dict(status='replan', node_status='needs_planning',
            reason_code='policy_budget_exhausted', reason=str(error), outputs={}, evidence_ids=[],
            partial_effect=len(getattr(getattr(api, 'ctx', None), 'motion_events', [])) > motion_start)
    except BaseException as error:
        if journal is not None:
            journal.event('policy_interrupted', dict(links=links, error_type=type(error).__name__))
        raise
    if journal is not None:
        journal.event('policy_completed', dict(links=links, outcome=result))
    return result


def _execute(source, api, *, isolated=False):
    validate(source)
    motion_start=len(getattr(getattr(api,'ctx',None),'motion_events',[]))
    search_start=len(getattr(api,'search_history',[]))
    previous_execution=getattr(api,'last_execution_feedback',None)
    previous_target=getattr(api,'last_target_feedback',None)
    namespace={'__builtins__':dict(POLICY_BUILTINS)}
    from embodied_cap_harness.runtime.policy_budget import policy_checkpoint, PolicyBudgetExceeded
    budget = [30000]
    def trace(frame,event,arg):
        if frame.f_code.co_filename != 'model_policy.py':return None
        budget[0] -= 1
        policy_checkpoint()
        if budget[0] < 0:
            raise PolicyBudgetExceeded('policy_instruction_budget_exhausted')
        return trace
    previous = sys.gettrace()
    try:
        facade=PolicyAPI(api)
        if isolated:
            from embodied_cap_harness.runtime.isolated_policy import run_isolated
            result = run_isolated(source, facade)
        else:
            sys.settrace(trace)
            exec(compile(source,'model_policy.py','exec'),namespace)
            result = namespace['run'](facade)
        if not isinstance(result,dict) or result.get('status') not in {'done','replan','abort','blocked','needs_recovery','needs_planning'}:
            raise ValueError('return done/blocked/needs_recovery/needs_planning/abort and reason')
        if getattr(api, 'search_session', None) is not None and hasattr(api, 'advance_search'):
            result = api.advance_search(result)
        if result.get('reason_code')=='search_views_ready':
            if getattr(api,'active_node_type',None) not in {'locate','recover'}:
                raise PolicyContractError('only locate/recover can hand off visual search')
            try:entries=api.search_session.handoff(api.active_node_id,(result.get('outputs') or {}).get('observation_ids'))
            except ValueError as error:
                raise PolicyContractError(str(error)+'. Call cap=api.capture_view(camera_id=...) first; '
                    'use cap.observation_id in outputs. observe/request IDs alone were not captured search views.') from error
            result.update(status='needs_planning',search_evidence=[x['metadata'] for x in entries])
            result.pop('recovery_need',None)
        history=getattr(api,'search_history',[])[search_start:]+facade._recognition_reads
        execution=getattr(api,'last_execution_feedback',None)
        target_feedback=getattr(api,'last_target_feedback',None)
        reference=(execution.get('target_reference') if execution is not None and execution is not previous_execution
                   else target_feedback if target_feedback is not previous_target else None)
        if (result['status']=='blocked' and getattr(api,'active_node_type',None)=='act'
                and (reference or {}).get('status')=='stale_evidence'):
            ref=reference['target_ref']
            result.update(status='needs_recovery',reason_code='target_requires_revalidation',
                recovery_need={'kind':'new_view','target_ref':ref},
                reason=result.get('reason','')+'; current motion refused, reacquire target evidence in a typed recover node before replanning.')
        if result['status']=='needs_recovery' and isinstance(result.get('recovery_need'),dict) and (reference or {}).get('target_ref'):
            result['recovery_need'].setdefault('target_ref',reference['target_ref'])
        if (result['status'] in {'blocked','needs_recovery'} and getattr(api,'active_node_type',None) in {'locate','recover'}
                and not getattr(api,'context_search_enabled',False)
                and history and history[-1].get('outcome') in {'not_found','not_found_in_view','ambiguous','geometry_insufficient','stale_evidence'}
                and getattr(api,'target_budget',0)>0):
            current=api.world.snapshot().current
            available={f.camera_id for f in current}
            current_ids={getattr(f,'observation_id',None) for f in current}
            searched={entry.get('camera_id') for entry in history
                if not (entry.get('observation_id') or entry.get('observation_ids'))
                or entry.get('observation_id') in current_ids
                or bool(set(entry.get('observation_ids',[]))&current_ids)}
            remaining=available-searched
            no_view_change=(getattr(api,'active_node_type',None) in {'locate','recover'} and facade._view_motion_attempts==0
                            and result.get('reason_code') not in {'capability_missing','backend_error'})
            if remaining or no_view_change:
                result.update(status='needs_planning',reason_code='local_search_incomplete',
                    reason=result.get('reason','')+'; unused current cameras: '+', '.join(sorted(remaining))
                    +'; checked view-change attempts: '+str(facade._view_motion_attempts)
                    +'; last perception: '+str(history[-1].get('reason'))+' '+str(history[-1].get('visual_reason') or history[-1].get('view_limitation') or '')
                    +'. Complete bounded viewpoint search inside the SAME current node policy; no motion is authorized by this feedback.')
                result.pop('recovery_need',None)
        if (getattr(api,'active_node_type',None)=='locate' and result['status']=='needs_recovery'
                and (result.get('recovery_need') or {}).get('kind') in {'new_view','target_evidence'}):
            result.update(status='needs_planning',reason_code='target_search_continuation')
            result.pop('recovery_need',None)
        result['node_status']=result['status']
        if result['status'] in {'blocked','needs_recovery','needs_planning'}:result['status']='replan'
        result.setdefault('reason','')
        result.setdefault('reason_code','completed' if result['status']=='done' else 'unspecified_failure')
        result.setdefault('outputs',{})
        result.setdefault('evidence_ids',[])
        result.setdefault('partial_effect',len(getattr(getattr(api,'ctx',None),'motion_events',[]))>motion_start)
        if result.get('node_status')=='needs_recovery' and not isinstance(result.get('recovery_need'),dict):
            raise ValueError('needs_recovery requires structured recovery_need')
        if 'reason_code' not in result or not isinstance(result['reason_code'],str):raise ValueError('reason_code must be a string')
        return result
    except PolicyContractError as error:
        return dict(status='replan',node_status='needs_planning',reason_code='policy_api_contract_error',
            reason=str(error),outputs={},evidence_ids=[],
            partial_effect=len(getattr(getattr(api,'ctx',None),'motion_events',[]))>motion_start)
    except CapabilityUnavailable as error:
        from embodied_cap_harness.contracts.execution_contract import execution_assessment
        return {'status': 'replan', 'reason': str(error),
                'node_status':'needs_planning','reason_code':'capability_missing','outputs':{},'evidence_ids':[],
                'partial_effect':len(getattr(getattr(api,'ctx',None),'motion_events',[]))>motion_start,
                'assessment':execution_assessment(reason='missing_action_capability'),
                'effect_status':'refused_call_not_executed;prior_calls_may_have_effects'}
    finally:
        sys.settrace(previous)


