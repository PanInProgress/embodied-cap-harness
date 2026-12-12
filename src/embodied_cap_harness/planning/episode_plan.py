"""Executable episode-local subgoals; guards are evaluated, never inferred from calls."""
from dataclasses import dataclass, field
from copy import deepcopy
import time
from embodied_cap_harness.runtime.sdk_contract import fault,contextual_error


@dataclass
class Subgoal:
    goal: str
    precondition: object
    roles: dict
    states: dict
    initial: str
    verify: object
    recovery: object
    dependencies: tuple = ()
    parent: object = None
    timeout: float = 60.
    transitions: dict = field(default_factory=dict)
    terminal: tuple = ('done',)
    role_revision: int = 0


class EpisodePlan:
    def __init__(self, clock=time.monotonic, on_change=None, evidence_validator=None):
        self.clock = clock
        self.on_change = on_change
        self.evidence_validator = evidence_validator
        self.nodes = {}
        self.records = {}
        self.history = []

    def add(self, uid, spec, *, _emit=True):
        if uid in self.nodes:
            raise fault('subgoal_exists',f'subgoal {uid!r} already exists; inspect plan.snapshot(), or use plan.revise(uid, spec, reason) instead of replaying committed declarations',subgoal_id=uid,current=self.records[uid])
        if not isinstance(spec, Subgoal):
            raise ValueError('spec must be a Subgoal')
        if spec.initial not in spec.states or spec.timeout <= 0:
            raise ValueError('invalid initial state or timeout')
        if any(dep not in self.nodes for dep in spec.dependencies):
            raise ValueError('dependencies must already exist')
        if spec.parent is not None and spec.parent not in self.nodes:
            raise ValueError('unknown parent')
        if not all(callable(x) for x in [spec.precondition, spec.verify, spec.recovery]):
            raise ValueError('precondition, verify and recovery must be functions')
        if any(x is not None and not callable(x) for x in spec.states.values()):
            raise ValueError('state body must be a function or None (deferred implementation)')
        for (source, event), target in spec.transitions.items():
            if source not in spec.states or target not in set(spec.states)|set(spec.terminal) or not event:
                raise ValueError(f'{uid}: invalid transition {(source,event,target)!r}; states={list(spec.states)}, terminal={list(spec.terminal)}. Declare future state bodies as None; terminal arrival never bypasses verify().')
        self.nodes[uid] = spec
        self.records[uid] = dict(state=spec.initial, status='pending', started=None)
        if _emit and self.on_change is not None:self.on_change(self.snapshot())

    def implement(self,uid,state,handler,reason):
        self._require_subgoal(uid)
        node,record=self.nodes[uid],self.records[uid]
        if state not in set(node.states)|set(node.terminal):
            raise fault('unknown_state','known state required',subgoal_id=uid,state=state,
                states=list(node.states),terminal=list(node.terminal),current=record,allowed=['snapshot','revise'])
        if not callable(handler) or not reason:
            raise fault('invalid_state_implementation','callable handler and reason required',subgoal_id=uid,state=state,
                handler_type=type(handler).__name__,current=record,allowed=['snapshot','implement'])
        if record['status'] in ('completed','failed','cancelled') or node.states.get(state) is not None:
            raise fault('state_already_implemented','use revise() to replace existing or completed strategy',subgoal_id=uid,state=state,current=record,allowed=['snapshot','revise'])
        node.states[state]=handler
        if record['state']==state and record['status']=='waiting_implementation':record['status']='pending'
        self.history.append(dict(id=uid,kind='state_implemented',state=state,reason=reason))
        if self.on_change is not None:self.on_change(self.snapshot())

    def bind_roles(self,uid,roles,reason):
        self._require_subgoal(uid)
        if not isinstance(roles,dict) or not reason:
            raise fault('invalid_role_revision','roles dict and evidence-based reason required',
                subgoal_id=uid,roles_type=type(roles).__name__,current=self.records[uid],allowed=['snapshot','bind_roles'])
        node=self.nodes[uid]
        node.roles=deepcopy(roles);node.role_revision+=1
        affected={uid}
        for _ in self.nodes:
            affected.update(k for k,n in self.nodes.items() if set(n.dependencies)&affected)
        for k in affected:self.records[k].update(status='pending',started=None)
        self.history.append(dict(id=uid,kind='role_revision',reason=reason,invalidated=sorted(affected)))
        if self.on_change is not None:self.on_change(self.snapshot())

    def assessment(self,value):
        if not isinstance(value, dict) or value.get('verdict') not in ('true', 'false', 'unknown'):
            raise fault('invalid_condition_result','condition must return verdict, reason and evidence',
                actual_type=type(value).__name__,expected_verdicts=['true','false','unknown'])
        if not value.get('reason') or not isinstance(value.get('evidence'), list):
            raise fault('invalid_condition_evidence','condition requires reason and typed evidence list',
                reason_present=bool(value.get('reason')),evidence_type=type(value.get('evidence')).__name__)
        if value['verdict'] == 'true' and not value['evidence']:
            raise fault('invalid_condition_evidence','true condition requires evidence',verdict='true',evidence=[])
        if any(not isinstance(e, dict) or not e.get('kind') or 'value' not in e for e in value['evidence']):
            raise fault('invalid_condition_evidence','evidence requires kind and value',actual=value['evidence'],expected={'kind':'measurement|hypothesis|observation|action|plan','value':'existing typed evidence ID'})
        if self.evidence_validator is not None and value['verdict']=='true':
            external=[]
            for item in value['evidence']:
                if item['kind']=='dependency':
                    if self.records.get(item['value'],{}).get('status')!='completed':
                        raise ValueError('dependency evidence is not completed')
                elif item['kind']=='timer':
                    threshold=item['value']
                    started=self.records.get(getattr(self,'_current_uid',None),{}).get('started')
                    if (type(threshold) not in (int,float) or not 0<=threshold<float('inf') or
                        started is None or self.clock()-started<threshold):
                        raise ValueError('timer evidence has not elapsed')
                else:external.append(item)
            if external and not self.evidence_validator(external):
                raise ValueError('guard cites missing, invalid or unsupported evidence')
        return deepcopy(value)

    def revise(self, uid, spec, reason):
        """Replace executable strategy; invalidate dependent completion claims."""
        self._require_subgoal(uid)
        if not reason:raise fault('revision_reason_missing','existing subgoal and revision reason required',subgoal_id=uid,current=self.records[uid])
        old_node, old_record = self.nodes.pop(uid), self.records.pop(uid)
        try:
            self.add(uid, spec, _emit=False)
            def visit(node, stack):
                if node in stack:
                    raise ValueError('cyclic subgoal dependencies')
                for dep in self.nodes[node].dependencies:
                    visit(dep, stack | {node})
            for node in self.nodes:
                visit(node, set())
        except Exception:
            self.nodes[uid], self.records[uid] = old_node, old_record
            raise
        affected = {uid}
        for _ in self.nodes:
            affected.update(k for k,n in self.nodes.items() if set(n.dependencies)&affected)
        for key in affected:
            self.records[key] = dict(state=self.nodes[key].initial,status='pending',started=None)
        self.history.append(dict(id=uid,kind='revision',reason=reason,invalidated=sorted(affected)))
        if self.on_change is not None:
            self.on_change(self.snapshot())

    def tick(self, uid, context):
        self._require_subgoal(uid)
        previous=getattr(self,'_current_uid',None)
        self._current_uid=uid
        try:
            return self._tick(uid, context)
        finally:
            self._current_uid=previous
            if self.on_change is not None:
                self.on_change(self.snapshot())

    def _tick(self, uid, context):
        node, record = self.nodes[uid], self.records[uid]
        if record['status'] in ('completed', 'failed', 'cancelled'):
            return deepcopy(record)
        if any(self.records[d]['status'] != 'completed' for d in node.dependencies):
            return dict(record, status='waiting_dependencies')
        try:assessment = self.assessment(node.verify(context))
        except ValueError as error:raise contextual_error(error,f'{uid}.verify') from error
        if assessment['verdict'] == 'true':
            record['status'] = 'completed'
            self.history.append(dict(id=uid, kind='completion', assessment=assessment))
            return deepcopy(record)
        try:precondition = self.assessment(node.precondition(context))
        except ValueError as error:raise contextual_error(error,f'{uid}.precondition') from error
        if precondition['verdict'] != 'true':
            self.history.append(dict(id=uid, kind='precondition', assessment=precondition))
            return dict(record, status='waiting_evidence')
        handler=node.states.get(record['state'])
        if handler is None:
            record['status']='waiting_verification' if record['state'] in node.terminal else 'waiting_implementation'
            self.history.append(dict(id=uid,kind=record['status'],state=record['state']))
            return deepcopy(record)
        if record['started'] is None:
            record['started'] = self.clock()
        try:
            if self.clock() - record['started'] >= node.timeout:
                raise TimeoutError('subgoal timeout')
            output = handler(context)
            guard = self.assessment(output)
            target = node.transitions.get((record['state'], output.get('event')))
            previous = record['state']
            if guard['verdict'] == 'true' and target is not None:
                record['state'] = target
            record['status'] = 'running'
            self.history.append(dict(id=uid, kind='state', source=previous,
                                     target=record['state'], assessment=guard))
        except Exception as error:
            recovery = node.recovery(context, error)
            if recovery in node.states:
                record.update(state=recovery, started=self.clock(), status='running')
            elif recovery in ('failed', 'needs_planning'):
                record['status'] = recovery
            else:
                raise ValueError('recovery must name state, failed or needs_planning') from error
            self.history.append(dict(id=uid, kind='recovery', reason=str(error), result=recovery))
        return deepcopy(record)

    def cancel(self, uid, reason):
        self._require_subgoal(uid)
        if not reason:
            raise ValueError('cancellation requires reason')
        self.records[uid]['status'] = 'cancelled'
        self.history.append(dict(id=uid, kind='cancel', reason=reason))
        if self.on_change is not None:self.on_change(self.snapshot())

    def _require_subgoal(self,uid):
        if uid not in self.nodes:
            raise fault('unknown_subgoal','existing subgoal required; query plan.snapshot()',
                subgoal_id=uid,known_subgoals=list(self.nodes),allowed=['snapshot','add'])

    def snapshot(self):
        definitions = {uid:dict(goal=n.goal,roles=n.roles,role_revision=n.role_revision,dependencies=n.dependencies,
            parent=n.parent,timeout=n.timeout,initial=n.initial,states=list(n.states),
            terminal=list(n.terminal),unimplemented_states=[s for s,h in n.states.items() if h is None],
            transitions=[dict(source=s,event=e,target=t) for (s,e),t in n.transitions.items()])
            for uid,n in self.nodes.items()}
        return deepcopy(dict(definitions=definitions,records=self.records, history=self.history))
