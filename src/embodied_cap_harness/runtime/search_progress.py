"""Node-scoped search state. New pictures alone are not localization progress."""
from copy import deepcopy


class SearchProgress:
    def __init__(self, recognition_limit=18, motion_limit=6, no_progress_limit=3):
        self.recognition_limit, self.motion_limit = recognition_limit, motion_limit
        self.no_progress_limit = no_progress_limit
        self.nodes = {}

    def node(self, node_id):
        return self.nodes.setdefault(node_id, dict(phase='inspect_current', query=None, parent_id=None,
            recognition_calls=0, viewpoint_moves=0, required_after_step=None, attempts=[],
            charged=set(), recorded=set(), last_result=None, exhausted=False,
            last_policy_signature=None, no_progress_rounds=0, pending_request_id=None,
            current_goal=None, decision=None, candidates={}, observation_attempts=0,
            model_requests=0, model_request_limit=24, observation_results=[]))

    def apply_decision(self, node_id, decision):
        s=self.node(node_id)
        old=s['current_goal']
        if old and old!=decision['current_goal']:
            s.update(last_result=None,pending_request_id=None,candidates={})
        s.update(current_goal=deepcopy(decision['current_goal']),decision=deepcopy(decision),
                 required_after_step=None,phase='ground_current' if decision['situation']=='visible' else 'observe')

    def charge_model(self, node_id):
        s=self.node(node_id)
        if s['model_requests']>=s['model_request_limit']:
            s.update(exhausted=True,phase='blocked')
            return False
        s['model_requests']+=1
        return True

    def set_query(self, node_id, query, parent_id=None):
        s = self.node(node_id)
        if isinstance(query, str) and 0 < len(query.strip()) <= 120:
            if (s['query'], s['parent_id']) != (query.strip(), parent_id):
                s['last_result'] = None
                s['pending_request_id'] = None
            s.update(query=query.strip(), parent_id=parent_id)

    def charge(self, node_id, query, observation_id, parent_id=None):
        s = self.node(node_id)
        key = (query.strip().casefold().rstrip('.'), observation_id, parent_id)
        if s['recognition_calls'] >= self.recognition_limit or s['exhausted']:
            s.update(phase='blocked', exhausted=True)
            return False
        s['charged'].add(key)
        s['recognition_calls'] += 1
        return True

    def motion_allowed(self, node_id):
        s = self.node(node_id)
        if s['required_after_step'] is not None:
            return False, 'search_recognition_required_before_next_motion'
        if s['phase'] == 'blocked' and not s['exhausted']:
            return False, 'search_backend_unavailable'
        if s['viewpoint_moves'] >= self.motion_limit or s['exhausted']:
            s.update(phase='blocked', exhausted=True)
            return False, 'search_session_budget_exhausted'
        return True, ''

    def moved(self, node_id, step):
        s = self.node(node_id)
        s['viewpoint_moves'] += 1
        s.update(phase='ground_current', required_after_step=int(step), last_result=None)

    def outcome(self, node_id, query, observation_id, camera_id, step, result, current=True):
        if result.get('status') == 'pending':
            return
        s = self.node(node_id)
        key = (query.strip().casefold(), observation_id, result.get('status'), result.get('reason'))
        s['last_result'] = deepcopy(result)
        if key not in s['recorded']:
            s['recorded'].add(key)
            s['attempts'].append(dict(query=query, observation_id=observation_id,
                camera_id=camera_id, step=step, status=result.get('status'), reason=result.get('reason'),
                view_need=result.get('view_need'), visual_reason=result.get('visual_reason'),
                target_ref=result.get('target_ref')))
            s['attempts'] = s['attempts'][-32:]
        fresh = current and step is not None and (
            s['required_after_step'] is None or step >= s['required_after_step'])
        if fresh and result.get('status') in {'localized', 'candidate', 'bound', 'not_found', 'ambiguous', 'geometry_insufficient', 'not_target'}:
            s['required_after_step'] = None
        if s['required_after_step'] is not None:
            s['phase'] = 'ground_current'
        elif result.get('status') == 'localized' and result.get('target_ref'):
            s['phase'] = 'verify_target'
        elif result.get('status') in {'backend_error', 'budget_exhausted'}:
            s['phase'] = 'blocked'
        else:
            s['phase'] = 'choose_viewpoint'

    def finish_policy(self, node_id):
        s = self.node(node_id)
        signature = (s['recognition_calls'], s['viewpoint_moves'], len(s['attempts']),s['observation_attempts'])
        s['no_progress_rounds'] = s['no_progress_rounds'] + 1 if signature == s['last_policy_signature'] else 0
        s['last_policy_signature'] = signature
        if s['no_progress_rounds'] >= self.no_progress_limit:
            s.update(phase='blocked', exhausted=True)

    def readout(self, node_id):
        s = self.node(node_id)
        last = s['last_result'] or {}
        return dict(phase=s['phase'], query=s['query'], parent_id=s['parent_id'],
            current_goal=deepcopy(s['current_goal']),decision=deepcopy(s['decision']),
            observation_attempts=s['observation_attempts'],model_requests=s['model_requests'],
            model_request_limit=s['model_request_limit'],observation_results=deepcopy(s['observation_results'][-16:]),
            grounding_feedback={k:deepcopy(last[k]) for k in ('candidate_id','goal_id','goal_revision','observation_ids','views',
                                'cross_view_distances','status','reason') if k in last},
            recognition_calls=s['recognition_calls'], recognition_limit=self.recognition_limit,
            viewpoint_moves=s['viewpoint_moves'], motion_limit=self.motion_limit,
            required_after_step=s['required_after_step'], exhausted=s['exhausted'],
            pending_request_id=s['pending_request_id'],
            no_progress_rounds=s['no_progress_rounds'], no_progress_limit=self.no_progress_limit,
            missing_evidence=last.get('view_need') or last.get('visual_reason') or last.get('reason'),
            attempts=deepcopy(s['attempts']))
