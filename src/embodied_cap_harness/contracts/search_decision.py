"""One contextual planner owns the goal and the three search situations."""
from copy import deepcopy
import hashlib
import json
import math

SITUATIONS = {'visible', 'inferred_direction', 'unknown'}
OBSERVATION_OPS = {'move_base', 'move_torso', 'move_arm', 'set_eef_orientation'}
CONTINUATIONS = {'search_decision_required', 'search_observation_complete', 'search_mask_feedback',
                 'search_evidence_insufficient', 'search_goal_changed', 'search_views_ready',
                 'local_search_incomplete', 'target_search_continuation', 'policy_api_contract_error'}


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > 1000:
        raise ValueError('search_decision requires nonempty ' + field)
    return value.strip()


def _box(value):
    if (not isinstance(value, list) or len(value) != 4 or
        any(type(v) not in (int,float) or not math.isfinite(v) or not 0 <= v <= 1000 for v in value)
        or value[0] >= value[2] or value[1] >= value[3]):
        raise ValueError('grounding boxes must be ordered 0..1000 coordinates on both axes')


def validate_decision(decision, current_ids, *, previous=None, historical_ids=(), candidates=()):
    """Validate evidence references and control flow, never assert visual truth."""
    if not isinstance(decision, dict):
        raise ValueError('locate/recover requires search_decision')
    d = deepcopy(decision)
    goal = d.get('current_goal')
    if not isinstance(goal, dict):
        raise ValueError('current_goal must be an object')
    for k in ('id','object','part','purpose','object_category','part_category'):
        goal[k] = _text(goal.get(k), 'current_goal.' + k)
    if type(goal.get('revision')) is not int or goal['revision'] < 1:
        raise ValueError('current_goal.revision must be a positive integer')
    changed=False
    if previous:
        if goal['id'] != previous['id']:
            raise ValueError('retain goal id within the node; revise explicitly instead of renaming')
        changed = any(goal[k] != previous[k] for k in ('object','part','purpose','object_category','part_category'))
        if goal['revision'] != previous['revision'] + int(changed):
            raise ValueError('goal revision must increase exactly once when its semantics change')
        if changed:
            _text(d.get('goal_change_reason'), 'goal_change_reason')
    situation = d.get('situation')
    if situation not in SITUATIONS:
        raise ValueError('situation must be visible/inferred_direction/unknown')
    d['reason'] = _text(d.get('reason'), 'reason')
    evaluated = d.get('evaluated_observation_ids')
    if not isinstance(evaluated, list) or len(evaluated) != len(set(evaluated)) or set(evaluated) != set(current_ids) or not current_ids:
        raise ValueError('evaluate the complete CURRENT observation bundle, not one selected camera')
    evidence = d.get('evidence_ids', [])
    known = set(current_ids) | set(historical_ids)
    if not isinstance(evidence,list) or any(not isinstance(x,str) or x not in known for x in evidence):
        raise ValueError('unknown search evidence id')
    groundings = d.get('groundings', [])
    if not isinstance(groundings,list):
        raise ValueError('groundings must be a list')
    seen = set()
    for g in groundings:
        if not isinstance(g,dict) or g.get('observation_id') not in current_ids or g['observation_id'] in seen:
            raise ValueError('groundings require unique CURRENT observation IDs')
        seen.add(g['observation_id'])
        _box(g.get('object_box')); _box(g.get('part_box'))
        _text(g.get('evidence'), 'grounding.evidence')
    review = d.get('mask_review')
    if candidates and review is None and not changed:
        raise ValueError('current SAM candidate images were shown; explicitly provide mask_review accepted/rejected/insufficient before repeating localization')
    if review is not None:
        if not isinstance(review,dict) or review.get('candidate_id') not in set(candidates):
            raise ValueError('mask_review must reference a candidate actually shown to this planner')
        if review.get('verdict') not in {'accepted','rejected','insufficient'}:
            raise ValueError('invalid mask_review verdict')
        _text(review.get('evidence'), 'mask_review.evidence')
        if review['verdict'] == 'accepted':
            if situation != 'visible' or any(review.get(k) is not True for k in
                ('object_matches_task','part_belongs_to_object','mask_matches_part')):
                raise ValueError('accepted mask requires visible target and all semantic support fields')
            if review.get('observation_id') not in current_ids or type(review.get('mask_index')) is not int or review['mask_index']<0:
                raise ValueError('accepted mask requires a CURRENT observation_id and nonnegative integer mask_index')
    need=d.get('observation_need')
    if situation == 'visible':
        if need is not None and (groundings or not review or review['verdict']!='insufficient'):
            raise ValueError('visible observation needs an insufficient actual-mask review, no new boxes')
        if not groundings and not review:
            raise ValueError('visible requires current object/part groundings or an accepted displayed mask')
        if not groundings and review and review['verdict']!='accepted' and need is None:
            raise ValueError('unresolved visible evidence requires revised boxes or an observation need')
        if d.get('direction_hypothesis') is not None:
            raise ValueError('visible branch localizes before any new observation motion')
    else:
        if groundings or (review and review['verdict']=='accepted'):
            raise ValueError('invisible branches cannot manufacture target boxes or accept a target')
        if not isinstance(need,dict):
            raise ValueError('invisible branch requires observation_need')
    if need is not None:
        if not isinstance(need,dict):raise ValueError('observation_need must be an object')
        _text(need.get('expected_evidence'), 'observation_need.expected_evidence')
        _text(need.get('rationale'), 'observation_need.rationale')
        action=need.get('action')
        if not isinstance(action,dict) or action.get('operation') not in OBSERVATION_OPS or not isinstance(action.get('arguments'),dict):
            raise ValueError('observation action must use a supported checked motion primitive')
        if any(k in action['arguments'] for k in ('target_ref','candidate_id','part_id')):
            raise ValueError('an invisible target cannot authorize a target-relative observation motion')
        json.dumps(action['arguments'],allow_nan=False)
    if situation != 'visible':
        hypothesis=d.get('direction_hypothesis')
        if situation == 'inferred_direction':
            if not isinstance(hypothesis,dict):
                raise ValueError('inferred_direction requires a supported direction_hypothesis')
            _text(hypothesis.get('direction'), 'direction_hypothesis.direction')
            _text(hypothesis.get('basis'), 'direction_hypothesis.basis')
            refs=hypothesis.get('evidence_ids')
            if not isinstance(refs,list) or not refs or any(x not in known for x in refs):
                raise ValueError('direction hypothesis requires known evidence IDs')
        elif hypothesis is not None:
            raise ValueError('unknown branch must not pretend to know a target direction')
    d.setdefault('evidence_ids',[]); d.setdefault('groundings',[])
    return d


def bundle_key(goal, observation_ids):
    return (goal['id'],goal['revision'],tuple(sorted(observation_ids)))


def recognition_key(decision):
    # A corrected box on the same image is new evidence, not a new semantic goal.
    proposals=[{k:g[k] for k in ('observation_id','object_box','part_box')} for g in decision['groundings']]
    proposals.sort(key=lambda g:g['observation_id'])
    digest=hashlib.sha256(json.dumps(proposals,sort_keys=True).encode()).hexdigest()[:16]
    return bundle_key(decision['current_goal'],decision['evaluated_observation_ids'])+(decision.get('owner_node_id',''),digest)
