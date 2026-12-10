"""Role and provenance checks; these do not claim semantic ground truth."""
def latest_plan(records):
    plans=records.query('PlanRecord')
    return plans[-1]['payload'] if plans else {}


def binding_contract(records,subgoal_id,hypothesis,part_role):
    plan=latest_plan(records);definition=plan.get('definitions',{}).get(subgoal_id)
    if not definition:raise ValueError('existing subgoal_id required; define a Python Subgoal first')
    roles=definition.get('roles',{})
    if any(not isinstance(roles.get(k),str) or not roles[k].strip() for k in ('object','part','interaction','purpose')) or type(roles.get('hypothesis_id')) is not int:
        raise ValueError('plan.bind_roles must declare object, part, interaction, purpose, hypothesis_id')
    if roles['hypothesis_id']!=hypothesis['id'] or part_role!=roles['part']:
        raise ValueError('binding hypothesis/part_role differs from current subgoal roles')
    hp=hypothesis['payload']
    if hp.get('object')!=roles['object'] or hp.get('part')!=roles['part']:
        raise ValueError('hypothesis object/part differs from planned role; revise deliberately with evidence')
    return dict(subgoal_id=subgoal_id,part_role=part_role,hypothesis_id=hypothesis['id'],
        role_revision=definition.get('role_revision',0),interaction=roles['interaction'],purpose=roles['purpose'])


def current_binding(records,binding,subgoal_id):
    p=binding['payload'];plan=latest_plan(records)
    definition=plan.get('definitions',{}).get(subgoal_id,{})
    roles=definition.get('roles',{})
    hypotheses=[r for r in records.query('ObjectHypothesis') if r['id']==roles.get('hypothesis_id') and r['valid']]
    return bool(subgoal_id and p.get('subgoal_id')==subgoal_id and
        hypotheses and hypotheses[0]['payload'].get('object')==roles.get('object') and
        hypotheses[0]['payload'].get('part')==roles.get('part') and
        p.get('interaction')==roles.get('interaction') and p.get('purpose')==roles.get('purpose') and
        p.get('role_revision')==definition.get('role_revision',0) and
        p.get('hypothesis_id')==roles.get('hypothesis_id') and p.get('part_role')==roles.get('part'))
