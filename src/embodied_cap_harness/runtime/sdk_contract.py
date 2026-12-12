"""Public, task-independent SDK return contracts and recoverable diagnostics."""
import json

CONTRACTS = {
    'world.query': 'Always a list of records, including record_id queries. Check rows, then rows[0].',
    'world.get_hypothesis': 'One latest matching record dict, or None. Never index it with [0]. Check valid and observation_ids.',
    'world.append': 'One record dict; id/record_id is an integer. Already appended records survive later cell errors.',
    'world.observation': 'Observation dict; display(obs) shows RGB; np.asarray(obs["rgb"]) gives clean pixels.',
    'perception.region': 'Region dict; mask is a read-only NumPy bool array. Metadata includes source/current/valid/lineage.',
    'perception.components': 'Read-only 4-connected region geometry and optional point membership, not identity. region(include_components=True) provides read-only component_labels for Python; derive and redisplay any explicitly selected subset.',
    'perception.to_pixels': 'Coordinate-description DICT, not a box list. Use converted["box"] as the next crop/segment box; retain the transform metadata.',
    'perception.measure': 'Measured geometry dict with points, source_pixels, centroid, normal, quality and integer record_id.',
    'plan.snapshot': 'Definitions, current records and history. Read before repeating add/implement/revise.',
    'world.robot': 'Robot state including eef_position, base_pose, base_forward_xy, base_left_xy, torso_position, torso_limits.',
    'world.check_arm_path': 'Read-only arm corridor & IK precheck (position=[x,y,z] or delta=[dx,dy,dz]); returns state, reachable, unknown_fraction, clear_prefix_point.',
    'world.check_base_path': 'Read-only base collision & corridor precheck (target_pose=[x,y,yaw], delta_pose, or local_delta=[forward,left,dyaw]); returns state, blocking_source, clear_prefix_pose.',
}

def instructions():
    return '\nSDK RETURN CONTRACTS:\n'+'\n'.join(k+': '+v for k,v in CONTRACTS.items())

class ContractDiagnostic(ValueError):
    def __init__(self, diagnostic):
        self.diagnostic=diagnostic
        super().__init__(diagnostic['reason']+': '+json.dumps(diagnostic,default=str))

def fault(code,reason,**facts):
    return ContractDiagnostic(dict(failure_code=code,reason=reason,**facts))

def contextual_error(error,context):
    wrapped=ValueError(context+': '+str(error))
    wrapped.diagnostic=dict(getattr(error,'diagnostic',None) or {},condition=context)
    return wrapped
