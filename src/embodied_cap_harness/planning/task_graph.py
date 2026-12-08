"""Task-level DAG and per-node execution evidence."""
from dataclasses import dataclass, field
import re

from embodied_cap_harness.planning.llm_planner import validate_cfg, validate_session


EFFECTS = {
    "target": ("resolve_target", None, None),
    "approach": ("move_arm", None, None),
    "contact": ("verify_effect", "kind", "contact"),
    "follow": ("verify_effect", "kind", "follow"),
    "release": ("verify_effect", "kind", "release"),
    "drawer_motion": ("verify_effect", "kind", "drawer_motion"),
    "task": ("check_success", None, None),
    "recovery_resolved": ("verify_recovery",None,None),
}

ACCEPTANCE_ALIASES={'target_localized':'target','preapproach':'approach','task_complete':'task'}
def acceptance_name(node):
    value=node['acceptance']
    if isinstance(value,dict):value=value.get('kind')
    return ACCEPTANCE_ALIASES.get(value,value)

def node_type(node):
    return node.get('type') or {'target':'locate','task':'terminate','recovery_resolved':'recover'}.get(acceptance_name(node),'act')


def matches(row, acceptance):
    op, field, value = EFFECTS[acceptance]
    return row["op"] == op and (field is None or row["args"].get(
        field, "approach" if field == "mode" else None) == value)


@dataclass
class TaskGraph:
    localization_only: bool = False
    nodes: dict = field(default_factory=dict)
    completed: dict = field(default_factory=dict)
    revision: int = 0
    recent: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)

    def snapshot(self):
        return {"revision": self.revision, "nodes": list(self.nodes.values()),
                "completed": self.completed, "last_result": self.recent,
                "outputs": self.outputs}

    def validate(self, reply, candidates, paths):
        if not isinstance(reply, dict):
            raise ValueError("return a JSON object")
        incoming = reply.get("task_nodes")
        if not isinstance(incoming, list) or not 1 <= len(incoming) <= 10:
            raise ValueError("task_nodes must contain 1 to 10 semantic subgoals")
        for key in ("decision_summary", "revision_summary"):
            if not isinstance(reply.get(key), str) or not reply[key].strip() or len(reply[key]) > 500:
                raise ValueError(f"{key} must be a short, nonempty public summary")
        nodes = {}
        for node in incoming:
            required={'id','goal','depends_on','acceptance'}
            if not isinstance(node,dict) or not required<=set(node) or set(node)-required-{'type','inputs','outputs'}:
                raise ValueError('node requires id, type, goal, depends_on, inputs, outputs, acceptance')
            if 'type' in node and not {'inputs','outputs'}<=set(node):raise ValueError('typed nodes must declare inputs and outputs')
            uid, goal, deps, acceptance = (node[k] for k in ("id","goal","depends_on","acceptance"))
            if not isinstance(uid, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,31}", uid) or uid in nodes:
                raise ValueError("task node IDs must be unique identifiers")
            if not isinstance(goal, str) or not goal.strip() or len(goal) > 160:
                raise ValueError("task goal must be concise")
            acceptance=acceptance_name(node)
            if not isinstance(acceptance,str) or acceptance not in EFFECTS:
                raise ValueError(f"unknown acceptance for {uid}")
            kind=node_type(node)
            if kind not in {'locate','act','recover','terminate'}:raise ValueError('unknown node type')
            allowed={'locate':{'target'},'act':{'approach','contact','follow','release','drawer_motion'},
                'recover':{'target','approach','recovery_resolved'},'terminate':{'task'}}
            if acceptance not in allowed[kind]:raise ValueError('acceptance incompatible with node type')
            if acceptance=='recovery_resolved' and isinstance(node['acceptance'],dict):
                if node['acceptance'].get('condition') not in {'target_evidence','approach_path'}:
                    raise ValueError('recovery_resolved must declare condition target_evidence or approach_path')
            if 'inputs' in node and not isinstance(node['inputs'],dict):raise ValueError('inputs must be a mapping')
            if 'outputs' in node and (not isinstance(node['outputs'],list) or not all(isinstance(x,str) for x in node['outputs'])):raise ValueError('outputs must list field names')
            if not isinstance(deps,list) or not all(isinstance(dep,str) and dep in nodes for dep in deps):
                raise ValueError(f"{uid}: dependencies must name earlier task nodes")
            for spec in node.get('inputs',{}).values():
                if not isinstance(spec,dict) or set(spec)!={'node','field'} or spec['node'] not in nodes:
                    raise ValueError('inputs must reference an earlier node with {node,field}')
                upstream=nodes[spec['node']]
                if 'outputs' in upstream and spec['field'] not in upstream['outputs']:
                    raise ValueError('input references undeclared upstream output')
            nodes[uid] = node
        if self.localization_only and any(node_type(n) not in {'locate','recover'} or
                acceptance_name(n) not in {'target','recovery_resolved'} for n in incoming):
            raise ValueError('localization-only scope permits locate/recover evidence nodes, no task actions')
        if not self.localization_only and acceptance_name(incoming[-1]) != 'task':
            raise ValueError("include a final RoboCasa task check in the task graph")
        ancestors = set()
        def visit(uid):
            for dep in nodes[uid]['depends_on']:
                if dep not in ancestors:
                    ancestors.add(dep)
                    visit(dep)
        visit(incoming[-1]['id'])
        if not self.localization_only and set(nodes)-{incoming[-1]['id']} != ancestors:
            raise ValueError('final task verifier must depend on all subgoal branches')
        for uid in self.completed:
            if nodes.get(uid) != self.nodes[uid]:
                raise ValueError(f"preserve verified task node {uid} exactly")
        active = reply.get("active_node")
        if not isinstance(active, str) or active not in nodes or active in self.completed:
            raise ValueError("active_node must be a pending task node")
        if self.recent.get('status')=='needs_recovery' and node_type(nodes[active])!='recover':
            raise ValueError('Prior node requested recovery: insert/select a typed recover node before the blocked pending node; do not replay the locate/act node unchanged')
        if any(dep not in self.completed for dep in nodes[active]["depends_on"]):
            missing=[dep for dep in nodes[active]['depends_on'] if dep not in self.completed]
            ready=[uid for uid,node in nodes.items() if uid not in self.completed
                   and all(dep in self.completed for dep in node['depends_on'])]
            raise ValueError(f'choose a ready active_node with verified dependencies: selected={active!r}, '
                f'unverified_dependencies={missing!r}, ready_nodes={ready!r}. '
                'A successful recovery does not automatically complete the original locate/act node.')
        if 'policy_python' in reply:
            from embodied_cap_harness.runtime.python_policy import validate
            if type(reply.get('deferred', False)) is not bool:
                raise ValueError('deferred must be boolean')
            source = validate(reply['policy_python'], candidates, paths)
            if reply.get('deferred',False):
                raise ValueError('missing evidence: return a replan policy for the semantic subgoal instead of deferred completion')
            return nodes, {'policy_python':source}
        cfg = reply.get("policy")
        validate_cfg(cfg)
        validate_session(cfg, candidates, paths)
        if len(cfg["nodes"]) > 9:
            raise ValueError("node policy has a maximum of 9 primitive steps")
        deferred = reply.get("deferred", False)
        if type(deferred) is not bool:
            raise ValueError("deferred must be boolean")
        if deferred:
            if len(cfg["nodes"]) != 1 or cfg["nodes"][0]["op"] != "check_success":
                raise ValueError("a deferred policy must contain one read-only check_success step")
        elif not any(matches(row, acceptance_name(nodes[active])) for row in cfg["nodes"]):
            raise ValueError("policy must include the primitive matching its active node acceptance: "
                             + str(EFFECTS[acceptance_name(nodes[active])]))
        return nodes, cfg

    def apply(self, nodes):
        old = self.nodes
        change = {"added": sorted(nodes.keys() - old.keys()), "removed": sorted(old.keys() - nodes.keys()),
                  "edited": sorted(k for k in old.keys() & nodes.keys() if old[k] != nodes[k])}
        if nodes != old:
            self.revision += 1
            self.nodes = nodes
        return change

    def record(self, active, outcome, trace, round_no):
        acceptance = acceptance_name(self.nodes[active])
        # Only an effect check after the last mutating action proves completion.
        mutating = {'move_arm','set_eef_orientation','set_gripper','move_base',
                    'move_torso','compliant_contact','observe_path','reobserve'}
        last_change = max((i for i,row in enumerate(trace)
                           if row['op'] in mutating), default=-1)
        proof = [row['node_id'] for i,row in enumerate(trace)
                 if (i > last_change or (acceptance == 'approach' and i == last_change))
                 and row['state']=='holds' and matches(row,acceptance)]
        if acceptance=='recovery_resolved':
            contract=self.nodes[active]['acceptance']
            condition=contract.get('condition','target_evidence') if isinstance(contract,dict) else 'target_evidence'
            proof=[row['node_id'] for row in trace if row['node_id'] in proof and row.get('args',{}).get('condition','target_evidence')==condition]
        verified = (outcome['status']=='done' and bool(proof)
                    and not outcome.get('deferred',False))
        if verified:
            self.completed[active] = {"round":round_no, "evidence_nodes":proof}
            self.outputs[active] = {}
            if acceptance in {"target","recovery_resolved"}:
                resolved = next(row["result"] for row in reversed(trace)
                                if row["node_id"] in proof)
                self.outputs[active] = {k:resolved[k] for k in
                    ('target_ref','measurement_id','part_id','world_revision','association') if k in resolved}
        self.recent = {"active_node":active, "verified":verified,"expected":acceptance,
                       "status":outcome.get('node_status',outcome['status']),"reason":outcome["reason"],
                       'reason_code':outcome.get('reason_code'),
                       'recovery_need':outcome.get('recovery_need'),
                       'search_evidence':outcome.get('search_evidence',[]),
                       'next_decision':('advance' if verified else 'run_recovery_node' if outcome.get('node_status')=='needs_recovery'
                           else 'revise_plan' if outcome.get('node_status')=='needs_planning' else 'inspect_blocker')}
        return self.recent
