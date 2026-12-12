"""Episode-local, evidence-backed subgoal execution. No experience library."""
from copy import deepcopy


class SubgoalMachine:
    """States describe established conditions; unknown guards never advance.

    Evidence IDs refer to observations, not proof that a semantic claim is true.
    The caller must compute guards or obtain an explicit semantic assessment.
    """

    def __init__(self, goal, states, initial, transitions, terminal=()):
        states = tuple(states)
        if not goal or not states or len(set(states)) != len(states):
            raise ValueError('goal and unique states are required')
        if initial not in states or not set(terminal) <= set(states):
            raise ValueError('unknown initial or terminal state')
        edges = {}
        for source, event, target in transitions:
            if source not in states or target not in states or not event:
                raise ValueError('invalid transition')
            if source in terminal or (source, event) in edges:
                raise ValueError('terminal or ambiguous transition')
            edges[source, event] = target
        self.goal = goal
        self.states = states
        self.state = initial
        self.terminal = frozenset(terminal)
        self._edges = edges
        self._history = []

    def advance(self, event, verdict, evidence_ids, *, reason, evidence_check):
        if verdict not in ('true', 'false', 'unknown'):
            raise ValueError('verdict must be true, false or unknown')
        target = self._edges.get((self.state, event))
        if target is None:
            raise ValueError('transition is not defined from current state')
        ids = tuple(evidence_ids)
        if not reason or any(not evidence_check(oid) for oid in ids):
            raise ValueError('reason and known observation evidence are required')
        if verdict == 'true' and not ids:
            raise ValueError('advancing requires observation evidence')
        previous = self.state
        if verdict == 'true':
            self.state = target
        record = dict(source=previous, event=event, target=self.state,
                      verdict=verdict, evidence_ids=list(ids), reason=reason,
                      advanced=verdict == 'true')
        self._history.append(record)
        return deepcopy(record)

    def snapshot(self):
        return deepcopy(dict(goal=self.goal, state=self.state,
                             completed=self.state in self.terminal,
                             history=self._history))
