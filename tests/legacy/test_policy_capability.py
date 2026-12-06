"""Contract checks without simulator motion; run as a module from the parent."""
from embodied_cap_harness.runtime.python_policy import validate, execute
from embodied_cap_harness.motion.primitives import PrimitiveResult
from embodied_cap_harness.contracts.types import VerdictState


class FakeAPI:
    def __init__(self, candidates=None, paths=None):
        self.candidates = candidates or {}
        self.unknown_paths = paths or {}
        self.calls = []

    def invoke(self, node, op, args, attempt, action):
        self.calls.append(op)
        return action()

    def observe_path(self, **kwargs):
        return PrimitiveResult('observe_path', VerdictState.HOLDS,
                               reason='observed; rebuild and revalidate')


def main():
    source = "def run(api):\n    target='slot_8'\n    return api.move_arm(candidate_id=target)"
    try:
        validate(source, set(), set())
    except ValueError as error:
        assert 'unknown candidate_id' in str(error)
    else:
        raise AssertionError('invented constant ID accepted')
    validate("def run(api):\n    for _ in range(1):\n        pass\n    return {'status':'replan'}", set(), set())
    api = FakeAPI()
    result = execute("def run(api):\n    ids=['slot_8']\n    return api.move_arm(candidate_id=ids[0])", api)
    assert result['status'] == 'replan' and not api.calls
    assert 'available_candidates=[]' in result['reason']
    api = FakeAPI({'p1': {}}, {'u1': {}})
    result = execute("def run(api):\n    r=api.observe_path(candidate_id='p1', path_id='u1')\n    return {'status':'replan','reason':r['reason']}", api)
    assert api.calls == ['observe_path'] and result['status'] == 'replan'
    assert 'revalidate' in result['reason']
    print('PASS: invalid constant/dynamic IDs, ordinary loop variable, available recovery, result mapping')


if __name__ == '__main__':
    main()
