"""Synchronous SDK facade over the in-process command executor."""


class RobotClient:
    def __init__(self, executor):
        self.executor = executor

    def call(self, operation, parameters, action, *, command_id=None, timeout_s=None):
        from uuid import uuid4
        from embodied_cap_harness.runtime.policy_budget import policy_checkpoint, execution_links
        policy_checkpoint()
        command_id = command_id or uuid4().hex
        journal = self.executor.journal
        if journal is not None:
            journal.event('request_prepared', dict(command_id=command_id, operation=operation,
                parameters=parameters, timeout_s=timeout_s, links=execution_links()), command_id)
        cid = self.executor.submit(operation, parameters, action,
                                   command_id=command_id, timeout_s=timeout_s)
        result = self.executor.run(cid)
        # Finish and persist the current action before stopping policy computation.
        policy_checkpoint()
        return result

    def status(self, command_id):
        return self.executor.status(command_id)

    def cancel(self, command_id):
        return self.executor.cancel(command_id)
