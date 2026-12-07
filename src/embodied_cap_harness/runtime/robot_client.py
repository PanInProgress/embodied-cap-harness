"""Synchronous SDK facade over the in-process command executor."""


class RobotClient:
    def __init__(self, executor):
        self.executor = executor

    def call(self, operation, parameters, action, *, command_id=None, timeout_s=None):
        cid = self.executor.submit(operation, parameters, action,
                                   command_id=command_id, timeout_s=timeout_s)
        return self.executor.run(cid)

    def status(self, command_id):
        return self.executor.status(command_id)

    def cancel(self, command_id):
        return self.executor.cancel(command_id)
