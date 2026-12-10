"""Durable model requests; interrupted requests never become executable replies."""
import json
import math
from pathlib import Path
import time
from uuid import uuid4

from .command_executor import command_checkpoint


def request(folder, payload, *, seconds=600, checkpoint=command_checkpoint):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('model wait budget must be positive and finite')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    uid = uuid4().hex
    source = folder / (uid + '.request.json')
    target = folder / (uid + '.response.json')
    started = time.time()
    deadline = time.monotonic() + seconds

    def state(status, **extra):
        path = folder / (uid + '.state.json')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(id=uid, status=status,
            started=started, updated=time.time(), budget_seconds=seconds, **extra)))
        temporary.replace(path)

    temporary = source.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload), encoding='utf8')
    state('waiting')
    temporary.replace(source)
    try:
        while True:
            # Check cancellation BEFORE consuming even a response already on disk.
            checkpoint()
            if time.monotonic() >= deadline:
                raise TimeoutError('local_model_relay_timeout')
            if target.exists():
                body = json.loads(target.read_text())
                state('received', wait_seconds=time.time()-started,
                      response_error=body.get('error'))
                return body
            time.sleep(.2)
    except BaseException as error:
        state('cancelled', reason=type(error).__name__, wait_seconds=time.time()-started)
        source.unlink(missing_ok=True)
        raise
