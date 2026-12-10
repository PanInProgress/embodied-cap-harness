"""Append-only episode records. Model assertions never mutate observations."""
from copy import deepcopy
import hashlib
import json


class EpisodeRecords:
    KINDS = {'Measurement', 'ObjectHypothesis', 'SearchRecord', 'ActionRecord', 'PlanRecord'}

    def __init__(self, observation_exists):
        self.observation_exists = observation_exists
        self.rows = []
        self.invalid = {}
        self.rejected = set()

    @staticmethod
    def cache_key(observation_ids, parameters, model_version):
        payload = [list(observation_ids), parameters, model_version]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def append(self, kind, payload, observation_ids=(), supersedes=None):
        if kind not in self.KINDS or not isinstance(payload, dict):
            raise ValueError('unknown record kind or invalid payload')
        from embodied_cap_harness.runtime.execution_journal import encode
        # Normalize before mutating the ledger. A successful HTTP response
        # must not leave Enum/numpy/dataclass objects that break checkpointing.
        payload=json.loads(encode(payload))
        sources=payload.get('source_record_ids',[])
        if not isinstance(sources,list) or any(type(i) is not int or not 0<=i<len(self.rows) for i in sources):
            raise ValueError('source_record_ids must cite existing records')
        if any(not self.observation_exists(oid) for oid in observation_ids):
            raise ValueError('unknown observation reference')
        if supersedes is not None and not 0 <= supersedes < len(self.rows):
            raise ValueError('unknown prior version')
        if kind == 'ObjectHypothesis' and self.cache_key(observation_ids, payload, 'candidate') in self.rejected:
            raise ValueError('rejected hypothesis requires new evidence or revision')
        row = dict(id=len(self.rows), kind=kind, payload=deepcopy(payload),
                   observation_ids=list(observation_ids), supersedes=supersedes)
        self.rows.append(row)
        return dict(deepcopy(row), record_id=row['id'])

    def reject(self, record_id, reason):
        if not reason or not 0 <= record_id < len(self.rows):
            raise ValueError('known record and rejection reason required')
        self.invalid[record_id] = reason
        row = self.rows[record_id]
        self.rejected.add(self.cache_key(row['observation_ids'], row['payload'], 'candidate'))
        rejected={record_id}
        for row in self.rows:
            if (row['payload'].get('source_record_id') in rejected or
                rejected.intersection(row['payload'].get('source_record_ids',[]))):
                self.invalid[row['id']]='source record rejected: '+reason
                rejected.add(row['id'])

    def query(self, kind=None):
        return [dict(deepcopy(row), valid=row['id'] not in self.invalid,
                     invalid_reason=self.invalid.get(row['id']))
                for row in self.rows if kind is None or row['kind'] == kind]
