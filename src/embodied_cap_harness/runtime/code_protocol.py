"""Code envelope parsing only. Never repair, evaluate or replay generated code."""
import json
import re

PROTOCOLS=('json','python_fence')
JSON_INSTRUCTION='Return JSON {"code":"incremental Python statements", "summary":"intent"}. Do not define run(api).'
FENCE_INSTRUCTION='Return exactly one ```python fenced block containing incremental Python statements. Do not define run(api). Optional second ```json block may contain summary and stop_reason only; never place Python inside a JSON string.'


def prompt_protocol(system,protocol):
    if protocol not in PROTOCOLS:raise ValueError('unknown code protocol')
    if protocol=='json':return system
    if JSON_INSTRUCTION not in system:raise ValueError('expected output instruction absent; do not silently retain conflicting protocol')
    return system.replace(JSON_INSTRUCTION,FENCE_INSTRUCTION,1)


def parse_reply(raw,protocol='json'):
    if protocol not in PROTOCOLS:raise ValueError('unknown code protocol')
    if isinstance(raw,dict):value=raw
    elif protocol=='json':value=json.loads(raw)
    else:
        if not isinstance(raw,str) or len(re.findall(r'^```python\s*$',raw,re.MULTILINE))!=1:
            raise ValueError('expected exactly one python block; code not executed')
        match=re.fullmatch(r'\s*```python\r?\n(?P<code>[\s\S]*?)\r?\n```(?:\s*```json\r?\n(?P<meta>[\s\S]*?)\r?\n```)?\s*',raw)
        if not match:raise ValueError('expected one complete python fence and optional JSON metadata; code not executed')
        value=json.loads(match['meta']) if match['meta'] is not None else {}
        if not isinstance(value,dict) or set(value)-{'summary','stop_reason'}:
            raise ValueError('metadata accepts summary and stop_reason only')
        value=dict(value,code=match['code'])
    if not isinstance(value,dict) or not isinstance(value.get('code'),str):
        raise ValueError('Return code as an incremental Python string; an empty string is allowed for uncertainty. Do not return a task graph instead of code.')
    if 'summary' not in value:value=dict(value,summary=next((s.lstrip('# ').strip() for s in value['code'].splitlines() if s.strip()),'incremental cell')[:160])
    return value


def render_reply(value,protocol):
    if protocol=='json':return json.dumps(value)
    if protocol!='python_fence':raise ValueError('unknown code protocol')
    meta={k:value[k] for k in ('summary','stop_reason') if k in value}
    return '```python\n'+value['code']+'\n```'+('\n```json\n'+json.dumps(meta)+'\n```' if meta else '')


def historical_reply(content):
    """Recognize recorded envelope for summaries; never execute recovered source."""
    if isinstance(content,str) and content.lstrip().startswith('```'):return parse_reply(content,'python_fence')
    return parse_reply(content,'json')
