"""Read-only episode trace audit and escaped HTML viewer. Never executes cells."""
import argparse
import html
import json
from pathlib import Path
from embodied_cap_harness.runtime.episode_trace import EpisodeTrace


def render(root):
    trace=EpisodeTrace(root)
    integrity=trace.audit()
    events=[json.loads(s) for s in (trace.root/'events.jsonl').read_text(encoding='utf8').splitlines()]
    blocks=['<!doctype html><meta charset="utf-8"><title>Episode trace</title>',
            '<style>body{max-width:1200px;margin:2em auto;font:16px sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eee;padding:1em}img{max-width:48%;vertical-align:top}details{margin:1em 0}</style>',
            '<h1>Episode trace — read only</h1><pre>'+html.escape(json.dumps(integrity,ensure_ascii=False,indent=2))+'</pre>']
    def images(value):
        if isinstance(value,dict):
            if value.get('encoding')=='data_url':
                if value.get('prefix','').startswith('data:image/'):
                    blocks.append('<img alt="actual model input" src="'+html.escape(trace.unpack(value),quote=True)+'">')
            elif value.get('type')=='image' and isinstance(value.get('data'),dict):
                url='data:'+value.get('mime','image/png')+';base64,'+trace.unpack(value['data'])
                blocks.append('<img alt="returned display" src="'+html.escape(url,quote=True)+'">')
            else:
                for v in value.values():images(v)
        elif isinstance(value,list):
            for v in value:images(v)
    for folder in sorted((trace.root/'rounds').glob('*')):
        blocks.append('<h2>Round '+html.escape(folder.name)+'</h2>')
        number=int(folder.name)
        for event in events:
            if event.get('round_id')!=number or event['event'] not in {'request_prepared','request_not_sent'}:continue
            request=trace.root/'requests'/event['request_id']
            blocks.append('<h3>'+html.escape(event['purpose']+' '+event['request_id'])+'</h3>')
            for name in ('input_manifest.json','request.json','response.json'):
                path=request/name
                if not path.exists():continue
                value=json.loads(path.read_text(encoding='utf8'))
                blocks.append('<details><summary>'+name+'</summary><pre>'+html.escape(json.dumps(value,ensure_ascii=False,indent=2))+'</pre></details>')
                if name=='request.json':images(value)
        for name in ('decision.md','code.py','execution.json','record_delta.json'):
            path=folder/name
            if path.exists():blocks.append('<h3>'+name+'</h3><pre>'+html.escape(path.read_text(encoding='utf8'))+'</pre>')
        feedback=folder/'feedback.json'
        if feedback.exists():images(json.loads(feedback.read_text(encoding='utf8')))
        calls=[e for e in events if e.get('round_id')==number and e['event'].startswith('tool_')]
        blocks.append('<details><summary>Tool timeline</summary><pre>'+html.escape(json.dumps(calls,ensure_ascii=False,indent=2))+'</pre></details>')
    destination=trace.root/'review.html';destination.write_text('\n'.join(blocks),encoding='utf8')
    return dict(report=str(destination),**integrity)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('trace');args=parser.parse_args()
    result=render(args.trace);print(json.dumps(result,ensure_ascii=False))
    if (not result['assets_complete'] or result['pending_tools'] or result['pending_attempts']
            or result['recording_failure'] or result['failed_tool_records'] or result['pending_writes'] or result['pending_rounds'] or not result['episode_closed']):raise SystemExit(2)
