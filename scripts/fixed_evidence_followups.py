"""Predeclared followups to the closed 15-case probe; reuse its frozen SDK."""
import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


def coordinate_fence(messages):
    result=deepcopy(messages)
    old='Return JSON {"code":"incremental Python statements","summary":"intent"}.'
    new='Return exactly one ```python fenced block with incremental Python statements, and optionally one ```json metadata block with summary/stop_reason only. Do not embed Python in JSON.'
    if old not in result[0]['content']:raise ValueError('coordinate protocol template mismatch')
    result[0]['content']=result[0]['content'].replace(old,new,1)
    return result


def run(probe,output):
    # Import the immutable first-probe implementation, not the working checkout.
    sys.path.insert(0,str(probe/'src'));sys.path.insert(1,str(probe/'scripts'))
    import fixed_evidence_diagnostics as old
    from embodied_cap_harness.runtime.code_protocol import prompt_protocol,parse_reply,render_reply
    root=probe/'outputs/fixed'
    if not (root/'done.json').exists():raise ValueError('primary probe not closed')
    source=Path(old.read(root/'start_receipt.json')['source']);results=[]
    for number in (1,2,3):
        original=root/('identity_'+str(number));messages=old.read(original/'input.json')
        folder=output/('identity_'+str(number)+'_plus')
        raw,row=old.request(folder,messages,'qwen3.7-plus','json','identity_model_control')
        result=dict(case=folder.name,primary_input_sha256=old.read(original/'request.json')['input_sha256'],request=row,raw=raw,semantic_verdict='pending_independent_review')
        old.write(folder/'result.json',result);results.append(result);old.write(output/'results.json',results)
    for number in (1,2,3):
        for condition in ('baseline','enhanced'):
            original=root/('coordinates_'+str(number)+'_'+condition)
            messages=coordinate_fence(old.read(original/'input.json'))
            folder=output/('coordinates_'+str(number)+'_'+condition+'_fence')
            raw,row=old.request(folder,messages,'qwen3.8-flash','python_fence','coordinate_protocol_control')
            result=dict(case=folder.name,request=row,analysis=old.compilation(raw,'python_fence') if raw else {})
            if result['analysis'].get('compiled'):
                selected=sorted((source/'outputs/localization').glob('*seed*'))[number-1] if number<3 else next((source.parent/'r8_dev_20261211_05/outputs/localization').glob('TurnOnSinkFaucet_seed*'))
                try:result['read_only_execution']=old.readonly_execution(result['analysis']['code'],old.fixture(selected),folder)
                except Exception as error:result['execution_rejection']=str(error)
            old.write(folder/'result.json',result);results.append(result);old.write(output/'results.json',results)
    messages=old.read(root/'protocol_18_json/input.json')
    diagnostic=dict(failure_code='python_syntax_error',message="'(' was never closed",line=4,source_line='print(',code_executed=False,
        recovery='No statements in this cell ran. Return a complete incremental Python cell. Correct the unclosed call/string, do not repeat the broken print or reinitialize prior successful work.')
    messages.append(dict(role='user',content=[dict(type='text',text=json.dumps(dict(failure_phase='compile',diagnostic=diagnostic)))]))
    for protocol in ('json','python_fence'):
        current=deepcopy(messages);current[0]['content']=prompt_protocol(current[0]['content'],protocol)
        if protocol=='python_fence':
            for message in current[1:]:
                if message.get('role')=='assistant':
                    try:message['content']=render_reply(parse_reply(message['content'],'json'),protocol)
                    except (ValueError,TypeError):pass
        folder=output/('protocol_18_typed_'+protocol)
        raw,row=old.request(folder,current,'qwen3.8-flash',protocol,'compile_diagnostic_control')
        result=dict(case=folder.name,request=row,analysis=old.compilation(raw,protocol) if raw else {},execution='never executed')
        old.write(folder/'result.json',result);results.append(result);old.write(output/'results.json',results)
    old.write(output/'done.json',dict(cases=len(results),primary_root=str(root),scope='followups, never counted as replacements for primary failures'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--output',required=True);parser.add_argument('--detach',action='store_true');args=parser.parse_args()
    key=sys.stdin.readline(8192).strip()
    if not key:raise ValueError('missing stdin credential')
    output=Path(args.output).resolve()
    if args.detach:
        output.mkdir(parents=True,exist_ok=False);(output/'.owner').mkdir()
        env={k:v for k,v in os.environ.items() if k not in {'DASHSCOPE_API_KEY','HARNESS_MODEL_MAILBOX'}}
        with (output/'owner.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--source',args.source,'--output',str(output)],stdin=subprocess.PIPE,stdout=log,stderr=log,env=env,start_new_session=True)
            child.stdin.write((key+'\n').encode());child.stdin.close();key=None
        receipt=dict(pid=child.pid,credential_mode='stdin_process_memory',source=args.source,output=str(output))
        (output/'start_receipt.json').write_text(json.dumps(receipt));print(json.dumps(receipt));return
    probe=Path(args.source);sys.path.insert(0,str(probe/'src'))
    from embodied_cap_harness.runtime.credentials import temporary_model_key
    try:
        with temporary_model_key(key):key=None;run(probe,output)
    except Exception as error:
        (output/'failure.json').write_text(json.dumps(dict(error_type=type(error).__name__,error=str(error))));raise


if __name__=='__main__':main()
