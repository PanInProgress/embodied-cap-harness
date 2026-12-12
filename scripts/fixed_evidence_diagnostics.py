"""Bounded post-episode probes. No SAM, robot or benchmark truth in model inputs."""
import argparse
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid
import numpy as np

from embodied_cap_harness.runtime.code_protocol import parse_reply,prompt_protocol,render_reply
from embodied_cap_harness.runtime.context_projection import project_messages,estimate_tokens
from embodied_cap_harness.runtime.credentials import temporary_model_key,model_key
from embodied_cap_harness.runtime.model_client import complete
from embodied_cap_harness.runtime.workbench import Workbench,image_payload
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation

API='https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def image_part(payload):return dict(type='image_url',image_url={'url':'data:image/png;base64,'+payload['data']})


def fixture(run):
    conversation=read(run/'conversation.json');task=json.loads(conversation[1]['content'])['task']
    state=read(run/'world/world.json');metadata={m['observation_id']:m for m in state['observations']}
    frames=[];sources=[]
    for uid in state['current']:
        m=metadata[uid];path=(run/'world'/m['blob']).resolve()
        with np.load(path,allow_pickle=False) as a:
            f=Observation(uid,m['camera_id'],m['step'],m['timestamp'],a['depth'],a['world_to_pixel'],a['self_mask'],a['uncertain_mask'],a['rgb'])
        frames.append(f);sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),observation_id=uid))
    return dict(task=task,frames=frames,conversation=conversation,sources=sources,run=str(run))


def visual_content(data):
    content=[dict(type='text',text=json.dumps(dict(task=data['task'],observations=[dict(observation_id=f.observation_id,camera_id=f.camera_id,width=f.depth.shape[1],height=f.depth.shape[0]) for f in data['frames']])))]
    for f in data['frames']:
        content.extend([dict(type='text',text='CLEAN RGB '+f.observation_id),image_part(image_payload(f.rgb))])
    return content


def source_frame_for_code(code,frames):
    tree=ast.parse(code);literals={}
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
            literals.update({t.id:node.value.value for t in node.targets if isinstance(t,ast.Name)})
    ids=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.keyword) and node.arg=='observation_id':
            value=node.value.value if isinstance(node.value,ast.Constant) else literals.get(node.value.id) if isinstance(node.value,ast.Name) else None
            if any(value==f.observation_id for f in frames):ids.append(value)
    if not ids:raise ValueError('historical code has no resolvable source observation; no guessed fixture camera')
    return next(f for f in frames if f.observation_id==ids[-1])


def request(folder,messages,model,protocol,purpose):
    folder.mkdir(parents=True,exist_ok=False);write(folder/'input.json',messages)
    uid=uuid.uuid4().hex;attempts=[];estimate=estimate_tokens(messages)
    row=dict(request_id=uid,purpose=purpose,model=model,protocol=protocol,estimate=estimate,
        input_sha256=hashlib.sha256((folder/'input.json').read_bytes()).hexdigest(),attempts=attempts,status='pending')
    write(folder/'request.json',row)
    if estimate['estimated_tokens']>30000:
        row.update(status='budget_refused');write(folder/'request.json',row);return None,row
    payload=dict(model=model,messages=messages,max_tokens=6000,enable_thinking=False)
    if protocol=='json':payload['response_format']={'type':'json_object'}
    started=time.monotonic()
    try:
        body=complete(API,model_key(),payload,attempts,request_id=uid,purpose=purpose)
        write(folder/'provider_response.json',body);choice=body['choices'][0]
        row.update(status='received',reported_model=body.get('model'),usage=body.get('usage'),finish_reason=choice.get('finish_reason'),provider_request_id=body.get('id'))
        if (body.get('usage') or {}).get('prompt_tokens',0)>30000:
            row['status']='actual_budget_exceeded';return None,row
        return choice['message']['content'],row
    except Exception as error:
        row.update(status='failed',error_type=type(error).__name__);return None,row
    finally:
        row['elapsed_seconds']=time.monotonic()-started;write(folder/'request.json',row)


def compilation(raw,protocol):
    result=dict(parsed=False,compiled=False)
    try:
        reply=parse_reply(raw,protocol);code=reply['code'];result.update(parsed=True,code=code,
            code_sha256=hashlib.sha256(code.encode()).hexdigest(),nonempty=bool(code.strip()))
        tree=ast.parse(code);compile(tree,'<diagnostic-no-execution>','exec');result['compiled']=True
    except Exception as error:result.update(error_type=type(error).__name__,error=str(error))
    return result


def readonly_execution(code,data,root):
    # This is a constrained fixture, not an OS security sandbox. Deny file/import
    # escape paths before passing trusted model-written code to the real worker.
    tree=ast.parse(code);allowed_imports={'numpy','PIL'}
    forbidden={'open','exec','eval','compile','__import__','getattr','setattr','globals','locals','vars','input',
        'load','save','savez','savez_compressed','fromfile','tofile','memmap','system','popen'}
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[a.name.split('.')[0] for a in node.names] if isinstance(node,ast.Import) else [(node.module or '').split('.')[0]]
            if any(n not in allowed_imports for n in names):raise ValueError('fixture imports limited to numpy/PIL')
        if isinstance(node,ast.Attribute) and (node.attr.startswith('_') or node.attr in forbidden):raise ValueError('fixture file/private attribute access denied')
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in forbidden:raise ValueError('fixture dynamic/file access denied')
    world=WorldService();world.ingest(data['frames']);bench=Workbench(SimpleNamespace(world=world),root/'workbench');calls=[]
    def handler(operation,args,kwargs):
        domain,method=kwargs.get('domain'),kwargs.get('method')
        allowed={'world':{'latest_observations','observation','clock','describe_api'},'perception':{'to_pixels','crop','coordinate_view'}}
        call=dict(operation=operation,domain=domain,method=method,arguments={k:v for k,v in kwargs.items() if k not in {'domain','method'}});calls.append(call)
        if operation!='workbench' or method not in allowed.get(domain,set()):
            call['denied']=True;raise ValueError('read-only fixture: no action, SAM, binding or record mutation')
        try:return bench.handle(operation,args,kwargs)
        except Exception as error:call.update(error=str(error),diagnostic=getattr(error,'diagnostic',None));raise
    from embodied_cap_harness.runtime.coding_session import CodingSession
    session=CodingSession(handler,seconds=60)
    try:
        result=session.execute(code);write(root/'execution.json',result)
        return dict(ok=result['ok'],stdout=result.get('stdout'),error=result.get('error'),calls=calls,
            progress=bool(calls),scope='numerical/uncertainty recovery only; not target identity or localization certification')
    finally:session.close()


def run(source,output,model):
    runs=sorted((source/'outputs/localization').glob('*seed*'))
    if len(runs)!=3 or not (source/'environment_after.json').exists():raise ValueError('requires one closed three-scene baseline')
    data=[fixture(r) for r in runs];results=[]
    write(output/'fixture_manifest.json',[{k:v for k,v in d.items() if k not in {'frames','conversation'}} for d in data])
    for index,d in enumerate(data):
        folder=output/('identity_'+str(index+1));content=visual_content(d)
        messages=[dict(role='system',content='Assess the task object, needed interaction part and missing evidence from clean multi-camera RGB. No code, SAM or robot actions. Labels and task expectations are hypotheses, not proof. A part may be invisible. Return JSON with object_hypothesis, part_hypothesis, evidence (source IDs and visible features), alternatives, search_state (visible|directional_clue|unknown), unresolved_question. Do not force a box or position.'),dict(role='user',content=content)]
        raw,request_row=request(folder,messages,model,'json','identity_only')
        result=dict(case=folder.name,request=request_row,raw=raw,semantic_verdict='pending_independent_visual_review')
        write(folder/'result.json',result);results.append(result);write(output/'results.json',results)
    # Coordinate fixtures retain the actual historical wrong cell and frame;
    # no CAD answer or corrected target box is supplied to either condition.
    specifications=[(data[0],16),(data[1],18)]
    faucet=next(d for d in data if Path(d['run']).name.startswith('TurnOnSinkFaucet'))
    old=source.parent/'r8_dev_20261211_05/outputs/localization'
    old_run=next(old.glob('TurnOnSinkFaucet_seed*'));specifications.append((fixture(old_run),3))
    for index,(d,number) in enumerate(specifications):
        previous=Path(d['run'])/('round_'+str(number).zfill(3));code=(previous/'cell.py').read_text(encoding='utf8')
        old_error=read(previous/'cell_result.json').get('error','')
        f=source_frame_for_code(code,d['frames'])
        world=WorldService();world.ingest(d['frames']);bench=Workbench(SimpleNamespace(world=world),output/'coordinate_assets')
        for enhanced in (False,True):
            folder=output/('coordinates_'+str(index+1)+('_enhanced' if enhanced else '_baseline'))
            content=visual_content(d)
            content.append(dict(type='text',text=json.dumps(dict(previous_code=code,previous_error=old_error))))
            if enhanced:
                content.append(dict(type='text',text=json.dumps(dict(source_observation_id=f.observation_id,image_size=[f.depth.shape[1],f.depth.shape[0]],coordinate_limits={'original_pixels':[0,0,f.depth.shape[1],f.depth.shape[0]],'normalized_999':[0,0,999,999],'normalized_1000':[0,0,1000,1000]},recovery='Read source dimensions. Crop/display pixels are not original pixels. Use the recorded affine, explicitly declare units, or inspect the source and report missing localization evidence. Never silently clamp or replay unchanged arguments.'))))
                content.extend([dict(type='text',text='ARTIFICIAL PIXEL GRID, same original dimensions'),image_part(bench.call('perception','coordinate_view',observation_id=f.observation_id))])
            system='Repair the previous coordinate failure in the same Python session. Return JSON {"code":"incremental Python statements","summary":"intent"}. Available: world.latest_observations(), world.observation(observation_id=...), perception.to_pixels(observation_id=...,box=[...],coordinate_space=...), perception.crop(...), perception.coordinate_view(observation_id=...), display, np. to_pixels returns a dict; use its box field. Only these read-only tools are available. Do not import SDK modules, register plans, call SAM, bind a target or move. Do not invent a new target box to satisfy the test. If the intended box cannot be recovered, inspect source evidence and print the unresolved issue; that is a valid unverified result.'
            raw,request_row=request(folder,[dict(role='system',content=system),dict(role='user',content=content)],model,'json','coordinate_recovery')
            result=dict(case=folder.name,request=request_row,analysis=compilation(raw,'json') if raw else {})
            if result['analysis'].get('compiled'):
                try:result['read_only_execution']=readonly_execution(result['analysis']['code'],d,folder)
                except Exception as error:result['execution_rejection']=str(error)
            write(folder/'result.json',result);results.append(result);write(output/'results.json',results)
    for index,number in enumerate((9,10,18)):
        archive=faucet['conversation'];assistant=[i for i,m in enumerate(archive) if m['role']=='assistant']
        prefix=archive[:assistant[number-1]];projected,trace=project_messages(prefix)
        for protocol in (('json','python_fence') if index%2==0 else ('python_fence','json')):
            messages=deepcopy(projected);messages[0]['content']=prompt_protocol(messages[0]['content'],protocol)
            if protocol=='python_fence':
                for m in messages[1:]:
                    if m.get('role')=='assistant':
                        try:m['content']=render_reply(parse_reply(m['content'],'json'),protocol)
                        except (ValueError,TypeError):pass
            folder=output/('protocol_'+str(number)+'_'+protocol)
            raw,request_row=request(folder,messages,model,protocol,'code_protocol_repair')
            result=dict(case=folder.name,request=request_row,projection=trace,analysis=compilation(raw,protocol) if raw else {},execution='never executed')
            write(folder/'result.json',result);results.append(result);write(output/'results.json',results)
    write(output/'done.json',dict(cases=len(results),model=model,scope='fixed evidence diagnostics, not RoboCasa localization acceptance'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--model',default='qwen3.8-flash');parser.add_argument('--detach',action='store_true');args=parser.parse_args()
    key=sys.stdin.readline(8192).strip()
    if not key:raise ValueError('missing stdin credential')
    output=Path(args.output).resolve()
    if args.detach:
        output.mkdir(parents=True,exist_ok=False);(output/'.owner').mkdir()
        env={k:v for k,v in os.environ.items() if k not in {'DASHSCOPE_API_KEY','HARNESS_MODEL_MAILBOX'}}
        with (output/'owner.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--source',args.source,'--output',str(output),'--model',args.model],stdin=subprocess.PIPE,stdout=log,stderr=log,env=env,start_new_session=True)
            child.stdin.write((key+'\n').encode());child.stdin.close();key=None
        receipt=dict(pid=child.pid,credential_mode='stdin_process_memory',source=args.source,output=str(output),model=args.model)
        write(output/'start_receipt.json',receipt);print(json.dumps(receipt));return
    try:
        with temporary_model_key(key):
            key=None;run(Path(args.source),output,args.model)
    except Exception as error:
        write(output/'failure.json',dict(error_type=type(error).__name__,error=str(error)));raise


if __name__=='__main__':main()
