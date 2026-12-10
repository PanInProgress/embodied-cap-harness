"""Bounded, source-linked model context. Raw records and Python state stay intact."""
from copy import deepcopy
import json
import base64
import math
import struct

HEAVY = {'points','source_pixels','mask','depth','rgb','overlay','detail','candidate_gallery','data','checks','events_diff','history'}
STATE = ('eef_position','eef_quaternion','gripper_aperture','base_pose','base_position','torso_position','robot_step','world_step')
RESULT = ('ok','name','state','reason','failure_layer','steps','residual','partial_execution','command_id','observation_ids','executed_steps')


def estimate_tokens(messages):
    text_bytes=0;vision=0
    for m in messages:
        if isinstance(m.get('content'),str):text_bytes+=len(m['content'].encode('utf8'))
        else:
            for p in m.get('content',[]):
                if p.get('type')=='text':text_bytes+=len(p['text'].encode('utf8'))
                elif p.get('type')=='image_url':
                    url=p['image_url']['url']
                    try:
                        header=base64.b64decode(url.split(',',1)[1][:48])
                        if header[:8]!=b'\x89PNG\r\n\x1a\n':raise ValueError('not PNG')
                        w,h=struct.unpack('>II',header[16:24])
                        vision+=2*math.ceil(w/28)*math.ceil(h/28)
                    except (ValueError,IndexError,struct.error):vision+=4096
    return dict(estimated_tokens=math.ceil(.75*text_bytes)+vision+1024,
        estimator='conservative UTF8-byte and patch estimate; not exact tokenizer output',
        text_bytes=text_bytes,vision_estimate=vision)


def bounded(value, depth=0):
    if depth > 6:return {'omitted':'nested details; query original record'}
    if isinstance(value,dict):
        return {k:bounded(v,depth+1) for k,v in value.items() if k not in HEAVY}
    if isinstance(value,(list,tuple)):
        items=[bounded(v,depth+1) for v in value[:12]]
        return items if len(value)<=12 else {'items':items,'omitted_count':len(value)-12}
    if isinstance(value,str) and len(value)>800:return value[:800]+' [omitted; query original record]'
    return value


def record_summary(rows,limit=8):
    output=[]
    for row in rows[-limit:]:
        p=row['payload']
        if row['kind']=='ActionRecord':
            result=p.get('result',{})
            result=result if isinstance(result,dict) else {}
            state=result.get('final_state',result)
            state=state if isinstance(state,dict) else {}
            payload={k:deepcopy(p[k]) for k in ('operation','arguments','before','after','error','partial_execution','executed_steps','effect_confirmed') if k in p}
            payload['result']={k:bounded(result[k]) for k in RESULT if k in result}
            payload['measured_final_state']={k:bounded(state[k]) for k in STATE if k in state}
            payload['missing_fields']=[k for k in ('ok','state','partial_execution') if k not in result and k not in p]
        else:payload=bounded(p)
        output.append(dict(id=row['id'],kind=row['kind'],observation_ids=row.get('observation_ids',[]),
            valid=row.get('valid',True),invalid_reason=row.get('invalid_reason'),payload=payload,
            full_record_query={'kind':row['kind'],'record_id':row['id']}))
    return output


def project_messages(archive):
    """Keep current ALL cameras, latest active region evidence and one prior code/result."""
    contexts=[i for i,m in enumerate(archive) if isinstance(m.get('content'),list)
        and m['content'] and m['content'][0].get('type')=='text'
        and m['content'][0].get('text','').startswith('{"task":')]
    if not contexts:return deepcopy(archive),dict(rebuilt=False)
    current=contexts[-1]
    keep=[deepcopy(archive[0]),deepcopy(archive[1])]
    # Pinned mask feedback: precise region IDs remain visible until resolved.
    image_feedback=[];region_feedback=[];regions={}
    for i,m in enumerate(archive[:current]):
        content=m.get('content')
        if isinstance(content,list) and any(p.get('type')=='image_url' for p in content):
            if i not in contexts:
                image_feedback.append(i)
                try:ids=json.loads(content[0].get('text','{}')).get('displayed_region_ids',[])
                except (ValueError,TypeError):ids=[]
                if ids:region_feedback.append(i);regions[i]=ids
    selected=sorted(set(region_feedback[-2:]+image_feedback[-1:]))
    def feedback_message(message):
        copy=deepcopy(message)
        for part in copy.get('content',[]):
            if part.get('type')!='text':continue
            text=part['text']
            try:
                value=json.loads(text)
            except (ValueError,TypeError):
                if len(text)>2000:part['text']=text[:2000]+' [full display: world.execution]'
                continue
            if isinstance(value,dict) and 'ok' in value:
                if len(value.get('stdout',''))>1600:
                    value['stdout']=value['stdout'][:1600]+' [full stdout: world.execution]'
                if len(value.get('error') or '')>1600:value['error']=value['error'][-1600:]
                part['text']=json.dumps(value)
        return copy
    for i in selected:keep.append(feedback_message(archive[i]))
    # Recent actual output, not an unbounded history of duplicate snapshots.
    recent=archive[max(2,current-2):current]
    for m in recent:
        if m in [archive[i] for i in selected]:continue
        c=deepcopy(m)
        if isinstance(c.get('content'),list):
            c['content']=[dict(p,text=p['text'][:3500]+' [full output: world.execution]')
                if p.get('type')=='text' and len(p['text'])>3500 else p for p in c['content']]
        keep.append(c)
    keep.append(deepcopy(archive[current]))
    # An identical candidate gallery need not be included twice. Keep all
    # current camera entries and all distinct masks/region metadata.
    current_urls={p['image_url']['url'] for p in keep[-1]['content'] if p.get('type')=='image_url'}
    seen=set(current_urls)
    for m in keep[:-1]:
        if isinstance(m.get('content'),list):
            filtered=[]
            for p in m['content']:
                if p.get('type')=='image_url':
                    url=p['image_url']['url']
                    if url in seen:continue
                    seen.add(url)
                filtered.append(p)
            m['content']=filtered
    estimate=estimate_tokens(keep)
    if estimate['estimated_tokens']>30000:
        # Omit only optional prior code/output; pinned visual evidence remains.
        keep=[keep[0],keep[1]]+[feedback_message(archive[i]) for i in selected]+[keep[-1]]
        estimate=estimate_tokens(keep)
    chars=sum(len(json.dumps(m,ensure_ascii=False)) for m in keep if isinstance(m.get('content'),str))
    chars+=sum(len(p.get('text','')) for m in keep if isinstance(m.get('content'),list) for p in m['content'])
    latest=json.loads(archive[current]['content'][0]['text'])
    retained={r['id'] for key in ('execution_history','measurements','target_hypotheses','search_memory','stage_plans') for r in latest.get(key,[])}
    historical=set()
    for i in contexts[:-1]:
        old=json.loads(archive[i]['content'][0]['text'])
        historical.update(r['id'] for key in ('execution_history','measurements','target_hypotheses','search_memory','stage_plans') for r in old.get(key,[]))
    return keep,dict(rebuilt=True,archive_messages=len(archive),projected_messages=len(keep),**estimate,
        pinned_feedback_indices=selected,visible_region_ids=[r for i in selected for r in regions.get(i,[])],retained_context_index=current,text_characters=chars,
        retained_record_ids=sorted(retained),omitted_archived_record_ids=sorted(historical-retained),
        omission_reason='replaced repeated snapshots with current source-linked summaries; full archive unchanged',
        omitted_message_count=len(archive)-len(keep),history_access='world.query and world.execution',
        token_count_kind='provider usage is authoritative; text characters are not tokens')
