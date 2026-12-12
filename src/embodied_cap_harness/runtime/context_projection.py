"""Bounded, source-linked model context. Raw records and Python state stay intact."""
from copy import deepcopy
import json
import base64
import math
import struct
import hashlib
import ast

HEAVY = {'points','source_pixels','mask','component_labels','depth','rgb','overlay','detail','candidate_gallery','data','checks','events_diff','history'}
STATE = ('eef_position','eef_quaternion','gripper_aperture','base_pose','base_position','base_forward_xy','base_left_xy','torso_position','torso_limits','robot_step','world_step')
RESULT = ('ok','name','state','reason','failure_layer','steps','residual','partial_execution','command_id','observation_ids','executed_steps')


def estimate_tokens(messages):
    ascii_bytes=0;non_ascii_bytes=0;vision=0
    def count_text(text):
        nonlocal ascii_bytes, non_ascii_bytes
        raw=text.encode('utf8')
        non_ascii=sum(1 for b in raw if b>=128)
        non_ascii_bytes+=non_ascii
        ascii_bytes+=len(raw)-non_ascii
    for m in messages:
        if isinstance(m.get('content'),str):count_text(m['content'])
        else:
            for p in m.get('content',[]):
                if p.get('type')=='text':count_text(p['text'])
                elif p.get('type')=='image_url':
                    url=p['image_url']['url']
                    try:
                        header=base64.b64decode(url.split(',',1)[1][:48])
                        if header[:8]!=b'\x89PNG\r\n\x1a\n':raise ValueError('not PNG')
                        w,h=struct.unpack('>II',header[16:24])
                        vision+=math.ceil(w/28)*math.ceil(h/28)
                    except (ValueError,IndexError,struct.error):vision+=4096
    text_bytes=ascii_bytes+non_ascii_bytes
    text_est=math.ceil(.38*ascii_bytes+.75*non_ascii_bytes)
    return dict(estimated_tokens=text_est+vision+512,
        estimator='calibrated conservative UTF8/patch estimate (0.38 ASCII, 0.75 non-ASCII, 1x 28px patches); not exact tokenizer output',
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
            checks=result.get('checks')
            if isinstance(checks,dict):
                diag=checks.get('motion_diagnostic')
                if isinstance(diag,dict):
                    payload['motion_diagnostic']=bounded(diag)
                elif not result.get('ok',True):
                    compact={}
                    if isinstance(checks.get('limits'),(list,tuple)):compact['limits']=checks['limits']
                    ev=checks.get('latest_path_evidence') or checks.get('latest_direct_evidence')
                    if isinstance(ev,dict):
                        for key in ('state','reason','unknown','occupied','samples'):
                            if key in ev:compact[key]=ev[key]
                    if compact:payload['motion_diagnostic']=bounded(compact)
            payload['measured_final_state']={k:bounded(state[k]) for k in STATE if k in state}
            payload['missing_fields']=[k for k in ('ok','state','partial_execution') if k not in result and k not in p]
        else:payload=bounded(p)
        output.append(dict(id=row['id'],kind=row['kind'],observation_ids=row.get('observation_ids',[]),
            valid=row.get('valid',True),invalid_reason=row.get('invalid_reason'),payload=payload,
            full_record_query={'kind':row['kind'],'record_id':row['id']}))
    return output


def project_messages(archive):
    """Keep full multi-turn text dialogue, current ALL cameras, and latest active visual evidence."""
    contexts=[i for i,m in enumerate(archive) if isinstance(m.get('content'),list)
        and m['content'] and m['content'][0].get('type')=='text'
        and m['content'][0].get('text','').startswith('{"task":')]
    if not contexts:return deepcopy(archive),dict(rebuilt=False)
    context_set=set(contexts)
    current=contexts[-1]
    keep=[deepcopy(archive[0]),deepcopy(archive[1])]
    # Pinned mask feedback: precise region IDs remain visible until resolved.
    image_feedback=[];region_feedback=[];regions={}
    for i,m in enumerate(archive[:current]):
        content=m.get('content')
        if isinstance(content,list) and any(p.get('type')=='image_url' for p in content):
            if i not in context_set:
                image_feedback.append(i)
                try:ids=json.loads(content[0].get('text','{}')).get('displayed_region_ids',[])
                except (ValueError,TypeError):ids=[]
                if ids:region_feedback.append(i);regions[i]=ids
    # The latest visual-review cell defines the active candidate working set.
    # Multiple candidates displayed together stay together. Older candidates
    # require explicit redisplay before binding, enforced by presented_regions.
    selected=sorted(set(region_feedback[-1:]+image_feedback[-1:]))
    selected_set=set(selected)
    live_function_rounds=set()
    latest_cell_id=None
    for message in reversed(archive[:current]):
        c=message.get('content')
        if not isinstance(c,list) or not c or c[0].get('type')!='text':continue
        try:feedback=json.loads(c[0]['text'])
        except (ValueError,TypeError):continue
        if isinstance(feedback,dict) and 'python_state' in feedback:
            latest_cell_id=feedback.get('cell_id')
            live_function_rounds={state['source_query']['round_number'] for state in feedback['python_state'].values()
                if state.get('type')=='function' and state.get('source_query')}
            break
    historical_feedback_omissions={}
    def feedback_message(message,keep_images=True,text_cap=1600):
        copy=deepcopy(message)
        if not isinstance(copy.get('content'),list):return copy
        filtered=[]
        omitted_imgs=0
        for part in copy.get('content',[]):
            if part.get('type')=='image_url':
                if keep_images:filtered.append(part)
                else:omitted_imgs+=1
                continue
            if part.get('type')!='text':
                filtered.append(part);continue
            text=part['text']
            try:
                value=json.loads(text)
            except (ValueError,TypeError):
                if len(text)>text_cap:part['text']=text[:text_cap]+' [full display: world.execution]'
                filtered.append(part);continue
            if isinstance(value,dict) and 'ok' in value:
                if latest_cell_id is not None and value.get('cell_id')!=latest_cell_id:
                    value.pop('python_state',None)
                    value['namespace_access']='Current actual Python state is in latest feedback; historical state in world.execution.'
                    diagnostic=value.get('diagnostic')
                    if not keep_images and isinstance(diagnostic,dict):
                        # Historical structured diagnostics can dwarf their already
                        # compacted traceback. Keep cause/provenance; latest errors
                        # and active visual-review feedback remain complete.
                        value['diagnostic']={k:diagnostic[k] for k in (
                            'failure_code','reason','status','subgoal_id','region_id','hypothesis_id',
                            'observation_id','region_observation_id','current_observation_ids',
                            'hypothesis_observation_ids') if k in diagnostic}
                        value['diagnostic']['full_cell_query']={'round_number':value.get('cell_id'),'method':'world.execution'}
                if len(value.get('stdout',''))>text_cap:
                    value['stdout']=value['stdout'][:text_cap]+' [full stdout: world.execution]'
                if len(value.get('error') or '')>text_cap:value['error']=value['error'][-text_cap:]
                if (latest_cell_id is not None and value.get('cell_id')!=latest_cell_id
                        and not keep_images and text_cap<=160):
                    fields={'ok','cell_id','failure_phase','error','diagnostic','stdout','cell_commit','displayed_region_ids'}
                    historical_feedback_omissions[value.get('cell_id')]=sorted(set(value)-fields)
                    value={k:v for k,v in value.items() if k in fields}
                    value['full_cell_query']={'round_number':value.get('cell_id'),'method':'world.execution'}
                part['text']=json.dumps(value)
            filtered.append(part)
        if omitted_imgs:
            filtered.append(dict(type='text',text=f'[{omitted_imgs} older image(s) omitted; redisplay before binding]'))
        copy['content']=filtered
        return copy
    def assistant_message(message,cap=2000):
        return deepcopy(message) # Whole code/JSON units, never character-cut code.
    assistant_round={i:n for n,i in enumerate((j for j,m in enumerate(archive) if m.get('role')=='assistant'),1)}
    omitted_code_rounds=set()
    def code_summary(i,message):
        raw=str(message.get('content',''))
        first_line=raw.splitlines()[0].strip() if raw.splitlines() else ''
        if first_line.startswith('SUMMARY:'):
            summ=first_line[len('SUMMARY:'):].strip()[:160]
        else:
            try:
                value=json.loads(raw)
                summ=str(value.get('summary',''))[:160]
            except (ValueError,TypeError):
                summ=first_line[:160]
        rn=assistant_round.get(i)
        if rn is not None:omitted_code_rounds.add(rn)
        return dict(role='assistant',content=(
            f'SUMMARY: {summ}\n'
            f'# (Earlier round {rn} code omitted for context budget; query world.execution(round_number={rn}) if needed.)'
        ))
    # Preserve chronological multi-turn assistant/feedback dialogue while dropping
    # old per-turn world/camera snapshots and old superseded display images.
    indexed=[]
    for i in range(2,current):
        if i in context_set:continue
        m=archive[i]
        if i in selected_set:
            indexed.append((i,feedback_message(m,keep_images=True,text_cap=1600)))
        elif m.get('role')=='assistant':
            indexed.append((i,assistant_message(m,cap=2000)))
        else:
            indexed.append((i,feedback_message(m,keep_images=False,text_cap=500)))
    keep.extend(message for i,message in indexed)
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
    omitted_galleries=0
    def strip_galleries(messages):
        removed=0
        for message in messages[2:-1]:
            parts=message.get('content',[]);filtered=[];skip_gallery=False
            if not isinstance(parts,list):continue
            for part in parts:
                if part.get('type')=='text':
                    try:meta=json.loads(part['text'])
                    except (ValueError,TypeError):meta={}
                    skip_gallery=isinstance(meta,dict) and meta.get('image_evidence_kind')=='candidate_gallery'
                    if skip_gallery:
                        filtered.append(dict(type='text',text='Alternative candidate gallery omitted for budget; full image in world.execution. Selected mask/parent retained.'))
                        continue
                if skip_gallery and part.get('type')=='image_url':
                    removed+=1;skip_gallery=False;continue
                filtered.append(part)
            message['content']=filtered
        return removed
    if estimate['estimated_tokens']>30000:
        # First pass: strip optional candidate galleries & compress queryable current payload details
        # while keeping the full chronological multi-turn dialogue intact.
        active_region_ids={rid for i in selected_set for rid in regions.get(i,[])}
        current_payload=json.loads(keep[-1]['content'][0]['text'])
        protected_ids=set()
        def collect_references(value):
            if isinstance(value,dict):
                for key,item in value.items():
                    if key in {'hypothesis_id','source_record_id','geometry_record_id'} and type(item) is int:protected_ids.add(item)
                    collect_references(item)
            elif isinstance(value,list):
                for item in value:collect_references(item)
        collect_references(current_payload.get('stage_plans',[]))
        cells=current_payload.get('recent_python_cells',[])
        for cell in cells:
            cell.pop('code',None);cell.pop('stdout',None)
            cell['summary']=cell.get('summary','')[:200]
            # The chronological feedback already contains each error (latest in
            # full). Avoid repeating its traceback again in the current snapshot.
            cell.pop('error',None)
            cell['full_cell_query']={'round_number':cell['round'],'method':'world.execution'}
        meas=current_payload.get('measurements',[])
        valid_meas_ids={r['id'] for r in meas if r.get('valid',True)}
        keep_meas_ids=set(sorted(valid_meas_ids)[-3:])|protected_ids
        compact_meas=[]
        for row in meas:
            p=row.get('payload',{})
            rid=p.get('region_id')
            if row['id'] in keep_meas_ids or (rid and rid in active_region_ids):
                quality=p.get('quality',{})
                if isinstance(quality,dict) and isinstance(quality.get('crossview_support'),list):
                    quality['crossview_support']=[{k:v for k,v in check.items() if k in {
                        'observation_id','camera_id','classification','is_source','residual_m',
                        'time_offset_s','camera_baseline_m','independent_view'}} for check in quality['crossview_support']]
                    quality['detail_access']=row.get('full_record_query')
                compact_meas.append(row)
            else:
                compact_meas.append(dict(id=row['id'],kind=row.get('kind','Measurement'),valid=row.get('valid',True),
                    invalid_reason=row.get('invalid_reason'),
                    payload={k:p[k] for k in ('method','region_id','target_ref','status') if k in p},
                    full_record_query=row.get('full_record_query')))
        current_payload['measurements']=compact_meas
        compact_hyps=[]
        for row in current_payload.get('target_hypotheses',[]):
            p=row.get('payload',{})
            if not row.get('valid',True):
                compact_hyps.append(dict(id=row['id'],kind=row.get('kind','ObjectHypothesis'),valid=False,
                    invalid_reason=row.get('invalid_reason'),
                    payload={k:p[k] for k in ('name','object','part','label') if k in p},
                    full_record_query=row.get('full_record_query')))
            elif p.get('origin')=='neutral_scene_description_v1' and row['id'] not in protected_ids:
                compact_hyps.append(dict(id=row['id'],kind=row.get('kind','ObjectHypothesis'),valid=True,
                    observation_ids=row.get('observation_ids',[]),
                    payload={k:p[k] for k in ('name','label','mounting_location','camera_id','box_normalized_999','origin') if k in p},
                    full_record_query=row.get('full_record_query')))
            else:
                transform=p.get('coordinate_transform')
                if isinstance(transform,dict):
                    p['coordinate_transform']={k:v for k,v in transform.items() if k in {
                        'box','coordinate_space','source_coordinate_space','image_size','observation_id'}}
                if isinstance(p.get('description'),str) and len(p['description'])>200:
                    p['description']=p['description'][:200]+' [full description: world.query]'
                compact_hyps.append(row)
        current_payload['target_hypotheses']=compact_hyps
        for list_key in ('execution_history','search_memory'):
            items=current_payload.get(list_key,[])
            if len(items)>4:
                head=[]
                for row in items[:-4]:
                    p=row.get('payload',{})
                    brief={k:p[k] for k in ('operation','question','attempted_motion','issue') if k in p}
                    if isinstance(p.get('result'),dict):
                        brief['result']={k:p['result'][k] for k in ('ok','reason','steps') if k in p['result']}
                    head.append(dict(id=row['id'],kind=row.get('kind'),valid=row.get('valid',True),
                        payload=brief,full_record_query=row.get('full_record_query')))
                current_payload[list_key]=head+items[-4:]
        current_payload['projection_omissions']='Older cell source/stdout, invalidated/older records, verbose scene-inventory fields and older cross-view details compacted; active identities, uncertainties, current diagnostic and visual evidence retained. Query world.execution/world.query.'
        keep[-1]['content'][0]['text']=json.dumps(current_payload)
        omitted_galleries+=strip_galleries(keep)
        estimate=estimate_tokens(keep)
    if estimate['estimated_tokens']>30000:
        # Second pass: compact older non-pinned dialogue turns (keep last 4 + pinned intact).
        recent_keep=set(i for i,_ in indexed[-4:])|selected_set|{i for i,n in assistant_round.items() if n in live_function_rounds}
        compacted=[]
        for i,m in indexed:
            if i in recent_keep:
                compacted.append(deepcopy(m))
            elif m.get('role')=='assistant':
                compacted.append(code_summary(i,m))
            else:
                compacted.append(feedback_message(m,keep_images=False,text_cap=160))
        keep=[keep[0],keep[1]]+compacted+[keep[-1]]
        omitted_galleries=strip_galleries(keep) or omitted_galleries
        estimate=estimate_tokens(keep)
    if estimate['estimated_tokens']>30000:
        # Preserve the chronological work ledger even if essential evidence does
        # not fit. Caller reports insufficient budget rather than silent amnesia.
        compacted=[]
        for i,m in indexed:
            if m.get('role')=='assistant':
                compacted.append(deepcopy(m) if i>=current-2 or assistant_round.get(i) in live_function_rounds else code_summary(i,m))
            else:compacted.append(feedback_message(m,keep_images=i in selected_set,text_cap=800 if i in selected_set or i==current-1 else 160))
        # keep[-1] already carries all current cameras; drop stale initial images from keep[1] if still over budget.
        init_msg=feedback_message(keep[1],keep_images=False,text_cap=600)
        keep=[keep[0],init_msg]+compacted+[keep[-1]]
        omitted_galleries=strip_galleries(keep) or omitted_galleries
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
        optional_candidate_galleries_omitted=omitted_galleries,
        assistant_cells_preserved=sum(m.get('role')=='assistant' for m in keep),
        code_omissions=[{'round_number':n,'method':'world.execution'} for n in sorted(omitted_code_rounds)
            if any(m.get('role')=='assistant' and f'# (Earlier round {n} code omitted' in str(m.get('content')) for m in keep)],
        historical_feedback_omissions=[{'round_number':n,'fields':fields,'method':'world.execution'}
            for n,fields in historical_feedback_omissions.items()],
        inactive_region_ids=list(dict.fromkeys(r for i in region_feedback if i not in selected for r in regions.get(i,[])
            if r not in {uid for j in selected for uid in regions.get(j,[])})),
        active_region_rule='latest visual-review cell; display multiple candidates together for comparison; redisplay older candidates before binding',
        pinned_feedback_indices=selected,visible_region_ids=[r for i in selected for r in regions.get(i,[])],retained_context_index=current,text_characters=chars,
        retained_record_ids=sorted(retained),omitted_archived_record_ids=sorted(historical-retained),
        omission_reason='replaced repeated snapshots with current source-linked summaries; full archive unchanged',
        omitted_message_count=len(archive)-len(keep),history_access='world.query and world.execution',
        token_count_kind='provider usage is authoritative; text characters are not tokens')
