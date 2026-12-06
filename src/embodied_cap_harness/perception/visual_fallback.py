"""Single-target visual grounding with explicit format and identity outcomes."""
import base64
import hashlib
import io
import json
import os
import time
import numpy as np
import requests
from PIL import Image
from embodied_cap_harness.planning.llm_planner import API,MODEL

class ProposalFormatError(ValueError):
    pass

def parse_proposal(content,width,height):
    text=content.strip()
    if text.startswith(chr(96)*3) and text.endswith(chr(96)*3):
        text=chr(10).join(text.splitlines()[1:-1])
    try:data=json.loads(text)
    except (ValueError,TypeError) as error:raise ProposalFormatError('invalid_json') from error
    if isinstance(data,list):
        if len(data)!=1:raise ProposalFormatError('expected_one_object_received_'+str(len(data))+'_items')
        data=data[0]
    if not isinstance(data,dict):raise ProposalFormatError('expected_object')
    status=data.get('status')
    if status=='ambiguous':
        if not isinstance(data.get('reason'),str) or not data['reason'].strip():
            raise ProposalFormatError('ambiguous_requires_visual_reason')
        return None,'vlm_identity_ambiguous'
    if status=='not_found':return None,'no_visual_match'
    if status not in (None,'found'):raise ProposalFormatError('unknown_status')
    if 'box' in data:
        box=data['box'];scale=data.get('coordinate_scale','normalized_0_1')
    elif 'bbox_2d' in data and MODEL=='qwen3.8-flash':
        box=data['bbox_2d'];scale=data.get('coordinate_scale','normalized_0_1000')
    else:raise ProposalFormatError('missing_box')
    if box is None:
        if status=='found':raise ProposalFormatError('found_requires_box')
        return None,'no_visual_match'
    try:box=np.asarray(box,dtype=float)
    except (TypeError,ValueError) as error:raise ProposalFormatError('non_numeric_box') from error
    if box.shape!=(4,) or not np.all(np.isfinite(box)):raise ProposalFormatError('box_requires_four_finite_values')
    if scale=='normalized_0_1000':box=box/1000.
    elif scale=='pixels':box=box/[width,height,width,height]
    elif scale!='normalized_0_1':raise ProposalFormatError('unknown_coordinate_scale')
    if np.any(box<0) or np.any(box>1) or np.any(box[:2]>=box[2:]):
        raise ProposalFormatError('box_out_of_bounds_or_reversed')
    return box.tolist(),'proposed'

def parse_parent_box(raw,width=640,height=480):
    text=raw.strip()
    if text.startswith(chr(96)*3) and text.endswith(chr(96)*3):text=chr(10).join(text.splitlines()[1:-1])
    try:data=json.loads(text)
    except (ValueError,TypeError) as error:raise ProposalFormatError('invalid_parent_json') from error
    if isinstance(data,list) and len(data)==1:data=data[0]
    if not isinstance(data,dict) or 'parent_box' not in data:raise ProposalFormatError('found_part_requires_parent_box')
    return parse_proposal(json.dumps(dict(status='found',box=data['parent_box'],
        coordinate_scale=data.get('coordinate_scale','normalized_0_1000' if 'bbox_2d' in data and 'box' not in data else 'normalized_0_1'))),width,height)[0]


def propose_box(frame,description,audit=None,require_parent=False):
    key=os.environ.get('DASHSCOPE_API_KEY','').strip()
    if not key or frame.rgb is None:return None,'vlm_unavailable'
    image=Image.fromarray(frame.rgb);buffer=io.BytesIO();image.save(buffer,format='PNG')
    encoded=base64.b64encode(buffer.getvalue()).decode('ascii')
    prompt=(
        f'Ground exactly ONE target described as {description!r} in observation {frame.observation_id}. '
        f'Image size is {image.width} pixels wide by {image.height} high. '
        'Use the description to distinguish the intended object and its requested PART. '
        'For a requested handle/knob select that part, not its whole panel; for a requested '
        'front panel/pushing surface select the actual front face, not a knob or drawer interior. '
        'Never substitute contents, an oven handle, neighbouring cabinet knobs or robot arm. '
        'Do not invent an occluded target. '
        'If exactly one candidate satisfies the visual evidence, choose it. If there are genuinely '
        'multiple indistinguishable candidates, explicitly report ambiguous with a visual reason. '
        'Do NOT return a list of detections. Return ONE JSON OBJECT using this schema: '
        '{"status":"found|not_found|ambiguous","box":[xmin,ymin,xmax,ymax] or null,'
        '"coordinate_scale":"normalized_0_1000","reason":"brief visual evidence"}. '
        'Coordinates must be relative to the FULL image, between 0 and 1000 on EACH axis; xmin<xmax, ymin<ymax. '
        'For example, image centre is [500,500]; do not label these values normalized_0_1. '
        'For not_found or ambiguous set box=null. Return no markdown.'
    )
    image_part={'type':'image_url','image_url':{'url':'data:image/png;base64,'+encoded}}
    if require_parent:
        prompt+=' For a found drawer part ALSO return parent_box in the SAME coordinate_scale. '
        prompt+='parent_box must enclose ONLY the FRONT FACE of the specific drawer described in the target context, preserving its open/closed state and distinguishing contents if provided; not its interior, whole cabinet, or a neighbouring drawer. '
        prompt+='First identify that particular front face, then the requested part. A visible knob on an adjacent panel is not this target. '
        prompt+='If the requested part itself is outside the image or occluded, return not_found with box=null; do not substitute another part. For a front-face target box and parent_box may coincide. parent_box is a required four-number box for found.'
    messages=[{'role':'user','content':[image_part,{'type':'text','text':prompt}]}]
    transport_retries=format_repairs=0
    for attempt in range(3):
        started=time.perf_counter();raw=None;http_status=None;format_error=None
        try:
            response=requests.post(API,headers={'Authorization':'Bearer '+key},timeout=(8,40),
                json={'model':MODEL,'enable_thinking':False,'response_format':{'type':'json_object'},
                      'max_tokens':768,'messages':messages})
            http_status=response.status_code;response.raise_for_status()
            raw=response.json()['choices'][0]['message']['content']
            try:
                box,reason=parse_proposal(raw,image.width,image.height)
                if box is not None and require_parent:parse_parent_box(raw,image.width,image.height)
            except ProposalFormatError as error:
                format_error=str(error);box=None;reason='vlm_format_error'
        except requests.Timeout:box,reason=None,'vlm_timeout'
        except requests.HTTPError as error:box,reason=None,'vlm_http_'+str(error.response.status_code if error.response is not None else 'unknown')
        except requests.RequestException:box,reason=None,'vlm_connection_error'
        except (ValueError,TypeError,KeyError,IndexError):box,reason=None,'vlm_invalid_response'
        if audit is not None:
            audit(dict(observation_id=frame.observation_id,description=description,model=MODEL,
                image_sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),image_size=[image.width,image.height],
                attempt=attempt+1,prompt=prompt,raw_response=raw,http_status=http_status,
                result_reason=reason,format_error=format_error,seconds=time.perf_counter()-started,
                repair=format_repairs>0,transport_retry=transport_retries>0))
        if format_error is None:
            if reason in {'vlm_connection_error','vlm_timeout'} and transport_retries==0 and attempt<2:
                transport_retries+=1;continue
            return box,reason
        if format_repairs==0 and attempt<2:
            format_repairs+=1
            messages.extend([{'role':'assistant','content':raw},
                {'role':'user','content':'Your output violated the response schema: '+format_error+
                 '. Reinspect the SAME image. Return exactly one schema object. Select one target only if '
                 'the visual evidence supports it; otherwise use status=ambiguous or not_found with reason. '
                 'Do not arbitrarily select the first candidate. Use coordinate_scale=normalized_0_1000 '
                 'with values in [0,1000], for BOTH box and parent_box. Never mislabel integer-thousand coordinates normalized_0_1.'}])
        else:return None,'vlm_format_error'
    return None,'vlm_format_error'
