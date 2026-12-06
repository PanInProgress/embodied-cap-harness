"""Separate task-entity review of a proposed part, before 3-D authorization."""
import base64
import io
import json
import os
import requests
from PIL import Image,ImageDraw
from embodied_cap_harness.planning.llm_planner import API,MODEL


def review_identity(frame,description,box,parent_box,audit=None):
    image=Image.fromarray(frame.rgb).copy();draw=ImageDraw.Draw(image)
    w,h=image.size
    for bounds,color,label in [(parent_box,'yellow','PROPOSED PARENT'),(box,'red','PROPOSED PART')]:
        xy=[round(float(v)*s) for v,s in zip(bounds,[w,h,w,h])]
        draw.rectangle(xy,outline=color,width=2)
        draw.text((xy[0],max(0,xy[1]-12)),label,fill=color,stroke_width=1,stroke_fill='black')
    data=io.BytesIO();image.save(data,format='PNG')
    prompt=('Independently audit a proposed task target; the proposal may be WRONG. '
        'Task-specific target: '+description+'. Red is proposed part, yellow is proposed parent. '
        'Is the yellow parent ACTUALLY the specific task object, and red its own visible part? '
        'A knob can lie on its own panel yet belong to an adjacent CLOSED drawer while the '
        'task asks for a different OPEN drawer. Do not accept that. Check the actual scene, '
        'opening, protruding front, contents and neighbouring panels; do not trust the proposal text. '
        'If the requested part is outside the image, reject the visible substitute. '
        'Return one JSON object {"status":"verified|not_target|insufficient",'
        '"reason":"specific visual evidence distinguishing the parent from neighbours",'
        '"view_need":"what viewpoint would resolve missing evidence"}. '
        'Use verified only when BOTH identity and part ownership are visually supported. '
        'This is visual evidence, not simulator ground truth.')
    raw=None;http_status=None;failure_type=None;failure_detail=None;key='';transport_errors=[]
    try:
        key=os.environ['DASHSCOPE_API_KEY'].strip()
        payload=dict(model=MODEL,enable_thinking=False,max_tokens=600,response_format={'type':'json_object'},
            messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':'data:image/png;base64,'+base64.b64encode(data.getvalue()).decode()}),dict(type='text',text=prompt)])])
        for attempt in range(2):
            try:
                response=requests.post(API,headers={'Authorization':'Bearer '+key},timeout=(8,40),json=payload)
                break
            except (requests.ConnectionError,requests.Timeout) as error:
                transport_errors.append(type(error).__name__)
                if attempt:raise
        http_status=response.status_code
        response.raise_for_status();raw=response.json()['choices'][0]['message']['content']
        result=json.loads(raw)
        if (not isinstance(result,dict) or result.get('status') not in {'verified','not_target','insufficient'}
                or not isinstance(result.get('reason'),str) or not result['reason'].strip()):
            raise ValueError('invalid_identity_review')
    except (requests.RequestException,ValueError,TypeError,KeyError,IndexError) as error:
        failure_type=type(error).__name__
        failure_detail=(str(error).replace(key,'[redacted]') if key else str(error))[:240]
        result=dict(status='backend_error',reason='identity_review_unavailable',view_need='')
    if audit:audit(dict(observation_id=frame.observation_id,kind='task_entity_identity_review',
        description=description,prompt=prompt,raw_response=raw,result=result,
        http_status=http_status,failure_type=failure_type,failure_detail=failure_detail,
        transport_errors=transport_errors))
    return result
