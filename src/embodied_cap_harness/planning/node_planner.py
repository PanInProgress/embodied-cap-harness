"""Typed task-graph and direct code-policy generation for one ready node."""
import base64
import json
import os
import time

import requests

from embodied_cap_harness.planning.llm_planner import API, MODEL, PRIMITIVE_DOC
from embodied_cap_harness.planning.task_graph import EFFECTS


def plan_node(instruction, world, feedback, graph, images, candidates, routes, record,image_labels=None):
    from embodied_cap_harness.planning.planner_prompts import build, REPAIR
    prompt_mode, prompt = build(instruction, world, feedback, graph, EFFECTS,
                                PRIMITIVE_DOC, candidates, routes)
    key = os.environ["DASHSCOPE_API_KEY"].strip()
    if image_labels is not None and len(image_labels)!=len(images):raise ValueError('image labels must match images')
    image_parts=[dict(type='text',text='Task: '+instruction+'\nEach image below has an adjacent evidence label. Historical views guide direction selection, not current motion permission.')]
    for index,i in enumerate(images):
        label=image_labels[index] if image_labels is not None else dict(view_index=index)
        image_parts.extend([dict(type='text',text='VIEW '+json.dumps(label,ensure_ascii=False)),
            {"type":"image_url","image_url":{"url":"data:image/jpeg;base64," + base64.b64encode(i).decode("ascii")}}])
    last_error = ""
    previous_response = ""
    validation_errors = []
    schema_failures=transport_failures=0
    for attempt in range(1, 6):
        if schema_failures>=3 or transport_failures>=3:break
        request = prompt if not last_error else prompt + '\n' + REPAIR.substitute(
            error=last_error, response=previous_response)
        row = {"attempt":attempt, "model":MODEL, "image_count":len(images), "prompt":request,
               "image_labels":image_labels,
               "prompt_version":"12-contextual-three-state", "prompt_mode":prompt_mode if not last_error else "repair"}
        start = time.monotonic()
        try:
            response = requests.post(API, headers={"Authorization":"Bearer " + key}, timeout=(8,40),
                                     json={"model":MODEL, "messages":[{"role":"user","content":image_parts + [{"type":"text","text":request}]}],
                                           "enable_thinking":False,"max_tokens":3300,"response_format":{"type":"json_object"}})
            row["http_status"] = response.status_code
            response.raise_for_status()
            body = response.json()
            row["usage"] = body.get("usage")
            row["response"] = body["choices"][0]["message"]["content"]
            previous_response = row['response']
            reply = json.loads(row["response"])
            if not isinstance(reply,dict):
                raise ValueError('response must be a JSON object, not a list')
            for summary in ('decision_summary','revision_summary'):
                if not isinstance(reply.get(summary),str) or not reply[summary].strip():
                    reply[summary] = ('No graph changes stated.' if summary=='revision_summary'
                                      else 'Execute the selected pending subgoal.')
                reply[summary]=reply[summary][:500]
            from embodied_cap_harness.runtime.python_policy import validate
            source = validate(reply.get('policy_python'), candidates, routes)
            previous=getattr(graph,'previous_policy',None)
            if previous and getattr(graph,'recent',{}).get('reason_code') in {'local_search_incomplete','policy_api_contract_error'}:
                import ast
                if ast.dump(ast.parse(source))==ast.dump(ast.parse(previous)):
                    raise ValueError('This is the SAME failed policy, ignoring concrete feedback. Change the actual search branch: use relevant unsearched views or a checked viewpoint motion, or report a concrete missing capability. Do not replay identical cached recognition.')
            # Validate graph structure independently; actual acceptance is
            # checked after executing the model-written source.
            nodes, _ = graph.validate(reply,candidates,routes)
            if prompt_mode=='node_policy' and getattr(graph,'nodes',None) is not None and nodes!=graph.nodes:
                raise ValueError('Same-node policy continuation must preserve ALL task nodes exactly. Change only policy_python; semantic graph changes require explicit revision mode.')
            from embodied_cap_harness.planning.task_graph import node_type
            active=reply.get('active_node')
            cfg = {"policy_python":source}
            if active in nodes and node_type(nodes[active]) in {'locate','recover'}:
                from embodied_cap_harness.contracts.search_decision import validate_decision
                labels=image_labels or []
                current_ids=[label['observation_id'] for label in labels if label.get('kind')=='CURRENT']
                history_ids=[label['observation_id'] for label in labels if label.get('kind')=='HISTORICAL_SEARCH']
                shown={label['candidate_id'] for label in labels if label.get('kind')=='GROUNDING_FEEDBACK'}
                decision=validate_decision(reply.get('search_decision'),current_ids,
                    previous=getattr(graph,'search_goals',{}).get(active),historical_ids=history_ids,candidates=shown)
                cfg['search_decision']=reply['search_decision']=decision
            row['active_node']=active
            row["accepted"] = True
        except requests.RequestException as exc:
            # Network failures carry no new model response. Retrying them
            # must not replace schema feedback or fabricate a format repair.
            transport_failures+=1
            error=str(exc).replace(key,'[redacted]')[:500] if key else 'missing API key'
            validation_errors.append(error)
            row.update(accepted=False,error=error,failure_category='transport')
        except (SyntaxError, ValueError, TypeError, IndexError, KeyError) as exc:
            schema_failures+=1
            last_error = str(exc).replace(key,"[redacted]")[:500] if key else "missing API key"
            validation_errors.append(last_error)
            row.update(accepted=False,error=last_error,failure_category='schema')
        row["seconds"] = round(time.monotonic()-start,3)
        record(row)
        if row["accepted"]:
            return reply,nodes,cfg
    raise RuntimeError("Node planner failed; validation history: " +
                       json.dumps(validation_errors, ensure_ascii=False))

