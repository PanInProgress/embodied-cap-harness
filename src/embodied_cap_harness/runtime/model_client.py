"""Bounded inference retries; no Python or robot operation is replayed here."""
import time
import requests
from .command_executor import command_checkpoint


def transport_failure(error):
    if isinstance(error,requests.ReadTimeout):return 'read_timeout'
    if isinstance(error,requests.ConnectTimeout):return 'connect_timeout'
    # Classify nested urllib3/OS DNS causes without logging request contents.
    detail=str(error).lower()
    if any(term in detail for term in ('nameresolutionerror','getaddrinfo','name or service not known',
                                      'temporary failure in name resolution','nodename nor servname')):
        return 'dns_failure'
    return 'connection_error' if isinstance(error,requests.ConnectionError) else 'timeout'


def complete(endpoint,key,payload,attempts,*,post=None,sleep=time.sleep,checkpoint=command_checkpoint,request_id=None,purpose=None,trace=None):
    post=post or requests.post
    for attempt in range(4):
        checkpoint();started=time.monotonic()
        entry=dict(attempt=attempt+1,outcome='pending',cost='unknown_until_usage')
        if request_id is not None:entry.update(request_id=request_id,purpose=purpose)
        attempts.append(entry)
        if trace:trace.attempt('started',entry)
        try:
            response=post(endpoint,headers={'Authorization':'Bearer '+key},json=payload,timeout=(10,120))
            entry.update(http_status=response.status_code)
            if trace and response.status_code>=400:
                try:error_body=response.json()
                except (ValueError,AttributeError):error_body={'text':getattr(response,'text','unavailable')}
                trace.write('requests/'+request_id+'/attempt_'+str(attempt+1)+'_response.json',
                    dict(http_status=response.status_code,body=error_body))
            if response.status_code in {429,502,503,504} and attempt<3:
                entry['outcome']='retryable_http'
            else:
                response.raise_for_status();body=response.json()
                if trace:trace.response(request_id,body)
                checkpoint()
                entry.update(outcome='received',usage=body.get('usage'),
                    cost='known_from_usage' if body.get('usage') else 'unknown_until_usage')
                return body
        except (requests.ConnectionError,requests.Timeout) as error:
            entry.update(outcome=transport_failure(error),error_type=type(error).__name__)
            if attempt==3:raise
        except BaseException:
            entry['outcome']='terminal_error';raise
        finally:
            entry['elapsed_seconds']=time.monotonic()-started
            if trace:trace.attempt('finished',entry)
        checkpoint()
        # Check cancellation during backoff rather than sleeping a whole 8s.
        for _ in range(2*(2**attempt)*5):checkpoint();sleep(.2)
