"""Archive completed development evidence, with no inference or robot execution."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def archive(root, destination):
    root=Path(root).resolve();destination=Path(destination).resolve()
    if not (root/'environment_after.json').is_file():
        raise ValueError('batch not closed; do not archive partial evidence as complete')
    audit=[]
    for run in sorted((root/'outputs/localization').glob('*seed*')):
        report=json.loads((run/'run.json').read_text())
        review=json.loads((run/'independent_truth/review.json').read_text())
        errors=[]
        for result in sorted(run.glob('round_*/cell_result.json')):
            cell=json.loads(result.read_text())
            if not cell.get('ok'):errors.append(dict(round=result.parent.name,
                error=cell.get('error'),diagnostic=cell.get('diagnostic')))
        requests=report.get('model_requests',[])
        ratios=[r['estimate']['estimated_tokens']/r['usage']['prompt_tokens'] for r in requests
            if r.get('estimate',{}).get('estimated_tokens') and r.get('usage',{}).get('prompt_tokens')]
        audit.append(dict(run=run.name,status=report.get('status'),errors=errors,
            candidates=review.get('candidate_reviews',[]),publications=review.get('published_bindings',[]),
            token_usage=report.get('token_usage_summary'),
            models=sorted({r.get('reported_model','unknown') for r in requests}),
            model_requests=requests,
            estimation_ratios=ratios,request_count=len(requests),
            unknown_cost_attempts=[a for a in report.get('model_attempts',[])
                if a.get('cost')=='unknown_until_usage']))
    (root/'review_audit.json').write_text(json.dumps(audit,indent=2))
    selected=[p for p in root.glob('*.json')]+[p for p in root.glob('*.log')]
    output=root/'outputs/localization'
    selected+=list(output.glob('*.json'))
    for run in output.glob('*seed*'):
        selected+=[p for p in run.glob('*.json') if p.name!='conversation.json']+list(run.glob('round_*/cell.py'))
        selected+=list(run.glob('independent_truth/*.json'))+list(run.glob('independent_review/*.png'))
    selected=sorted(set(p for p in selected if p.is_file()))
    with tarfile.open(destination,'w:gz') as bundle:
        for path in selected:bundle.add(path,arcname=path.relative_to(root).as_posix())
    return dict(archive=str(destination),bytes=destination.stat().st_size,
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),runs=len(audit),files=len(selected),
        raw_evidence_location=str(root/'outputs/localization'),
        scope='review archive; complete world and image blobs remain in immutable cloud batch')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root');parser.add_argument('destination')
    args=parser.parse_args();print(json.dumps(archive(args.root,args.destination)))
