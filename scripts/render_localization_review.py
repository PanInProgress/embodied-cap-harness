"""Render actual raw/VLM/SAM artifacts and planner verdicts, including failures."""
import json
from pathlib import Path
from PIL import Image,ImageDraw


def render(run_dir):
    root=Path(run_dir);out=root/'localization_review';out.mkdir(exist_ok=True)
    reviews={}
    for path in sorted(root.glob('round_*/decision.json')):
        decision=json.loads(path.read_text(encoding='utf-8')).get('search_decision') or {}
        review=decision.get('mask_review')
        if review:reviews[review['candidate_id']]=review
    paths=[]
    for path in sorted((root/'world'/'localization').glob('*/result.json')):
        result=json.loads(path.read_text(encoding='utf-8')); rows=[]
        for view in result.get('views',[]):
            folder=Path(view['artifact_dir'])
            if not folder.exists():folder=path.parent/Path(view['artifact_dir']).name
            images=[]
            for name in ('raw','vlm_boxes','sam_overlay'):
                p=folder/(name+'.png')
                images.append(Image.open(p).convert('RGB') if p.is_file() else Image.new('RGB',(640,480),'#333333'))
            rows.append((view,images))
        if not rows:continue
        canvas=Image.new('RGB',(1920,80+510*len(rows)),'white');draw=ImageDraw.Draw(canvas)
        goal=result['current_goal'];review=reviews.get(result['candidate_id'],{})
        draw.text((8,6),root.name,fill='black')
        draw.text((8,24),goal['object']+' / '+goal['part'],fill='black')
        draw.text((8,42),'SAM result: '+result['status']+' | contextual mask verdict: '+review.get('verdict','not yet reviewed'),fill='black')
        for index,(view,images) in enumerate(rows):
            y=80+index*510
            for col,(label,image) in enumerate(zip(('Raw RGB','VLM object yellow / part red','SAM actual masks'),images)):
                draw.text((col*640+6,y),view['camera_id']+' | '+label,fill='black')
                canvas.paste(image.resize((640,480)),(col*640,y+22))
        target=out/(result['candidate_id']+'.png');canvas.save(target);paths.append(str(target))
    return paths


if __name__=='__main__':
    import sys
    print(json.dumps(render(sys.argv[1]),ensure_ascii=False))
