"""Post-episode SAM interface comparison using unchanged recorded RGB and boxes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def replay(root,output):
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if not (root/'environment_after.json').exists():raise ValueError('requires closed batch')
    import os,torch
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from embodied_cap_harness.workers.sam3_box_infer import predict_boxes
    model=build_sam3_image_model(checkpoint_path=os.environ['SAM3_CHECKPOINT'],
        load_from_HF=False,enable_inst_interactivity=True)
    processor=Sam3Processor(model);results=[]
    for run in sorted((root/'outputs/localization').glob('*seed*')):
        # First recorded inference per scene, chosen without inspecting CAD or purity.
        sources=sorted(run.glob('workbench/*/boxes.json'),key=lambda p:p.stat().st_mtime_ns)
        if not sources:continue
        source=sources[0];metadata=json.loads(source.read_text())
        image=Image.open(source.parent/'raw.png').convert('RGB');rgb=np.asarray(image)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            state=processor.set_image(image)
            masks,indices,scores=predict_boxes(processor,state,metadata['detections'],image.width,image.height)
        dest=output/run.name;dest.mkdir()
        np.savez_compressed(dest/'instance_masks.npz',masks=np.asarray(masks),scores=scores,detection_indices=indices)
        with np.load(source.parent/'masks.npz') as original:old=original['masks'].copy()
        box=metadata['detections'][0]['xyxy_pixels'];x1,y1,x2,y2=box
        yy,xx=np.indices(rgb.shape[:2]);inside=(xx>=x1)&(xx<x2)&(yy>=y1)&(yy<y2)
        comparisons=[]
        for mode,collection in [('concept',old),('instance',masks)]:
            for index,mask in enumerate(collection):
                mask=np.asarray(mask,bool);overlay=rgb.copy();overlay[mask]=(rgb[mask]*.5+[0,127,0]).astype(np.uint8)
                canvas=Image.fromarray(overlay);draw=ImageDraw.Draw(canvas);draw.rectangle(box,outline='magenta',width=2)
                path=dest/(mode+'_'+str(index)+'.png');canvas.save(path)
                comparisons.append(dict(mode=mode,index=index,area=int(mask.sum()),
                    fraction_inside_prompt=float((mask&inside).sum()/max(1,mask.sum())),image=str(path)))
        results.append(dict(run=run.name,source_boxes=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            rgb_sha256=hashlib.sha256((source.parent/'raw.png').read_bytes()).hexdigest(),
            original_pixel_box=box,comparisons=comparisons))
    (output/'report.json').write_text(json.dumps(dict(scope='read-only API comparison; unchanged Agent boxes; no semantic correctness certification',
        results=results),indent=2))
    print(json.dumps(dict(runs=len(results),report=str(output/'report.json'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root');parser.add_argument('output')
    args=parser.parse_args();replay(args.root,args.output)
