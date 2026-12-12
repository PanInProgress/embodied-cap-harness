"""Convert VLM-proposed pixel boxes to SAM3 masks in the GPU worker."""
import argparse
import os
import json

import numpy as np
from PIL import Image


def predict_boxes(processor,state,detections,width,height):
    """SAM instance segmentation: absolute pixel XYXY, never visual concept search."""
    masks,indices,scores=[],[],[]
    for index,detection in enumerate(detections):
        box=np.clip(np.asarray(detection['xyxy_pixels'],dtype=np.float32),
            0,[width,height,width,height]).astype(np.float32)
        if box.shape!=(4,) or not np.isfinite(box).all():raise ValueError('finite XYXY pixel box required')
        if box[2]<=box[0] or box[3]<=box[1]:continue
        predicted,quality,_=processor.model.predict_inst(state,box=box,multimask_output=True)
        for mask,score in zip(predicted,quality):
            mask=np.asarray(mask,dtype=bool)
            if mask.shape!=(height,width):raise ValueError('SAM instance mask dimensions mismatch')
            masks.append(mask);indices.append(index);scores.append(float(score))
    return masks,indices,scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detections")
    parser.add_argument("output")
    args = parser.parse_args()
    with open(args.detections, encoding="utf-8") as stream:
        detections = json.load(stream)
    image = Image.open(detections["image"]).convert("RGB")
    width, height = image.size
    masks, indices, scores = [], [], []
    if detections["detections"]:
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        import builtins
        processor=getattr(builtins,'_harness_sam_instance_processor',None)
        if processor is None:
            model = build_sam3_image_model(
                checkpoint_path=os.environ['SAM3_CHECKPOINT'],load_from_HF=False,enable_inst_interactivity=True)
            processor = Sam3Processor(model)
            builtins._harness_sam_instance_processor=processor
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(image)
            masks,indices,scores=predict_boxes(processor,state,detections['detections'],width,height)
    np.savez_compressed(args.output, masks=np.asarray(masks, dtype=bool).reshape(-1,height,width),
                        detection_indices=np.asarray(indices, dtype=int), scores=scores,
                        prompt_mode=np.array('instance_box_xyxy_pixels_v2'))
    print(json.dumps({"detections": len(detections["detections"]), "masks": len(masks)}))


if __name__ == "__main__":
    main()
