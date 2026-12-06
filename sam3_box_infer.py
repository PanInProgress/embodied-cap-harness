"""Convert VLM-proposed pixel boxes to SAM3 masks in the GPU worker."""
import argparse
import os
import json

import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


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
        import builtins
        processor=getattr(builtins,'_harness_sam_processor',None)
        if processor is None:
            model = build_sam3_image_model(
                checkpoint_path=os.environ['SAM3_CHECKPOINT'],load_from_HF=False)
            processor = Sam3Processor(model)
            builtins._harness_sam_processor=processor
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(image)
            for index, detection in enumerate(detections["detections"]):
                x1, y1, x2, y2 = np.clip(
                    detection["xyxy_pixels"], 0, [width, height, width, height]
                )
                if x2 <= x1 or y2 <= y1:
                    continue
                processor.reset_all_prompts(state)
                box = [(x1+x2)/(2*width), (y1+y2)/(2*height),
                       (x2-x1)/width, (y2-y1)/height]
                result = processor.add_geometric_prompt(box, True, state)
                for mask, score in zip(result["masks"], result["scores"]):
                    masks.append(mask.cpu().numpy().reshape(height, width))
                    indices.append(index)
                    scores.append(float(score))
    np.savez_compressed(args.output, masks=np.asarray(masks, dtype=bool).reshape(-1,height,width),
                        detection_indices=np.asarray(indices, dtype=int), scores=scores)
    print(json.dumps({"detections": len(detections["detections"]), "masks": len(masks)}))


if __name__ == "__main__":
    main()
