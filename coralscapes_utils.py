"""CoralscapesV2 SegFormer inference and the official legacy 39-class palette."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_ID = "EPFL-ECEO/segformer-b5-finetuned-coralscapesv2-1024-1024"
MODEL_REVISION = "c61183ec41b40a660491ea90babf54ff40b673dd"

METADATA = Path(__file__).parent / "labels"
ID_TO_LABEL = {
    int(key): label
    for key, label in json.loads((METADATA / "id2label.json").read_text(encoding="utf-8")).items()
}
LABEL_TO_ID = {label: key for key, label in ID_TO_LABEL.items()}
LABEL_TO_COLOR = json.loads((METADATA / "label2color.json").read_text(encoding="utf-8"))
COLORS = np.zeros((len(ID_TO_LABEL) + 1, 3), dtype=np.uint8)
for class_id, label in ID_TO_LABEL.items():
    COLORS[class_id] = LABEL_TO_COLOR[label]

EXCLUDED_IDS = [0] + [
    LABEL_TO_ID[name] for name in ("background", "fish", "human")
]
# Preserve the label dictionaries used by callers of the original demo.
class_to_id = LABEL_TO_ID
id_to_class = ID_TO_LABEL
colors = {class_id: COLORS[class_id] for class_id in ID_TO_LABEL}


class Segmenter:
    def __init__(self, device="auto"):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        elif ((device == "cuda" and not torch.cuda.is_available())
              or (device == "mps" and not torch.backends.mps.is_available())):
            raise RuntimeError(f"PyTorch cannot use {device.upper()} here. Try --device cpu.")

        print(f"Loading CoralscapesV2 SegFormer on {device.upper()}...", flush=True)
        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, backend="pil",
            do_resize=True, size={"height": 768, "width": 1376},
        )
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION,
        ).to(device).eval()
        if self.model.config.num_labels != len(COLORS):
            raise RuntimeError("The checkpoint does not match the legacy 39-class palette.")

        self.device = device
        self.torch = torch

    def __call__(self, image, do_not_predict_background=False):
        inputs = self.processor(image.convert("RGB"), return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            if do_not_predict_background:
                outputs.logits[:, LABEL_TO_ID["background"]] = outputs.logits.amin() - 1
            # Upsample the logits at inference resolution to bound memory on large photos.
            labels = self.processor.post_process_semantic_segmentation(
                outputs, target_sizes=[inputs.pixel_values.shape[-2:]],
            )[0]
        mask = Image.fromarray(labels.to(self.torch.uint8).cpu().numpy())
        return np.asarray(mask.resize(image.size, Image.Resampling.NEAREST))


@lru_cache(maxsize=1)
def _default_segmenter():
    return Segmenter()


def segment(image, do_not_predict_background=False):
    """Return one legacy Coralscapes class ID per image pixel."""
    return _default_segmenter()(image, do_not_predict_background)
