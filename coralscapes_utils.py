"""CoralscapesV2 ViT-L inference and the official legacy 39-class palette."""

from functools import lru_cache
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_ID = "EPFL-ECEO/coralscapesv2-dinov3-vitl-lora-dpt"
MODEL_REVISION = "4256e2c9b5df59b26540a1603b2133e42d0c221b"
ENCODER_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"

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

ACCESS_HELP = (
    f"Request access at https://huggingface.co/{ENCODER_ID}, "
    "then run `uv run --locked hf auth login` using a token with read access."
)


def check_encoder_access():
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    try:
        hf_hub_download(ENCODER_ID, "config.json")
    except GatedRepoError as error:
        raise RuntimeError(ACCESS_HELP) from error


class Segmenter:
    def __init__(self, device="auto"):
        import torch
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError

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

        print(f"Loading the CoralscapesV2 ViT-L model on {device.upper()}...", flush=True)
        try:
            for filename in ("config.json", "preprocessor_config.json", "coralscapes_hub_model.py"):
                hf_hub_download(MODEL_ID, filename, revision=MODEL_REVISION)
            root = Path(hf_hub_download(MODEL_ID, "model.safetensors", revision=MODEL_REVISION)).parent
            spec = importlib.util.spec_from_file_location(
                "coralscapes_hub_model", root / "coralscapes_hub_model.py",
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.model = module.Dinov3DPTSegmenter.from_pretrained(root).to(device).eval()
        except (GatedRepoError, OSError) as error:
            if isinstance(error, GatedRepoError) or "gated repo" in str(error).lower():
                raise RuntimeError(ACCESS_HELP) from error
            raise

        self.device = device
        self.torch = torch

    def __call__(self, image, do_not_predict_background=False):
        # Match the checkpoint's published single-pass resolution, then resize
        # the class IDs with nearest-neighbor sampling for projection.
        resized = image.convert("RGB").resize((1376, 768), Image.Resampling.BILINEAR)
        pixels = self.model.processor(
            images=resized, return_tensors="pt", do_resize=False,
        )["pixel_values"].to(self.device)
        with self.torch.inference_mode():
            logits = self.model(pixels)
            if logits.shape[1] != len(COLORS):
                raise RuntimeError("The checkpoint does not match the legacy 39-class palette.")
            if do_not_predict_background:
                logits[:, LABEL_TO_ID["background"]] = -self.torch.inf
            mask = logits.argmax(dim=1)[0].to(self.torch.uint8).cpu().numpy()
        return np.asarray(Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST))


@lru_cache(maxsize=1)
def _default_segmenter():
    return Segmenter()


def segment(image, do_not_predict_background=False):
    """Return one legacy Coralscapes class ID per image pixel."""
    return _default_segmenter()(image, do_not_predict_background)
