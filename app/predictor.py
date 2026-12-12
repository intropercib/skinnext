"""Stand-alone inference for the app: reads only app/models, no training code or runs/ folder."""

import json
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS_DIR = Path(__file__).resolve().parent / "models"

CLASS_NAMES = {
    "akiec": "actinic keratosis / Bowen disease", "bcc": "basal cell carcinoma",
    "bkl": "benign keratosis", "df": "dermatofibroma", "mel": "melanoma",
    "nv": "melanocytic nevus", "vasc": "vascular lesion",
}
DISCLAIMER = "Research prototype trained on HAM10000. Not a medical device and not a diagnosis."


class SkinNet(nn.Module):
    """Backbone, dropout and linear head; same layout as the training model."""

    def __init__(self, arch, n_classes):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0, global_pool="avg")
        self.drop = nn.Dropout(0.0)
        self.head = nn.Linear(self.backbone.num_features, n_classes)

    def forward(self, x):
        """Logits of shape (B, n_classes)."""
        return self.head(self.drop(self.backbone(x)))


def load_predictor(models_dir=MODELS_DIR):
    """Load the fold models and calibration from ``models_dir`` (written by posthoc.export_app_models).

    Returns:
        dict with models, device, classes, input size, normalisation and calibration values.
    """
    models_dir = Path(models_dir)
    meta_path = models_dir / "model.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found; run posthoc.export_app_models.run() first")
    with open(meta_path) as handle:
        meta = json.load(handle)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for name in meta["checkpoints"]:
        model = SkinNet(meta["arch"], len(meta["classes"]))
        model.load_state_dict(torch.load(models_dir / name, map_location="cpu", weights_only=True))
        models.append(model.to(device).eval())
    return {**meta, "models": models, "device": device, "prior": np.array(meta["prior"])}


def read_image(path):
    """RGB uint8 array of an image file."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prepare(predictor, image):
    """Resize to the model input and normalise; returns the resized picture and a (1, 3, H, W) tensor."""
    height, width = predictor["img_hw"]
    picture = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    mean = np.array(predictor["mean"], dtype=np.float32) * 255
    std = np.array(predictor["std"], dtype=np.float32) * 255
    array = (picture.astype(np.float32) - mean) / std
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None].to(predictor["device"])
    return picture, tensor


def d4_views(batch):
    """The 8 dihedral views of a batch: 4 rotations of the image and of its mirror."""
    return [torch.rot90(base, k, (2, 3)) for base in (batch, batch.flip(3)) for k in range(4)]


@torch.no_grad()
def model_logits(predictor, model, batch):
    """Logits of one model for one image, averaged over the D4 views when tta is on."""
    views = d4_views(batch) if predictor["tta"] else [batch]
    use_amp = predictor["device"].type == "cuda"
    outputs = []
    for view in views:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outputs.append(model(view).float())
    return torch.stack(outputs).mean(dim=0)[0]


def predict_fold_logits(predictor, image):
    """Raw logits of every fold model for one RGB uint8 image, array (n_models, n_classes)."""
    _, batch = prepare(predictor, image)
    return torch.stack([model_logits(predictor, model, batch) for model in predictor["models"]]).cpu().numpy()


def calibrated_probabilities(logits, temperature, tau, prior):
    """Softmax of (logits - tau * log prior) / temperature, row-wise."""
    adjusted = np.asarray(logits, dtype=np.float64)
    if tau != 0.0:
        adjusted = adjusted - tau * np.log(prior)
    scaled = adjusted / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def fold_probabilities(predictor, fold_logits, temperature=None):
    """Calibrated probabilities of each fold model, array (n_models, n_classes)."""
    temperature = predictor["temperature"] if temperature is None else temperature
    return calibrated_probabilities(fold_logits, temperature, predictor["tau"], predictor["prior"])


def probabilities(predictor, logits, temperature=None):
    """Calibrated probabilities of one image from ensemble logits of shape (1, n_classes).

    Returns:
        dict with probs (class -> probability), prediction and confidence.
    """
    temperature = predictor["temperature"] if temperature is None else temperature
    probs = calibrated_probabilities(logits, temperature, predictor["tau"], predictor["prior"])[0]
    best = int(probs.argmax())
    return {"probs": dict(zip(predictor["classes"], probs.tolist())), "prediction": predictor["classes"][best],
            "confidence": float(probs[best])}


def predict_image(predictor, image):
    """Calibrated probabilities of one image (file path or RGB uint8 array)."""
    if not isinstance(image, np.ndarray):
        image = read_image(image)
    logits = predict_fold_logits(predictor, image).mean(axis=0, keepdims=True)
    return probabilities(predictor, logits)


def grad_cam(model, batch, target_index):
    """Grad-CAM map in [0, 1] of one class for a (1, 3, H, W) batch, array (H, W)."""
    model.eval()
    batch = batch.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        features = model.backbone.forward_features(batch)
        features.retain_grad()
        logits = model.head(model.backbone.forward_head(features, pre_logits=True))
        model.zero_grad(set_to_none=True)
        logits[0, target_index].backward()
    weights = features.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * features).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=batch.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy()


def explain_image(predictor, image, target, fold=0):
    """Resized picture and the Grad-CAM map of class ``target`` from fold model ``fold``."""
    picture, batch = prepare(predictor, image)
    cam = grad_cam(predictor["models"][fold], batch, predictor["classes"].index(target))
    return picture, cam
