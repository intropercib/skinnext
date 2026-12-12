"""Grad-CAM overlays showing where a trained model looks when it is wrong."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.data.dataset import LesionDS, attach_paths  # noqa: E402
from src.data.transforms import build_eval_transform, get_mean_std  # noqa: E402
from src.eval.plot import save_figure  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def grad_cam(model, images, target_class=None):
    """Grad-CAM heat maps in [0, 1] for a batch of images (B, C, H, W).

    Args:
        target_class: class index, tensor of indices (B,), or None for the predicted class.

    Returns:
        (cams (B, H, W), the model's own predicted classes (B,))
    """
    model.eval()
    images = images.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        features = model.backbone.forward_features(images)
        features.retain_grad()
        logits = model.head(model.backbone.forward_head(features, pre_logits=True))
        predicted = logits.argmax(dim=1)
        if target_class is None:
            target = predicted
        elif isinstance(target_class, int):
            target = torch.full_like(predicted, target_class)
        else:
            target = target_class.to(predicted.device)
        model.zero_grad(set_to_none=True)
        logits.gather(1, target[:, None]).sum().backward()

    weights = features.grad.mean(dim=(2, 3), keepdim=True)
    model.zero_grad(set_to_none=True)
    cams = F.relu((weights * features).sum(dim=1, keepdim=True))
    cams = F.interpolate(cams, size=images.shape[2:], mode="bilinear", align_corners=False)[:, 0]
    flat = cams.flatten(1)
    low, high = flat.min(dim=1)[0][:, None], flat.max(dim=1)[0][:, None]
    cams = ((flat - low) / (high - low + 1e-8)).view_as(cams)
    return cams.detach().cpu().numpy(), predicted.detach().cpu().numpy()


def error_titles(image_ids, true_name, classes, final_preds, own_preds):
    """Panel titles ``id: true -> ensemble class``, noting when the single model disagrees."""
    titles = []
    for image_id, final, own in zip(image_ids, final_preds, own_preds):
        title = f"{image_id}: {true_name} -> {classes[int(final)]}"
        if int(own) != int(final):
            title += f"\n(this model alone: {classes[int(own)]})"
        titles.append(title)
    return titles


def plot_gradcam(images, cams, titles, path):
    """Image row on top, the same images with the heat map overlaid below."""
    figure, axes = plt.subplots(2, len(images), figsize=(3 * len(images), 6), squeeze=False)
    for column, (image, cam, title) in enumerate(zip(images, cams, titles)):
        axes[0, column].imshow(image)
        axes[0, column].set_title(title, fontsize=8)
        axes[1, column].imshow(image)
        axes[1, column].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    return save_figure(figure, path)


def explain_errors(model, df, preds, cfg, device, path, true_class=None, max_images=None):
    """Save Grad-CAM overlays of misclassified lesions of ``true_class`` (default: melanoma).

    ``preds`` are the final ensemble predictions aligned with ``df``.

    Returns:
        Image ids that were explained (empty when there is no error).
    """
    class_name = true_class or cfg.melanoma_class
    class_index = list(cfg.classes).index(class_name)
    limit = max_images or cfg.eval.gradcam_max_images
    wrong = np.nonzero((df["y"].to_numpy() == class_index) & (np.asarray(preds) != class_index))[0][:limit]
    if len(wrong) == 0:
        logger.info("no misclassified %s images to explain", class_name)
        return []

    subset = attach_paths(df.iloc[wrong].reset_index(drop=True), cfg)
    dataset = LesionDS(subset, build_eval_transform(cfg))
    batch = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(device)
    shown = torch.as_tensor(np.asarray(preds)[wrong], device=device)
    cams, own = grad_cam(model, batch, target_class=shown)

    mean, std = get_mean_std(cfg)
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    pictures = ((batch * std_t + mean_t).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    titles = error_titles(subset["image_id"], class_name, cfg.classes, shown.cpu().numpy(), own)
    plot_gradcam(pictures, cams, titles, path)
    return subset["image_id"].tolist()
