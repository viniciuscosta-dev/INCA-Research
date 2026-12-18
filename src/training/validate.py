import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Tuple

from src.training.config import TrainingConfig
from src.training.loss import LossCalculator
from src.training.metrics import decode_keypoints, keypoint_distances


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    loss_calculator: LossCalculator,
    config: TrainingConfig
) -> Tuple[float, Dict]:

    """Valida o modelo.

    Além das losses, calcula a distância média dos keypoints em pixels
    (componente 'distance_px'). Quando o dataset sabe o tamanho do frame original
    (VFSSImageDataset.scale_to_original), a distância é medida na resolução
    original; senão, no espaço de entrada da rede (ex.: crop do two-stage).
    Sem keypoints previstos (modelo só de ROI), 'distance_px' fica NaN.
    """
    model.eval()
    val_loss = torch.tensor(0.0, device=config.device)
    loss_components = {
        'roi': torch.tensor(0.0, device=config.device),
        'heatmap': torch.tensor(0.0, device=config.device),
        'penalty': torch.tensor(0.0, device=config.device),
        'keypoints': torch.tensor(0.0, device = config.device)
    }

    # A ordem das amostras só bate com o índice do dataset se o loader não embaralhar
    dataset = val_loader.dataset
    sampler_in_order = isinstance(val_loader.sampler, torch.utils.data.SequentialSampler)
    use_original_scale = sampler_in_order and hasattr(dataset, "scale_to_original")
    distance_sum = 0.0
    distance_count = 0
    sample_offset = 0

    with torch.no_grad():
        for inputs, keypoints, heatmaps, roi in val_loader:

            # Manda pra GPU
            inputs = inputs.to(config.device, non_blocking=True)
            if config.modify_input_fn != None:
                inputs = config.modify_input_fn(inputs)
            gt_heatmap = heatmaps.to(config.device)
            gt_roi = roi.to(config.device)
            gt_keypoints = keypoints.to(config.device)

            pred_roi, pred_heatmap, pred_keypoints = model(inputs)

            loss_total, components = loss_calculator.calculate_loss(
                pred_roi, pred_heatmap, pred_keypoints,
                gt_roi, gt_heatmap, gt_keypoints
            )

            val_loss += loss_total
            for key in loss_components:
                loss_components[key] += components[key]

            # Distância em pixels
            batch_size = gt_keypoints.shape[0]
            pred_xy = decode_keypoints(pred_roi, pred_heatmap, pred_keypoints)
            if pred_xy is not None:
                scale = None
                if use_original_scale:
                    scale = torch.tensor([dataset.scale_to_original(sample_offset + i)
                                          for i in range(batch_size)])
                dist = keypoint_distances(pred_xy, gt_keypoints, scale)
                distance_sum += dist.sum().item()
                distance_count += dist.numel()
            sample_offset += batch_size

    n_batches = len(val_loader)
    if n_batches == 0:
        empty = {k: 0.0 for k in loss_components.keys()}
        empty['distance_px'] = float('nan')
        return 0.0, empty

    avg_loss = (val_loss / n_batches).item()
    avg_components = {k: (v / n_batches).item() for k, v in loss_components.items()}
    avg_components['distance_px'] = distance_sum / distance_count if distance_count else float('nan')
    return avg_loss, avg_components
