"""
Métricas geométricas dos keypoints, compartilhadas entre treino e avaliação.

Convenção: coordenadas em (x, y), a mesma do dataset e do albumentations.
"""
from __future__ import annotations

import math

import torch


def decode_keypoints(pred_roi: torch.Tensor | None,
                     pred_heatmap: torch.Tensor | None,
                     pred_keypoints: torch.Tensor | None,
                     use_roi_mask: bool = True) -> torch.Tensor | None:
    """Extrai os keypoints previstos de um batch, em (x, y) no espaço de entrada da rede.

    - Modelos que regridem coordenadas (pred_keypoints) já devolvem (B, K, 2) em (x, y).
    - Modelos de heatmap: argmax de cada canal (B, K, H, W). Com use_roi_mask, o heatmap
      é multiplicado pela ROI binarizada (logit > 0), a mesma regra do TestEvaluator.

    Retorna None quando o modelo não produz nem heatmap nem coordenadas (ex.: só ROI).
    """
    if pred_keypoints is not None:
        return pred_keypoints.float()
    if pred_heatmap is None:
        return None

    heatmap = pred_heatmap.float()
    if heatmap.dim() == 3:
        heatmap = heatmap.unsqueeze(0)
    if use_roi_mask and pred_roi is not None:
        roi = pred_roi if pred_roi.dim() == 4 else pred_roi.unsqueeze(0)
        heatmap = heatmap * (roi > 0).float()      # (B,1,H,W) propaga para os K canais

    b, k, h, w = heatmap.shape
    flat_idx = heatmap.reshape(b, k, h * w).argmax(dim=-1)
    ys = torch.div(flat_idx, w, rounding_mode="floor")
    xs = flat_idx % w
    return torch.stack([xs, ys], dim=-1).float()


def keypoint_distances(pred_xy: torch.Tensor,
                       gt_xy: torch.Tensor,
                       scale_xy: torch.Tensor | None = None) -> torch.Tensor:
    """Distância euclidiana por keypoint, (B, K).

    scale_xy: (B, 2) com (sx, sy) por amostra. Multiplica as diferenças em x e em y
    separadamente, levando o erro do espaço de entrada para o espaço do frame original.
    """
    diff = pred_xy.float() - gt_xy.float().to(pred_xy.device)
    if scale_xy is not None:
        diff = diff * scale_xy.float().to(diff.device)[:, None, :]
    return diff.norm(dim=-1)


def is_valid_number(value) -> bool:
    """True para um número finito (descarta None e NaN)."""
    return value is not None and not (isinstance(value, float) and math.isnan(value))
