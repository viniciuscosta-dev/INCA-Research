import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple

from src.training.config import TrainingConfig
from src.training.loss import LossCalculator
from src.training.checkpoint_manager import CheckpointManager
from src.training.train_epoch import train_one_epoch
from src.training.validate import validate
from src.training.metrics import is_valid_number


def selection_value(epoch_info: Dict, selection_metric: str) -> Tuple[float, str]:
    """Valor usado para escolher a melhor época e o nome efetivo do critério.

    'distance_px' usa a distância média dos keypoints na validação; se o modelo
    não produz keypoints (valor NaN), cai para 'val_loss'.
    """
    if selection_metric == "distance_px":
        value = epoch_info["val_components"].get("distance_px")
        if is_valid_number(value):
            return value, "distance_px"
    return epoch_info["val_loss"], "val_loss"


def best_epoch_info(history: List[Dict], selection_metric: str) -> Dict:
    """Época escolhida pelo critério de seleção (mesma regra do treino)."""
    return min(history, key=lambda info: selection_value(info, selection_metric)[0])


def train_one_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    fold: int,
) -> Tuple[nn.Module, List[Dict]]:
    """Treina um fold completo com early stopping e checkpoints.

    A melhor época (checkpoint "best" e paciência do early stopping) é escolhida
    por config.selection_metric: 'distance_px' (padrão) ou 'val_loss'.
    O scheduler continua olhando a val_loss.
    """

    selection_metric = getattr(config, "selection_metric", "distance_px")

    # Configuração
    optimizer = config.optimizer(model.parameters(),
                                 lr=config.learning_rate,
                                 **config.optimizer_kwargs)
    scheduler = config.scheduler(
        optimizer,
        **config.scheduler_kwargs
    )

    loss_calculator = LossCalculator(config, model)
    checkpoint_manager = CheckpointManager(config.checkpoint_dir, fold)

    # Tracking
    best_value = float('inf')
    patience_counter = 0
    history = []
    warned_fallback = False

    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    for epoch in range(config.epochs):

        # Treino
        train_loss, train_components = train_one_epoch(
            model, train_loader, loss_calculator, optimizer,
            config, scaler = scaler
        )

        # Validação
        val_loss, val_components = validate(
            model, val_loader, loss_calculator, config
        )

        # Scheduler
        scheduler.step(val_loss)

        # Logging
        epoch_info = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_components': train_components,
            'val_components': val_components,
            'lr': optimizer.param_groups[0]['lr']
        }
        history.append(epoch_info)

        print(f"Época {epoch+1}/{config.epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Dist: {val_components['distance_px']:.2f}px")
        print(f"  Val Components - ROI: {val_components['roi']:.4f}, "
              f"Heatmap: {val_components['heatmap']:.4f}, "
              f"Keypoints: {val_components['keypoints']:.4f}, "
              f"Penalty: {val_components['penalty']:.4f}")

        # Scheduler Early Stopping (Learning Rate)
        if pd.notna(config.lr_patience) and optimizer.param_groups[0]["lr"] <= config.lr_patience:
            print("LR mínima atingida, parando.")
            break

        # Checkpoint e Early Stopping pelo critério de seleção
        current_value, used_metric = selection_value(epoch_info, selection_metric)
        if used_metric != selection_metric and not warned_fallback:
            print(f"  Aviso: '{selection_metric}' indisponível para este modelo; usando '{used_metric}'.")
            warned_fallback = True

        is_best = current_value < best_value
        checkpoint_manager.save_checkpoint(
            model, optimizer, epoch, val_loss, train_loss, is_best,
            selection_metric=used_metric, selection_value=current_value
        )

        if is_best:
            best_value = current_value
            patience_counter = 0
        else:
            patience_counter += 1
            if pd.notna(config.patience) and (patience_counter >= config.patience):
                print(f"Early stopping ativado na época {epoch+1}")
                break

    # Carrega melhor modelo
    checkpoint_manager.load_checkpoint(model, optimizer, best=True)

    return model, history
