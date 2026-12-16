"""
review_labels.py
================
Ferramentas de revisão visual de rótulos (pontos C2/C4 e máscaras).

- ``review_labels``: janela interativa (matplotlib + Tk) para marcar, frame a
  frame, quais rótulos de cada rotulador devem ser refeitos. Salva um CSV por
  rotulador em ``output_csv_dir`` (``relabel_<ROTULADOR>_<point|mask>.csv``),
  que é a entrada do editor ``src.labeling.label_correction.run_label_editor``.
- ``plot_mask_on_frame`` / ``plot_points_on_frame``: sobrepõem um rótulo ao
  frame do vídeo, para conferir uma edição.

Uso no notebook: ``matplotlib.use("TkAgg")`` antes de chamar ``review_labels``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.widgets as mwidgets
import numpy as np
import pandas as pd
import tkinter as tk

from src.labeling.data_comparison import generate_color_list
from src.target.points import load_points
from src.video import get_frame_from_video


# ── Constantes de cor ─────────────────────────────────────────────────────────
_DARK_BG    = "#1e1e1e"
_DARK_TEXT  = "white"
_LIGHT_BG   = "white"
_LIGHT_TEXT = "black"


def _save_csvs(relabel: dict, motivos: dict, output_csv_dir: str, label_type: str):
    """Salva (ou sobrescreve) o CSV de cada rotulador imediatamente."""
    os.makedirs(output_csv_dir, exist_ok=True)
    for labeler, frames_set in relabel.items():
        rows = [
            {"video_frame": vf, "rotulo": label_type, "motivo": motivos.get(labeler, {}).get(vf, "")}
            for vf in sorted(frames_set)
        ]
        df_out = pd.DataFrame(rows, columns=["video_frame", "rotulo", "motivo"])
        csv_path = os.path.join(output_csv_dir, f"relabel_{labeler}_{label_type}.csv")
        df_out.to_csv(csv_path, index=False)


def _apply_clahe(frame: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple = (8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    if frame.ndim == 2:
        return clahe.apply(frame)
    else:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _compute_dice_iou(mask1: np.ndarray, mask2: np.ndarray):
    m1 = mask1 > 0
    m2 = mask2 > 0
    intersection = np.logical_and(m1, m2).sum()
    union        = np.logical_or(m1, m2).sum()
    sum_masks    = m1.sum() + m2.sum()
    dice = (2 * intersection / sum_masks) if sum_masks > 0 else float("nan")
    iou  = (intersection / union)         if union > 0       else float("nan")
    return dice, iou


def _compute_point_distance(pts1: np.ndarray, pts2: np.ndarray) -> float:
    mid1 = (pts1[0] + pts1[1]) / 2
    mid2 = (pts2[0] + pts2[1]) / 2
    return math.sqrt((mid1[0] - mid2[0]) ** 2 + (mid1[1] - mid2[1]) ** 2)


def _bbox_from_points(all_pts: list, padding: int = 80):
    all_coords = np.concatenate(all_pts, axis=0)
    x_min, y_min = all_coords.min(axis=0)
    x_max, y_max = all_coords.max(axis=0)
    return (x_min - padding, x_max + padding,
            y_min - padding, y_max + padding)


def _bbox_from_masks(all_masks: list, padding: int = 80):
    union = np.zeros_like(all_masks[0], dtype=bool)
    for m in all_masks:
        union |= (m > 0)
    rows = np.any(union, axis=1)
    cols = np.any(union, axis=0)
    if not rows.any():
        return None
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    return (x_min - padding, x_max + padding,
            y_min - padding, y_max + padding)


def _apply_zoom(ax, bbox, frame_shape, zoom_on: bool):
    if not zoom_on or bbox is None:
        ax.set_xlim(0, frame_shape[1])
        ax.set_ylim(frame_shape[0], 0)
        return
    h, w = frame_shape[:2]
    x_min, x_max, y_min, y_max = bbox
    ax.set_xlim(max(0, x_min), min(w, x_max))
    ax.set_ylim(min(h, y_max), max(0, y_min))


def _set_label_below(ax, text: str, color: str, fontsize: int = 9):
    """
    Coloca o texto abaixo do subplot mesmo com axis('off').
    Usa ax.text em coordenadas de eixo normalizadas (0.5, -0.02).
    Remove textos anteriores do mesmo tipo para evitar acúmulo.
    """
    for child in ax.texts:
        if getattr(child, "_is_subtitle", False):
            child.remove()
    t = ax.text(
        0.5, -0.02, text,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=fontsize,
        color=color,
        wrap=True,
    )
    t._is_subtitle = True


def _compute_iou_order(video_frame_metadata_df: pd.DataFrame, all_video_frames: list) -> list:
    """
    Pré-calcula o IoU de cada video_frame (quando ambos os rotuladores têm máscara)
    e retorna a lista reordenada: primeiro os N/A, depois do pior para o melhor IoU.
    """
    print("\nCalculando IoU de cada frame para ordenação...")
    iou_per_frame = {}

    for vf in all_video_frames:
        df_vf = video_frame_metadata_df.loc[video_frame_metadata_df["video_frame"] == vf]
        masks = []
        for _, row in df_vf.iterrows():
            if row["has_mask"]:
                path_mask = os.path.join(row["file_path"], "Mask.tif")
                mask = cv2.imread(path_mask, cv2.IMREAD_UNCHANGED)
                if mask is not None:
                    if mask.ndim == 3:
                        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
                    masks.append(mask)

        if len(masks) == 2 and masks[0].shape == masks[1].shape:
            _, iou = _compute_dice_iou(masks[0], masks[1])
            iou_per_frame[vf] = iou
        else:
            iou_per_frame[vf] = None   # N/A — não foi possível calcular

    # N/A primeiro (na ordem original), depois pior → melhor IoU
    na_frames  = [vf for vf in all_video_frames if iou_per_frame[vf] is None]
    ok_frames  = [vf for vf in all_video_frames if iou_per_frame[vf] is not None]
    ok_frames_sorted = sorted(ok_frames, key=lambda vf: iou_per_frame[vf])  # pior → melhor

    print(f"  {len(na_frames)} frames sem IoU calculável (N/A) — ficam no início")
    print(f"  {len(ok_frames_sorted)} frames ordenados do pior para o melhor IoU")

    return na_frames + ok_frames_sorted


_DEFAULT_VISUAL = dict(
    clahe_on       = False,
    labels_on      = True,
    show_intersect = False,
    show_diff      = False,
    show_labelers  = False,
    zoom_on        = False,
    dark_mode      = True,
)

_MOTIVOS = {
    "point": ["C2 Incorreta", "C4 Incorreta", "Tudo Errado", "Ponto Não Rotulado"],
    "mask":  ["Vértebra Faltando", "C2 Incorreta", "Topo C2", "Máscara Inexistente", "Borda Direita Errada", "Tudo Errado", "Máscara Não Rotulada"],
}


def _ask_motivo(label_type: str, video_frame: str, labeler: str):
    result = {"value": None}

    root = tk.Toplevel()
    root.title(f"Motivo — {labeler}")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    root.grab_set()

    tk.Label(root, text=f"{labeler} — {video_frame}",
             font=("Arial", 11, "bold")).pack(pady=(12, 10))

    motivo_var  = tk.StringVar(value=_MOTIVOS[label_type][0])
    frame_radio = tk.Frame(root)
    frame_radio.pack(anchor="w", padx=15)

    outro_frame = tk.Frame(root)
    tk.Label(outro_frame, text="Motivo:").pack(anchor="w")
    outro_entry = tk.Entry(outro_frame, width=40)
    outro_entry.pack(pady=(2, 0))

    def on_radio_change():
        if motivo_var.get() == "__outro__":
            outro_frame.pack(padx=15, pady=(8, 0), fill="x")
            outro_entry.focus_set()
        else:
            outro_frame.pack_forget()

    for motivo in _MOTIVOS[label_type]:
        tk.Radiobutton(frame_radio, text=motivo, variable=motivo_var,
                       value=motivo, command=on_radio_change).pack(anchor="w")
    tk.Radiobutton(frame_radio, text="Outro motivo...", variable=motivo_var,
                   value="__outro__", command=on_radio_change).pack(anchor="w")

    def confirmar(event=None):
        valor = motivo_var.get()
        if valor == "__outro__":
            valor = outro_entry.get().strip()
        result["value"] = valor
        root.destroy()

    def cancelar():
        result["value"] = None
        root.destroy()

    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=15)
    tk.Button(btn_frame, text="Confirmar", command=confirmar, width=12).pack(side="left", padx=5)
    tk.Button(btn_frame, text="Cancelar",  command=cancelar,  width=12).pack(side="left", padx=5)
    root.bind("<Return>", confirmar)
    root.wait_window()

    return result["value"]


def review_labels(
    video_frame_metadata_df: pd.DataFrame,
    video_folder: str,
    label_type: str,
    output_csv_dir: str = "",
    alpha: float = 0.4,
    skip: int = 20,
    clahe_clip: float = 2.0,
    clahe_tile: tuple = (8, 8),
    zoom_padding: int = 80,
    order_by_iou: bool = True,   # ← controla se "mask" será ordenado por IoU
) -> dict[str, pd.DataFrame]:
    """
    Ferramenta interativa para revisão de rótulos frame a frame.

    Teclas
    ------
    [1]        Toggle re-rotulagem do rotulador à esquerda
    [2]        Toggle re-rotulagem do rotulador à direita
    [←]/[→]    Frame anterior / próximo
    [ctrl+←]   Volta skip frames
    [ctrl+→]   Avança skip frames
    [c]        Toggle CLAHE no subplot de sobreposição
    [v]        Toggle visibilidade dos rótulos na sobreposição
    [i]        Toggle camada de interseção das máscaras
    [o]        Toggle camada de diferença das máscaras
    [m]        Toggle visibilidade dos nomes dos rotuladores
    [z]        Toggle zoom automático na sobreposição
    [d]        Toggle dark mode
    [r]        Reset visual ao padrão
    [q]        Encerra a sessão
    Slider     Controla alpha das camadas de sobreposição
    """
    assert label_type in ("point", "mask"), "label_type deve ser 'point' ou 'mask'"

    all_video_frames = sorted(video_frame_metadata_df["video_frame"].unique())

    # ── Reordena por IoU (pior → melhor) se for máscara ───────────────────────
    if label_type == "mask" and order_by_iou:
        all_video_frames = _compute_iou_order(video_frame_metadata_df, all_video_frames)

    n_frames = len(all_video_frames)

    labelers_ordered: list[str] = video_frame_metadata_df["labeler"].unique().tolist()
    print(f"Rotuladores encontrados ({len(labelers_ordered)}): {labelers_ordered}")
    print(f"Total de frames: {n_frames}")

    def _load_existing_csvs() -> tuple[dict[str, set], dict[str, dict]]:
        relabel = {lab: set() for lab in labelers_ordered}
        motivos = {lab: {}    for lab in labelers_ordered}
        if not output_csv_dir:
            return relabel, motivos
        for labeler in labelers_ordered:
            csv_path = os.path.join(output_csv_dir, f"relabel_{labeler}_{label_type}.csv")
            if os.path.exists(csv_path):
                df_existing = pd.read_csv(csv_path)
                for _, row in df_existing.iterrows():
                    relabel[labeler].add(row["video_frame"])
                    motivos[labeler][row["video_frame"]] = str(row.get("motivo", ""))
                print(f"  📂 {labeler}: {len(relabel[labeler])} frames carregados de sessão anterior")
            else:
                print(f"  🆕 {labeler}: nenhum CSV anterior encontrado, começando do zero")
        return relabel, motivos

    print("\nCarregando sessão anterior (se existir)...")
    _relabel, _motivos = _load_existing_csvs()

    state = {
        "idx":     0,
        "relabel": _relabel,
        "motivos": _motivos,
        "fig":     None,
        "ax":      None,
        "slider":  None,
        "cache":   {},
        "results": {},
        "alpha":   alpha,
        **_DEFAULT_VISUAL,
    }

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _load_frame(video_id, frame_id) -> np.ndarray:
        path_video = os.path.join(video_folder, f"{video_id}.avi")
        return get_frame_from_video(path_video, int(frame_id))

    def _fg() -> str:
        return _DARK_TEXT if state["dark_mode"] else _LIGHT_TEXT

    def _bg() -> str:
        return _DARK_BG if state["dark_mode"] else _LIGHT_BG

    def _display_name(labeler: str, position_idx: int) -> str:
        if state["show_labelers"]:
            return labeler
        return f"Rot {position_idx + 1}"

    def _make_subtitle(labeler: str, video_frame: str, position_idx: int) -> str:
        name       = _display_name(labeler, position_idx)
        marked     = "  ⚑ RE-ROTULAR" if video_frame in state["relabel"].get(labeler, set()) else ""
        motivo     = state["motivos"].get(labeler, {}).get(video_frame, "")
        motivo_str = f"\nmotivo: {motivo}" if marked and motivo else ""
        return f"{name} — {video_frame}{marked}{motivo_str}"

    def _clahe_indicator() -> str:
        return "  [CLAHE ON]" if state["clahe_on"] else ""

    def _overlay_status() -> str:
        parts = []
        if state["show_intersect"]: parts.append("Interseção")
        if state["show_diff"]:      parts.append("Diferença")
        if state["zoom_on"]:        parts.append("Zoom 🔍")
        return "  [" + " | ".join(parts) + "]" if parts else ""

    def _apply_theme(fig, axes):
        fig.patch.set_facecolor(_bg())
        for ax in axes:
            ax.set_facecolor(_bg())
            ax.title.set_color(_fg())
            for child in ax.texts:
                if getattr(child, "_is_subtitle", False):
                    child.set_color(_fg())
        if state["slider"] is not None:
            state["slider"].ax.set_facecolor("#3a3a3a" if state["dark_mode"] else "0.97")
            state["slider"].label.set_color(_fg())
            state["slider"].valtext.set_color(_fg())

    def _update_suptitle():
        idx           = state["idx"]
        marked_count  = sum(len(v) for v in state["relabel"].values())
        clahe_status  = "ON" if state["clahe_on"]       else "OFF"
        labels_status = "ON" if state["labels_on"]      else "OFF"
        inter_status  = "ON" if state["show_intersect"] else "OFF"
        diff_status   = "ON" if state["show_diff"]      else "OFF"
        names_status  = "ON" if state["show_labelers"]  else "OFF"
        zoom_status   = "ON" if state["zoom_on"]        else "OFF"
        dark_status   = "ON" if state["dark_mode"]      else "OFF"
        state["fig"].suptitle(
            f"\n\n\nFrame {idx + 1} / {n_frames}   |   Marcados: {marked_count}   |   "
            f"CLAHE: {clahe_status}   |   Rótulos: {labels_status}   |   "
            f"Interseção: {inter_status}   |   Diferença: {diff_status}   |   "
            f"Nomes: {names_status}   |   Zoom: {zoom_status}   |   "
            f"Dark: {dark_status}   |   Alpha: {state['alpha']:.2f}\n"
            f"[1] Re-rot. esquerda   [2] Re-rot. direita   [c] CLAHE   [v] Rótulos   "
            f"[i] Interseção   [o] Diferença   [m] Nomes   [z] Zoom   [d] Dark   [r] Reset\n"
            f"[←] Anterior   [→] Próximo   "
            f"[ctrl+←] -{skip} frames   [ctrl+→] +{skip} frames   "
            f"[q] Encerrar",
            fontsize=10, y=1.06, color=_fg(),
        )

    def _refresh_subplot_titles():
        df_vf       = state["cache"]["df_vf"]
        video_frame = all_video_frames[state["idx"]]
        for i, row in df_vf.iterrows():
            _set_label_below(
                state["ax"][i],
                _make_subtitle(row["labeler"], video_frame, i),
                color=_fg(),
            )

    # ── update_overlay — redesenha só ax[-1] ─────────────────────────────────
    def update_overlay():
        ax_last   = state["ax"][-1]
        ax_last.cla()
        cache     = state["cache"]
        colors    = cache["colors"]
        cur_alpha = state["alpha"]
        frame     = cache["frame"]

        if label_type == "point":
            frame_to_show = cache["frame_clahe"] if state["clahe_on"] else frame
            ax_last.imshow(frame_to_show)
            all_pts  = cache["all_pts"]
            all_lab  = cache["all_lab"]
            all_dist = cache["all_dist"]

            if state["labels_on"]:
                for i, pts in enumerate(all_pts):
                    disp = _display_name(all_lab[i], i)
                    ax_last.scatter(pts[:, 0], pts[:, 1], color=colors[i], s=5,
                                    label=f"{disp} ({all_dist[i]:.1f} px)")
                    ax_last.plot(pts[:, 0], pts[:, 1], color=colors[i], lw=1, alpha=0.3)
                legend = ax_last.legend(fontsize=8)
                legend.get_frame().set_facecolor("#3a3a3a" if state["dark_mode"] else "white")
                for text in legend.get_texts():
                    text.set_color(_fg())

            if len(all_pts) == 2:
                dist_c2 = math.sqrt((all_pts[0][0][0] - all_pts[1][0][0]) ** 2 +
                                    (all_pts[0][0][1] - all_pts[1][0][1]) ** 2)
                dist_c4 = math.sqrt((all_pts[0][1][0] - all_pts[1][1][0]) ** 2 +
                                    (all_pts[0][1][1] - all_pts[1][1][1]) ** 2)
                n0 = _display_name(all_lab[0], 0)
                n1 = _display_name(all_lab[1], 1)
                metrics_str = (f"Dist. C2 ({n0} vs {n1}): {dist_c2:.1f} px   |   "
                               f"Dist. C4 ({n0} vs {n1}): {dist_c4:.1f} px")
            else:
                metrics_str = "Métricas: N/A (dado ausente)"

            bbox = _bbox_from_points(all_pts, zoom_padding) if all_pts else None
            _apply_zoom(ax_last, bbox, frame.shape, state["zoom_on"])

            overlay_subtitle = (
                f"Sobreposição de Pontos{_clahe_indicator()}{_overlay_status()}\n"
                f"Frame {state['idx'] + 1} / {n_frames}\n"
                f"{metrics_str}"
            )

        else:
            frame_to_show = cache["frame_clahe"] if state["clahe_on"] else frame
            ax_last.imshow(frame_to_show, cmap="gray")
            all_masks      = cache["all_masks"]
            all_lab        = cache["all_lab"]
            legend_patches = []

            if state["labels_on"] and all_masks:
                for i, mask in enumerate(all_masks):
                    rgba = np.zeros((*mask.shape, 4))
                    rgba[..., :3] = plt.cm.colors.to_rgb(colors[i])
                    rgba[..., 3]  = (mask > 0) * cur_alpha
                    ax_last.imshow(rgba)
                legend_patches += [
                    mpatches.Patch(color=colors[i],
                                   label=_display_name(all_lab[i], i),
                                   alpha=cur_alpha)
                    for i in range(len(all_masks))
                ]

            if state["show_intersect"] and len(all_masks) == 2:
                intersect = np.logical_and(all_masks[0] > 0, all_masks[1] > 0)
                rgba_i = np.zeros((*intersect.shape, 4))
                rgba_i[..., :3] = (0.0, 0.9, 0.0)
                rgba_i[..., 3]  = intersect * cur_alpha
                ax_last.imshow(rgba_i)
                legend_patches.append(
                    mpatches.Patch(color=(0.0, 0.9, 0.0), label="Interseção", alpha=cur_alpha)
                )

            if state["show_diff"] and len(all_masks) == 2:
                mask1  = all_masks[0] > 0
                mask2  = all_masks[1] > 0
                only_1 = np.logical_and(mask1, np.logical_not(mask2))
                only_2 = np.logical_and(mask2, np.logical_not(mask1))
                for only, ci, lab in [(only_1, 0, all_lab[0]), (only_2, 1, all_lab[1])]:
                    rgba_d = np.zeros((*only.shape, 4))
                    rgba_d[..., :3] = plt.cm.colors.to_rgb(colors[ci])
                    rgba_d[..., 3]  = only * cur_alpha
                    ax_last.imshow(rgba_d)
                    legend_patches.append(
                        mpatches.Patch(color=colors[ci],
                                       label=f"Exclusivo: {_display_name(lab, ci)}",
                                       alpha=cur_alpha)
                    )

            if legend_patches:
                legend = ax_last.legend(handles=legend_patches, fontsize=8)
                legend.get_frame().set_facecolor("#3a3a3a" if state["dark_mode"] else "white")
                for text in legend.get_texts():
                    text.set_color(_fg())

            if len(all_masks) == 2:
                dice, iou = _compute_dice_iou(all_masks[0], all_masks[1])
                n0 = _display_name(all_lab[0], 0)
                n1 = _display_name(all_lab[1], 1)
                metrics_str = (f"Dice ({n0} vs {n1}): {dice:.3f}   |   "
                               f"IoU ({n0} vs {n1}): {iou:.3f}")
            else:
                metrics_str = "Métricas: N/A (dado ausente)"

            bbox = _bbox_from_masks(all_masks, zoom_padding) if all_masks else None
            _apply_zoom(ax_last, bbox, frame.shape, state["zoom_on"])

            overlay_subtitle = (
                f"Sobreposição de Máscaras{_clahe_indicator()}{_overlay_status()}\n"
                f"Frame {state['idx'] + 1} / {n_frames}\n"
                f"{metrics_str}"
            )

        ax_last.axis("off")
        ax_last.set_facecolor(_bg())
        _set_label_below(ax_last, overlay_subtitle, color=_fg(), fontsize=8)
        _apply_theme(state["fig"], state["ax"])
        _update_suptitle()
        state["fig"].canvas.draw_idle()

    # ── render_frame — reconstrói figura completa; só ao mudar de frame ───────
    def render_frame(idx: int):
        idx = max(0, min(idx, n_frames - 1))

        video_frame = all_video_frames[idx]
        df_vf = (
            video_frame_metadata_df
            .loc[video_frame_metadata_df["video_frame"] == video_frame]
            .reset_index(drop=True)
        )
        colors      = generate_color_list(df_vf.shape[0])
        frame       = _load_frame(df_vf["video_id"].values[0], df_vf["frame_id"].values[0])
        frame_clahe = _apply_clahe(frame, clahe_clip, clahe_tile)

        win_geometry = "+0+0"
        if state["fig"] is not None:
            try:
                g = state["fig"].canvas.manager.window.wm_geometry()
                if "+" in g:
                    parts = g.split("+")
                    win_geometry = f"+{parts[1]}+{parts[2]}"
            except Exception:
                try:
                    g = state["fig"].canvas.manager.window.geometry()
                    if "+" in g:
                        parts = g.split("+")
                        win_geometry = f"+{parts[1]}+{parts[2]}"
                except Exception:
                    pass
            plt.close(state["fig"])

        n_rot = df_vf.shape[0]
        fig, ax = plt.subplots(1, n_rot + 1, figsize=(5 * (n_rot + 1), 6.2))
        plt.subplots_adjust(bottom=0.22)

        state["fig"] = fig
        state["ax"]  = ax
        state["idx"] = idx

        cache = {"frame": frame, "frame_clahe": frame_clahe,
                 "colors": colors, "df_vf": df_vf}

        if label_type == "point":
            all_pts, all_lab, all_dist = [], [], []
            for i in range(n_rot):
                row = df_vf.iloc[i]
                ax[i].imshow(frame)
                if row["has_points"]:
                    pts  = load_points(row["file_path"], "Results.csv")
                    dist = math.sqrt(
                        (pts[1][0] - pts[0][0]) ** 2 + (pts[1][1] - pts[0][1]) ** 2
                    )
                    mid = (pts[0] + pts[1]) / 2
                    ax[i].scatter(pts[:, 0], pts[:, 1], color=colors[i], s=5)
                    ax[i].plot(pts[:, 0], pts[:, 1], color=colors[i], lw=1, alpha=0.3)
                    ax[i].text(mid[0] + 10, mid[1], f"{dist:.1f} px",
                               color=colors[i], fontweight="bold", fontsize=12)
                    all_pts.append(pts)
                    all_lab.append(row["labeler"])
                    all_dist.append(dist)
                else:
                    ax[i].text(frame.shape[1]/2, frame.shape[0]/2, "NÃO ROTULADO",
                               color="red", fontweight="bold", fontsize=20,
                               ha="center", va="center")
                ax[i].axis("off")
                _set_label_below(ax[i], _make_subtitle(row["labeler"], video_frame, i), color=_fg())

            cache.update(all_pts=all_pts, all_lab=all_lab, all_dist=all_dist)

        else:
            all_masks, all_lab = [], []
            for i in range(n_rot):
                row = df_vf.iloc[i]
                ax[i].imshow(frame, cmap="gray")
                if row["has_mask"]:
                    path_mask = os.path.join(row["file_path"], "Mask.tif")
                    mask = cv2.imread(path_mask, cv2.IMREAD_UNCHANGED)
                    if mask is not None and mask.ndim == 3:
                        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
                    if mask is None or mask.shape[:2] != frame.shape[:2]:
                        ax[i].text(frame.shape[1]/2, frame.shape[0]/2, "FORMATO\nINCORRETO",
                                   color="red", fontweight="bold", fontsize=20,
                                   ha="center", va="center")
                    else:
                        rgba = np.zeros((*mask.shape, 4))
                        rgba[..., :3] = plt.cm.colors.to_rgb(colors[i])
                        rgba[..., 3]  = (mask > 0) * state["alpha"]
                        ax[i].imshow(rgba)
                        all_masks.append(mask)
                        all_lab.append(row["labeler"])
                else:
                    ax[i].text(frame.shape[1]/2, frame.shape[0]/2, "SEM MÁSCARA",
                               color="red", fontweight="bold", fontsize=20,
                               ha="center", va="center")
                ax[i].axis("off")
                _set_label_below(ax[i], _make_subtitle(row["labeler"], video_frame, i), color=_fg())

            cache.update(all_masks=all_masks, all_lab=all_lab)

        state["cache"] = cache

        ax_slider = fig.add_axes([0.2, 0.06, 0.6, 0.03])
        slider = mwidgets.Slider(ax_slider, "Alpha", 0.0, 1.0,
                                 valinit=state["alpha"], valstep=0.05)
        def on_slider(val):
            state["alpha"] = slider.val
            update_overlay()
        slider.on_changed(on_slider)
        state["slider"] = slider

        _apply_theme(fig, ax)
        _update_suptitle()
        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show(block=False)

        try:
            fig.canvas.manager.window.wm_geometry(win_geometry)
        except AttributeError:
            try:
                x = int(win_geometry.split("+")[1])
                y = int(win_geometry.split("+")[2])
                fig.canvas.manager.window.move(x, y)
            except Exception:
                pass

        update_overlay()

    # ── Toggle labeler ────────────────────────────────────────────────────────
    def _toggle_labeler(labeler_idx: int):
        idx               = state["idx"]
        video_frame       = all_video_frames[idx]
        df_vf             = state["cache"]["df_vf"]
        labelers_in_frame = df_vf["labeler"].tolist()

        if labeler_idx >= len(labelers_in_frame):
            return False

        labeler      = labelers_in_frame[labeler_idx]
        display_name = _display_name(labeler, labeler_idx)

        if video_frame in state["relabel"][labeler]:
            state["relabel"][labeler].discard(video_frame)
            if labeler in state["motivos"]:
                state["motivos"][labeler].pop(video_frame, None)
            print(f"  ✗ {display_name} desmarcado  → {video_frame}")
        else:
            motivo = _ask_motivo(label_type, video_frame, display_name)
            if motivo is None:
                return False
            state["relabel"][labeler].add(video_frame)
            if labeler not in state["motivos"]:
                state["motivos"][labeler] = {}
            state["motivos"][labeler][video_frame] = motivo
            print(f"  ✓ {display_name} marcado → {video_frame} | motivo: '{motivo}'")

        for i, lab in enumerate(labelers_in_frame):
            _set_label_below(
                state["ax"][i],
                _make_subtitle(lab, video_frame, i),
                color=_fg(),
            )

        _update_suptitle()
        state["fig"].canvas.draw()
        state["fig"].canvas.flush_events()

        if output_csv_dir:
            _save_csvs(state["relabel"], state["motivos"], output_csv_dir, label_type)
            print(f"    💾 CSVs atualizados em: {output_csv_dir}")

        return True

    # ── Handler de teclado ────────────────────────────────────────────────────
    def on_key(event):
        if event.key == "1":
            _toggle_labeler(0)

        elif event.key == "2":
            _toggle_labeler(1)

        elif event.key == "c":
            state["clahe_on"] = not state["clahe_on"]
            print(f"  CLAHE {'ON' if state['clahe_on'] else 'OFF'}")
            update_overlay()

        elif event.key == "v":
            state["labels_on"] = not state["labels_on"]
            print(f"  Rótulos: {'ON' if state['labels_on'] else 'OFF'}")
            update_overlay()

        elif event.key == "i":
            state["show_intersect"] = not state["show_intersect"]
            print(f"  Interseção: {'ON' if state['show_intersect'] else 'OFF'}")
            update_overlay()

        elif event.key == "o":
            state["show_diff"] = not state["show_diff"]
            print(f"  Diferença: {'ON' if state['show_diff'] else 'OFF'}")
            update_overlay()

        elif event.key == "m":
            state["show_labelers"] = not state["show_labelers"]
            print(f"  Nomes: {'ON' if state['show_labelers'] else 'OFF'}")
            _refresh_subplot_titles()
            update_overlay()

        elif event.key == "z":
            state["zoom_on"] = not state["zoom_on"]
            print(f"  Zoom: {'ON' if state['zoom_on'] else 'OFF'}")
            update_overlay()

        elif event.key == "d":
            state["dark_mode"] = not state["dark_mode"]
            print(f"  Dark mode: {'ON' if state['dark_mode'] else 'OFF'}")
            _refresh_subplot_titles()
            update_overlay()

        elif event.key == "r":
            state.update(_DEFAULT_VISUAL)
            state["alpha"] = alpha
            if state["slider"] is not None:
                state["slider"].set_val(alpha)
            print("  ↺ Visual resetado ao padrão")
            _refresh_subplot_titles()
            update_overlay()

        elif event.key == "right":
            idx = state["idx"]
            if idx < n_frames - 1:
                render_frame(idx + 1)
            else:
                print("  → Último frame. Pressione [q] para encerrar.")

        elif event.key == "left":
            idx = state["idx"]
            if idx > 0:
                render_frame(idx - 1)
            else:
                print("  ← Primeiro frame.")

        elif event.key == "ctrl+right":
            idx     = state["idx"]
            new_idx = min(idx + skip, n_frames - 1)
            print(f"  ⏭ Avançando {skip} frames → frame {new_idx + 1}/{n_frames}")
            render_frame(new_idx)

        elif event.key == "ctrl+left":
            idx     = state["idx"]
            new_idx = max(idx - skip, 0)
            print(f"  ⏮ Voltando {skip} frames → frame {new_idx + 1}/{n_frames}")
            render_frame(new_idx)

        elif event.key == "q":
            print("\nSessão encerrada.")
            plt.close("all")
            _finalize()
            return

    # ── Finalização ───────────────────────────────────────────────────────────
    def _finalize():
        results = {}
        print("\n══════════════ RESUMO FINAL ══════════════")
        for labeler, frames_set in state["relabel"].items():
            rows = [
                {"video_frame": vf, "rotulo": label_type,
                 "motivo": state["motivos"].get(labeler, {}).get(vf, "")}
                for vf in sorted(frames_set)
            ]
            df_out = pd.DataFrame(rows, columns=["video_frame", "rotulo", "motivo"])
            results[labeler] = df_out
            print(f"\n── {labeler} ({len(df_out)} frames) ──")
            print(df_out.to_string(index=False) if not df_out.empty else "  Nenhum frame marcado.")
        state["results"] = results

    # ── Inicia ────────────────────────────────────────────────────────────────
    already_marked = set().union(*state["relabel"].values())
    remaining      = [vf for vf in all_video_frames if vf not in already_marked]
    if remaining:
        start_idx = all_video_frames.index(remaining[0])
        print(f"\nRetomando do frame {start_idx + 1}/{n_frames}: {remaining[0]}")
    else:
        start_idx = 0
        print("\nTodos os frames já foram revisados. Começando do início.")

    render_frame(start_idx)
    plt.show(block=True)

    return state.get("results", {})


# ── Conferência de rótulos sobre o frame ─────────────────────────────────────

def plot_mask_on_frame(
    mask: np.ndarray,
    video_id: str,
    frame_id: int,
    videos_root: str,
    video_filename_pattern: str = "{video_id}.avi",
    mask_color: tuple = (0, 255, 0),  # BGR — verde lime
    alpha: float = 0.4,
    ax: plt.Axes | None = None,
) -> plt.Axes:

    # Carrega frame
    video_path = str(Path(videos_root) / video_filename_pattern.format(video_id=video_id))
    # frame_id começa em 1, como em get_frame_from_video e no resto do projeto
    frame_bgr = get_frame_from_video(video_path, int(frame_id))
    if frame_bgr is None:
        raise RuntimeError(f"Não foi possível ler frame {frame_id} de {video_path}")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = frame_rgb.shape[:2]

    # Normaliza máscara para booleano e redimensiona se necessário
    mask_bin = (np.asarray(mask) > 0)
    if mask_bin.shape != (h, w):
        mask_bin = cv2.resize(
            mask_bin.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    # Constrói overlay colorido
    overlay = frame_rgb.copy()
    color_rgb = (mask_color[2], mask_color[1], mask_color[0])  # BGR → RGB
    overlay[mask_bin] = color_rgb

    blended = cv2.addWeighted(frame_rgb, 1 - alpha, overlay, alpha, 0)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    ax.imshow(blended)
    ax.set_title(f"v{video_id} — frame {frame_id} | máscara")
    ax.axis("off")
    return ax

def plot_points_on_frame(
    points: np.ndarray,
    video_id: str,
    frame_id: int,
    videos_root: str,
    video_filename_pattern: str = "{video_id}.avi",
    point_colors: tuple[str, str] = ("#FF4444", "#4444FF"),  # C2, C4
    point_size: int = 2,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    
    # Carrega frame
    video_path = str(Path(videos_root) / video_filename_pattern.format(video_id=video_id))
    # frame_id começa em 1, como em get_frame_from_video e no resto do projeto
    frame_bgr = get_frame_from_video(video_path, int(frame_id))
    if frame_bgr is None:
        raise RuntimeError(f"Não foi possível ler frame {frame_id} de {video_path}")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    ax.imshow(frame_rgb)

    labels = ["C2", "C4"]
    for i, (pt, color, label) in enumerate(zip(points, point_colors, labels)):
        x, y = float(pt[0]), float(pt[1])
        ax.plot(x, y, "o", color=color, markersize=point_size, label=label)
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(6, 6),
            textcoords="offset points",
            color=color,
            fontsize=10,
            fontweight="bold",
        )

    # Linha conectando C2 e C4
    ax.plot(
        [points[0][0], points[1][0]],
        [points[0][1], points[1][1]],
        "--", color="white", linewidth=1, alpha=0.7,
    )

    ax.legend(loc="upper right")
    ax.set_title(f"v{video_id} — frame {frame_id} | pontos")
    ax.axis("off")
    return ax
