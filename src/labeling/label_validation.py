"""
label_validation.py
===================
Checagens estruturais da pasta de rótulos, feitas antes das checagens de
conteúdo (dimensões, máscaras invertidas, concordância entre rotuladores).

Estrutura esperada (a mesma de ``get_label_metadata``)::

    <labels_dir>/
        atribuicoes-<batch>.xlsx
        batch-<batch>/<ROTULADOR>/v<video_id>_f<frame_id>/
            Results.csv   (pontos C2/C4)
            Mask.tif      (máscara)
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import cv2
import pandas as pd

from src.data_extraction.attributions import get_attributions_metadata


ARQUIVOS_VALIDOS = {"Results.csv", "Mask.tif"}
ARQUIVOS_IGNORAVEIS = {".DS_Store", "Thumbs.db", "desktop.ini"}
COLUNAS_PONTOS = {"BX", "BY", "Width", "Height", "Angle"}

_RE_BATCH = re.compile(r"^batch-(\d+)$")
_RE_LABELER = re.compile(r"^[A-Z]{2}$")
_RE_FRAME = re.compile(r"^v\d+_f\d+$")


def create_missing_label_dirs(video_frame_metadata_df: pd.DataFrame, labels_dir: str) -> pd.DataFrame:
    """
    Cria a pasta de rótulo das atribuições que ainda não têm pasta
    (``file_path`` vazio) e preenche ``file_path`` com o caminho criado.

    A pasta segue a estrutura ``<labels_dir>/batch-<batch>/<labeler>/<video_frame>``,
    então o editor de rótulos consegue salvar um rótulo novo nela.

    Retorna uma cópia do DataFrame com ``file_path`` preenchido.
    """
    required = {"file_path", "batch", "labeler", "video_frame", "video_id", "frame_id", "has_mask", "has_points"}
    missing = required - set(video_frame_metadata_df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no DataFrame: {missing}")

    df = video_frame_metadata_df.copy()
    mask_nan = df["file_path"].isna()
    n_missing = int(mask_nan.sum())

    if n_missing == 0:
        print("Nenhum file_path ausente. Nada a criar.")
        return df

    print(f"Criando pastas para {n_missing} frame(s) com file_path ausente...")

    created, already_existed = 0, 0
    for idx, row in df[mask_nan].iterrows():
        folder = Path(labels_dir) / f"batch-{row['batch']}" / str(row["labeler"]) / str(row["video_frame"])
        if folder.exists():
            already_existed += 1
        else:
            print(f"  {folder}")
            folder.mkdir(parents=True, exist_ok=True)
            created += 1
        df.at[idx, "file_path"] = str(folder)

    print(f"  Criadas:                    {created}")
    print(f"  Já existiam:                {already_existed}")
    print(f"  file_path total preenchido: {n_missing}")
    return df


def _problema(checagem: str, caminho, detalhe: str = "") -> dict:
    return {"checagem": checagem, "caminho": str(caminho), "detalhe": detalhe}


def validate_label_files(labels_dir: str, check_masks_readable: bool = True) -> pd.DataFrame:
    """
    Verifica se a pasta de rótulos está consistente com as planilhas de atribuição
    e se todos os arquivos têm tipo e conteúdo válidos.

    Checagens
    ---------
    1. Pasta de rótulo sem atribuição correspondente (batch, rotulador, frame).
    2. Atribuição sem pasta de rótulo.
    3. Pasta fora do padrão ``batch-N/XX/vN_fN`` (ignorada por ``get_label_metadata``).
    4. Arquivo inesperado: tudo que não for ``Results.csv`` ou ``Mask.tif``.
       ``.DS_Store`` e afins são listados como ignoráveis.
    5. ``Results.csv`` vazio ou sem as colunas ``BX, BY, Width, Height, Angle``
       (``load_points`` não consegue ler).
    6. ``Mask.tif`` que o OpenCV não consegue abrir (se ``check_masks_readable``).

    Imprime um resumo por checagem e devolve um DataFrame com um problema por
    linha (colunas ``checagem``, ``caminho``, ``detalhe``). Não interrompe a execução.
    """
    labels_dir = Path(labels_dir)
    problemas: list[dict] = []
    ignoraveis: list[str] = []
    pastas_rotulo: set[tuple[str, str, str]] = set()

    # ── Percorre a árvore de rótulos ─────────────────────────────────────────
    for batch_dir in sorted(labels_dir.iterdir()):
        if batch_dir.is_file():
            continue  # planilhas e documentos na raiz
        if not _RE_BATCH.match(batch_dir.name):
            problemas.append(_problema("Pasta fora do padrão", batch_dir, "esperado batch-N"))
            continue
        batch = _RE_BATCH.match(batch_dir.name).group(1)

        for labeler_dir in sorted(batch_dir.iterdir()):
            if labeler_dir.is_file():
                (ignoraveis if labeler_dir.name in ARQUIVOS_IGNORAVEIS else problemas).append(
                    str(labeler_dir) if labeler_dir.name in ARQUIVOS_IGNORAVEIS
                    else _problema("Arquivo inesperado", labeler_dir, "arquivo solto na pasta do batch"))
                continue
            if not _RE_LABELER.match(labeler_dir.name):
                problemas.append(_problema("Pasta fora do padrão", labeler_dir, "esperado rotulador com 2 letras maiúsculas"))
                continue

            for frame_dir in sorted(labeler_dir.iterdir()):
                if frame_dir.is_file():
                    (ignoraveis if frame_dir.name in ARQUIVOS_IGNORAVEIS else problemas).append(
                        str(frame_dir) if frame_dir.name in ARQUIVOS_IGNORAVEIS
                        else _problema("Arquivo inesperado", frame_dir, "arquivo solto na pasta do rotulador"))
                    continue
                if not _RE_FRAME.match(frame_dir.name):
                    problemas.append(_problema("Pasta fora do padrão", frame_dir, "esperado vN_fN"))
                    continue

                pastas_rotulo.add((batch, labeler_dir.name, frame_dir.name))

                for item in sorted(frame_dir.iterdir()):
                    if item.is_dir():
                        problemas.append(_problema("Pasta fora do padrão", item, "subpasta dentro da pasta do frame"))
                    elif item.name in ARQUIVOS_IGNORAVEIS:
                        ignoraveis.append(str(item))
                    elif item.name not in ARQUIVOS_VALIDOS:
                        problemas.append(_problema("Arquivo inesperado", item, "esperado Results.csv ou Mask.tif"))
                    elif item.name == "Results.csv":
                        try:
                            df_pts = pd.read_csv(item)
                        except Exception as erro:
                            problemas.append(_problema("Results.csv inválido", item, f"não abre: {erro}"))
                            continue
                        faltando = COLUNAS_PONTOS - set(df_pts.columns)
                        if df_pts.empty:
                            problemas.append(_problema("Results.csv inválido", item, "arquivo vazio"))
                        elif faltando:
                            problemas.append(_problema("Results.csv inválido", item, f"colunas faltando: {sorted(faltando)}"))
                    elif item.name == "Mask.tif" and check_masks_readable:
                        if cv2.imread(str(item), cv2.IMREAD_UNCHANGED) is None:
                            problemas.append(_problema("Mask.tif ilegível", item, "o OpenCV não abre o arquivo"))

    # ── Compara com as planilhas de atribuição ───────────────────────────────
    atribuicoes = get_attributions_metadata(str(labels_dir))
    atribuidos = {
        (str(r.batch), str(r.labeler), str(r.video_frame))
        for r in atribuicoes.itertuples(index=False)
    }

    for batch, labeler, video_frame in sorted(pastas_rotulo - atribuidos):
        problemas.append(_problema("Pasta sem atribuição", labels_dir / f"batch-{batch}" / labeler / video_frame,
                                   "não consta nas planilhas atribuicoes-N.xlsx"))
    for batch, labeler, video_frame in sorted(atribuidos - pastas_rotulo):
        problemas.append(_problema("Atribuição sem pasta", labels_dir / f"batch-{batch}" / labeler / video_frame,
                                   "rode create_missing_label_dirs antes"))

    # ── Resumo ───────────────────────────────────────────────────────────────
    df_problemas = pd.DataFrame(problemas, columns=["checagem", "caminho", "detalhe"])
    checagens = ["Pasta sem atribuição", "Atribuição sem pasta", "Pasta fora do padrão",
                 "Arquivo inesperado", "Results.csv inválido"]
    if check_masks_readable:
        checagens.append("Mask.tif ilegível")

    print(f"Pastas de rótulo encontradas: {len(pastas_rotulo)} | Atribuições nas planilhas: {len(atribuidos)}")
    for checagem in checagens:
        n = int((df_problemas["checagem"] == checagem).sum())
        print(f"  {'OK ' if n == 0 else 'ERRO'}  {checagem}: {n}")
    print(f"  INFO  Arquivos ignoráveis (.DS_Store etc.): {len(ignoraveis)}")

    if df_problemas.empty:
        print("\nTodos os arquivos são válidos e correspondem a uma atribuição.")
    return df_problemas
