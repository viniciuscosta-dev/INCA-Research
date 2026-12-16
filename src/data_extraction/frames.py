"""
frames.py
=========
Exporta para uma pasta os frames atribuídos para rotulação, a partir dos vídeos.

O nome do arquivo é ``v<video_id>_f<frame_id>.png``, o mesmo de ``frame_path``
em ``create_video_frame_df``. Ele não depende do rotulador nem do alvo
(pontos ou máscara), então uma única pasta serve aos dois CSVs.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from src.data_extraction.attributions import get_attributions_metadata
from src.video import get_frame_from_video


def get_attributed_video_frames(labels_dir: str) -> list[str]:
    """Lista ordenada e sem repetição de todos os ``video_frame`` das planilhas de atribuição."""
    atribuicoes = get_attributions_metadata(labels_dir)
    video_frames = atribuicoes["video_frame"].astype(str).unique().tolist()
    return sorted(video_frames, key=lambda vf: tuple(int(p[1:]) for p in vf.split("_")))


def export_frames(
    video_frames: list[str],
    videos_dir: str,
    frames_dir: str,
    remover_sobrando: bool = False,
) -> pd.DataFrame:
    """
    Salva em ``frames_dir`` cada frame de ``video_frames`` que ainda não existe na pasta.

    Parâmetros
    ----------
    video_frames : list[str]
        Frames de interesse, no formato ``v<video_id>_f<frame_id>``
        (ex.: a saída de ``get_attributed_video_frames``).
    videos_dir : str
        Pasta com os vídeos ``<video_id>.avi``.
    frames_dir : str
        Pasta de saída dos ``.png``.
    remover_sobrando : bool
        Os ``.png`` da pasta que não estão em ``video_frames`` são sempre listados.
        Só são apagados se este parâmetro for ``True``.

    Retorna
    -------
    pd.DataFrame com uma linha por frame de interesse e a coluna ``status``:
    ``salvo``, ``ja_existia`` ou ``erro`` (com a mensagem em ``detalhe``).
    """
    os.makedirs(frames_dir, exist_ok=True)
    esperados = set(video_frames)

    registros = []
    for video_frame in tqdm(video_frames, desc="Frames"):
        frame_path = os.path.join(frames_dir, f"{video_frame}.png")
        if os.path.exists(frame_path):
            registros.append({"video_frame": video_frame, "status": "ja_existia", "detalhe": ""})
            continue

        video_id, frame_id = video_frame[1:].split("_f")
        video_path = os.path.join(videos_dir, f"{video_id}.avi")
        try:
            frame = get_frame_from_video(video_path, int(frame_id))
            if frame is None:
                raise ValueError(f"frame {frame_id} não existe em {video_path}")
            plt.imsave(frame_path, frame)
            registros.append({"video_frame": video_frame, "status": "salvo", "detalhe": ""})
        except Exception as erro:
            registros.append({"video_frame": video_frame, "status": "erro", "detalhe": f"{type(erro).__name__}: {erro}"})

    df_status = pd.DataFrame(registros, columns=["video_frame", "status", "detalhe"])

    # Frames na pasta que não fazem parte dos frames de interesse
    sobrando = sorted(
        os.path.splitext(nome)[0]
        for nome in os.listdir(frames_dir)
        if nome.lower().endswith(".png") and os.path.splitext(nome)[0] not in esperados
    )

    contagem = df_status["status"].value_counts()
    print(f"Frames de interesse: {len(video_frames)}")
    print(f"  Salvos agora: {contagem.get('salvo', 0)}")
    print(f"  Já existiam:  {contagem.get('ja_existia', 0)}")
    print(f"  Com erro:     {contagem.get('erro', 0)}")
    print(f"Frames sobrando na pasta (fora da lista): {len(sobrando)}")

    if sobrando:
        print("  " + ", ".join(sobrando[:20]) + (" ..." if len(sobrando) > 20 else ""))
        if remover_sobrando:
            for video_frame in sobrando:
                os.remove(os.path.join(frames_dir, f"{video_frame}.png"))
            print(f"  {len(sobrando)} frame(s) sobrando removido(s).")
        else:
            print("  Nada foi apagado. Use remover_sobrando=True para removê-los.")

    return df_status
