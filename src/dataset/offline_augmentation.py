"""
Offline augmentation reproduzível.

Cada conjunto (fold ou treino do holdout) ganha uma pasta própria dentro de
``save_dir``, identificada por um hash de: transform + n_aug + seed + frames do
conjunto. Consequências:

- o mesmo experimento gera exatamente as mesmas imagens (seed por frame e por
  aumento, independente da ordem em que os processos terminam);
- experimentos diferentes não apagam os dados uns dos outros;
- um conjunto já gerado é reaproveitado (lido do manifest.json) em vez de refeito.

Por padrão o conjunto devolvido tem as imagens reais + as aumentadas.
"""
import hashlib
import json
import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# Só módulos leves: cada processo trabalhador importa este arquivo, e puxar
# torch/kornia (via src.utils) reserva ~2 GB de memória virtual por processo.
from src.paths import get_project_root, resolve_path
from src.target.points import load_points

MANIFEST_NAME = "manifest.json"
CACHE_VERSION = 1           # mude se a lógica de geração mudar, para invalidar caches antigos
MAX_RETRIES = 100           # tentativas por aumento até os pontos caírem dentro da imagem
MAX_WORKERS = min(16, os.cpu_count() or 1)

# Variáveis lidas pelo numpy/scipy (OpenBLAS), OpenMP e MKL ao serem importados.
# Sem elas, cada processo reserva buffers para todas as threads da CPU
# (~800 MB por biblioteca numa máquina de 24 threads) e o Windows mata os
# processos quando a memória virtual acaba (BrokenProcessPool).
_SINGLE_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


@contextmanager
def _single_threaded_children():
    """Processos criados aqui dentro herdam BLAS/OpenMP com 1 thread; o processo atual não muda."""
    previous = {k: os.environ.get(k) for k in _SINGLE_THREAD_ENV}
    os.environ.update(_SINGLE_THREAD_ENV)
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def point_in_image(point, img_shape):
    """img_shape = (H, W[, C]); point = (x, y)."""
    if point[0] >= 0 and point[0] <= img_shape[1]-1:
        if point[1] >= 0 and point[1] <= img_shape[0]-1:
            return True
    return False

def valid_points(points, img_shape):
    for point in points:
        if not point_in_image(point, img_shape):
            return False
    return True

def debug_incorrect_transformed_image(row, image, img_aug, keypoints, kp_aug):
    print(f"\n[DEBUG] Pontos inválidos em: {_frame_key(row)}")
    print(f"ROTULADOR: {row.get('selected_labeler')}")
    print(f"Keypoints - Real: {keypoints} | Image Shape - Real: {image.shape}")
    print(f"Keypoints: {kp_aug} | Image Shape: {img_aug.shape}")

    # Prepara a imagem para plot (garante que seja 2D para o imshow)
    temp_img = np.squeeze(img_aug)

    plt.figure(figsize=(8, 8))
    plt.imshow(temp_img, cmap='gray')

    # Plotar os pontos
    if len(kp_aug) > 0:
        xs, ys = zip(*kp_aug)
        plt.scatter(xs, ys, c='red', marker='x', s=100, label='Keypoints Aug')

    # Desenha bordas da imagem para ver o "off-limits"
    h, w = temp_img.shape
    plt.axvline(0, color='blue', linestyle='--')
    plt.axvline(w, color='blue', linestyle='--')
    plt.axhline(0, color='blue', linestyle='--')
    plt.axhline(h, color='blue', linestyle='--')

    plt.title(f"DEBUG: Pontos Fora da Imagem ({_frame_key(row)})")
    plt.legend()
    plt.show()


# ---------------------------------------------------------------------------
# Identificação do conjunto (hash) e seeds
# ---------------------------------------------------------------------------

def _frame_key(row) -> str:
    """Identificador estável do frame: 'video_frame' se existir, senão o nome do arquivo."""
    if row.get("video_frame") is not None and not pd.isna(row.get("video_frame")):
        return str(row["video_frame"])
    return Path(str(row["frame_path"])).stem

def _transform_signature(transform) -> str:
    try:
        return json.dumps(A.to_dict(transform), sort_keys=True, default=str)
    except Exception:
        return repr(transform)

def augmentation_cache_key(df: pd.DataFrame, transform, n_aug: int, seed: int) -> str:
    """Hash curto que identifica um conjunto aumentado."""
    frames = sorted(_frame_key(r) for r in df.to_dict("records"))
    payload = json.dumps({
        "version": CACHE_VERSION,
        "transform": _transform_signature(transform),
        "n_aug": n_aug,
        "seed": seed,
        "frames": frames,
    }, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

def _augmentation_seed(seed: int, frame_key: str, aug_index: int) -> int:
    digest = hashlib.sha1(f"{seed}|{frame_key}|{aug_index}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)

def _seed_everything(value: int):
    # albumentations 1.x sorteia com `random` e `numpy.random`
    random.seed(value)
    np.random.seed(value)


# ---------------------------------------------------------------------------
# Geração
# ---------------------------------------------------------------------------

def augmentate_single_frame(row: dict, transform, abs_dir: str, n_aug: int, seed: int, debug: bool):

    new_rows = []
    frame_key = _frame_key(row)

    frame_path = resolve_path(row["frame_path"])
    image = np.array(Image.open(frame_path).convert("L"))

    if image.ndim == 2:
        image = np.expand_dims(image, axis=-1)

    keypoints = load_points(resolve_path(row["target_dir"]))

    # Se a anotação original já está fora da imagem, nenhum aumento resolve:
    # o problema é do rótulo, não do transform.
    if not valid_points(keypoints, image.shape):
        raise ValueError(
            f"{frame_key}: a anotação original já está fora da imagem "
            f"(imagem {image.shape[1]}x{image.shape[0]}, pontos {np.round(keypoints, 1).tolist()}, "
            f"rótulo em {row['target_dir']}). Corrija ou troque o rótulo selecionado no pré-processamento."
        )

    for i in range(n_aug):

        # Seed própria de cada aumento: o resultado não depende da ordem dos processos.
        # As novas tentativas (pontos fora da imagem) seguem a mesma sequência aleatória.
        _seed_everything(_augmentation_seed(seed, frame_key, i + 1))
        for _ in range(MAX_RETRIES):
            transformed = transform(image=image, keypoints=keypoints)
            img_aug = transformed["image"]
            kp_aug = transformed["keypoints"]
            if valid_points(kp_aug, np.asarray(img_aug).shape):
                break
            if debug:
                debug_incorrect_transformed_image(row, image, img_aug, keypoints, kp_aug)
        else:
            raise RuntimeError(f"{frame_key}: nenhum aumento com pontos dentro da imagem "
                               f"após {MAX_RETRIES} tentativas.")

        # garante numpy (H, W)
        if not isinstance(img_aug, np.ndarray):
            img_aug = img_aug.cpu().numpy()
        img_aug = np.squeeze(img_aug)

        img_aug_name = f"{frame_key}_aug{i+1}.png"
        img_aug_path = os.path.join(abs_dir, img_aug_name)
        Image.fromarray(img_aug.astype("uint8")).save(img_aug_path)

        new_rows.append({
            "video_frame": row.get("video_frame"),
            "video_id": row.get("video_id"),
            "paciente_id": row.get("paciente_id"),
            "frame_path": img_aug_path,
            "keypoints": np.asarray(kp_aug, dtype=np.float32),
            "aug_index": i + 1,
        })

    return new_rows


def _load_manifest(manifest_path: Path) -> pd.DataFrame:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    df = pd.DataFrame(manifest["rows"])
    df["frame_path"] = [str(manifest_path.parent / name) for name in df.pop("file")]
    df["keypoints"] = df["keypoints"].apply(lambda kp: np.asarray(kp, dtype=np.float32))
    return df

def _save_manifest(manifest_path: Path, df_aug: pd.DataFrame, meta: dict):
    rows = []
    for r in df_aug.to_dict("records"):
        rows.append({
            "video_frame": r.get("video_frame"),
            "video_id": None if pd.isna(r.get("video_id")) else int(r["video_id"]),
            "paciente_id": None if pd.isna(r.get("paciente_id")) else int(r["paciente_id"]),
            "file": Path(r["frame_path"]).name,
            "keypoints": np.asarray(r["keypoints"]).tolist(),
            "aug_index": int(r["aug_index"]),
        })
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({**meta, "rows": rows}, f, indent=1)


def _augment_one_set(df: pd.DataFrame, transform, set_dir: Path, n_aug: int, seed: int, debug: bool) -> pd.DataFrame:
    """Gera (ou reaproveita) as imagens aumentadas de um conjunto."""
    manifest_path = set_dir / MANIFEST_NAME
    if manifest_path.exists():
        print(f"Offline augmentation reaproveitada: {set_dir}")
        return _load_manifest(manifest_path)

    # Pasta sem manifest = geração interrompida: refaz só este conjunto
    if set_dir.exists():
        shutil.rmtree(set_dir)
    set_dir.mkdir(parents=True)

    records = df.to_dict("records")
    new_rows = []
    if debug:
        for row in tqdm(records, desc="Offline Augmentation - Processando frames", mininterval=0.5):
            new_rows.extend(augmentate_single_frame(row, transform, str(set_dir), n_aug, seed, debug))
    else:
        with _single_threaded_children(), ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(augmentate_single_frame, row, transform, str(set_dir), n_aug, seed, False)
                       for row in records]
            for f in tqdm(futures, desc="Offline Augmentation - Processando em Paralelo", mininterval=0.5):
                new_rows.extend(f.result())

    df_aug = pd.DataFrame(new_rows)
    _save_manifest(manifest_path, df_aug, {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_aug": n_aug,
        "seed": seed,
        "n_frames": len(records),
        "transform": _transform_signature(transform),
    })
    print(f"Offline augmentation gerada: {set_dir} ({len(df_aug)} imagens)")
    return df_aug


def generate_offline_dataset(list_df, transform, save_dir, n_aug=5, seed=42,
                             include_original=True, debug=False, return_dirs=False):
    """Gera os conjuntos aumentados de cada DataFrame de `list_df`.

    Args:
        list_df: lista de DataFrames (folds, ou [df_train] no holdout).
        transform: A.Compose usado na augmentation.
        save_dir: pasta base, relativa à raiz do projeto (ex.: "data/frames_augmentation").
        n_aug: número de aumentos por frame.
        seed: semente; junto com o frame e o índice do aumento define cada imagem.
        include_original: se True, cada DataFrame devolvido tem as imagens reais + as aumentadas.
        return_dirs: se True, devolve também as pastas usadas (para registrar na config).

    Returns:
        lista de DataFrames (e, com return_dirs, a lista de pastas).
    """
    base_dir = get_project_root() / save_dir

    list_dfs_out = []
    set_dirs = []
    for df in list_df:
        key = augmentation_cache_key(df, transform, n_aug, seed)
        set_dir = base_dir / key
        df_aug = _augment_one_set(df, transform, set_dir, n_aug, seed, debug)

        if include_original:
            df_orig = df.copy()
            df_orig["aug_index"] = 0
            df_out = pd.concat([df_orig, df_aug], ignore_index=True)
        else:
            df_out = df_aug.reset_index(drop=True)

        list_dfs_out.append(df_out)
        try:
            set_dirs.append(set_dir.relative_to(get_project_root()).as_posix())
        except ValueError:          # pasta fora do projeto
            set_dirs.append(set_dir.as_posix())

    if return_dirs:
        return list_dfs_out, set_dirs
    return list_dfs_out
