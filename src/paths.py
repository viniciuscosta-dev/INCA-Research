"""
paths.py
========
Localização da raiz do repositório. Módulo leve (só biblioteca padrão), para
ser a primeira importação de qualquer notebook:

    from src.paths import set_project_root
    ROOT = set_project_root()

Requer o projeto instalado em modo editável (``pip install -e .`` na raiz),
o que torna ``src`` importável de qualquer pasta.
"""

from __future__ import annotations

import os
from pathlib import Path


def get_project_root() -> Path:
    """
    Raiz do repositório: a pasta que contém ``src/``.

    Não depende do nome da pasta do repositório. A variável de ambiente
    ``INCA_ROOT`` sobrescreve o valor (ex.: dados fora da árvore do código).
    """
    env_root = os.environ.get("INCA_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def resolve_path(path: str) -> str:
    """
    Caminho absoluto a partir de um caminho relativo à raiz do repositório.

    Aceita caminhos salvos no Windows (``..\\data\\videos``) ou no Linux
    (``../data/videos``).
    """
    clean = str(path).replace("\\", "/")
    while clean.startswith("../"):
        clean = clean[3:]
    return os.path.normpath(os.path.join(get_project_root(), clean))


def set_project_root() -> Path:
    """
    Muda o diretório de trabalho para a raiz do repositório e a devolve.

    Assim os caminhos relativos usados nos notebooks (``data/...``) funcionam
    em qualquer pasta onde o notebook esteja.
    """
    root = get_project_root()
    os.chdir(root)
    return root
