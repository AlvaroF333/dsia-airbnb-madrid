"""Despliega la imagen Docker en un Space de Hugging Face (alternativa a Render).

Desde diciembre de 2026, Hugging Face exige PRO para los Spaces de Docker en CPU básica
(responde 402 al crearlos). El despliegue principal es Render (``render.yaml``).

Sube al Space solo lo que necesita el ``Dockerfile`` y un README con la cabecera que
pide Hugging Face (``sdk: docker``, ``app_port: 7860``). Hugging Face construye la
imagen y la publica en ``https://<usuario>-<space>.hf.space``.

Requisitos: ``HF_TOKEN`` con permiso de escritura en ``.env`` (o en el entorno). Uso::

    python scripts/deploy_hf_space.py --space <usuario>/airbnb-madrid
    python scripts/smoke_test.py https://<usuario>-airbnb-madrid.hf.space --retries 30

El token nunca se imprime. Rollback: ``git checkout <tag anterior>`` y volver a ejecutar
este script (el Space guarda además el historial de cada despliegue).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
# Lo que copia el Dockerfile (y nada más: ni datos completos, ni tests, ni .env)
PATHS = (
    "Dockerfile",
    ".dockerignore",
    "requirements-prod.txt",
    "pyproject.toml",
    "src/airbnb_price",
    "models",
    "data/reference",
    "data/demo",
    "data/sample/reviews_sample.csv",
)
SPACE_README = """---
title: Estimador de precio Airbnb Madrid
emoji: 🏠
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Precio por noche en Madrid con scikit-learn y un LLM
---

# Estimador de precio · Airbnb Madrid

API REST (FastAPI) y web del Trabajo Final de Desarrollo de Soluciones de IA.

- Web: la raíz de este Space.
- Documentación de la API: `/docs`.
- Código, tests y CI: https://github.com/AlvaroF333/dsia-airbnb-madrid

Desplegado desde el commit `{commit}`. En este Space la IA en vivo es `mock`; el
panel "Mercado" muestra una ejecución real con Ollama (`qwen2.5:1.5b`).
"""
# En Windows la copia de trabajo puede tener fin de línea CRLF: al Space va siempre LF
TEXT_SUFFIXES = {"", ".py", ".toml", ".txt", ".md", ".json", ".csv", ".html", ".css", ".js"}


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return ""
    return out.stdout.strip()


def current_commit() -> str:
    """Commit desplegado; con ``-sucio`` si hay cambios sin commit (mejor no hacerlo)."""
    commit = _git("rev-parse", "--short", "HEAD") or "desconocido"
    return f"{commit}-sucio" if _git("status", "--porcelain", "--untracked-files=no") else commit


def _copy_file(source: Path, destination: Path) -> None:
    if source.suffix in TEXT_SUFFIXES:
        destination.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    else:
        shutil.copy2(source, destination)


def _files(source: Path) -> list[Path]:
    """El fichero, o los ficheros de la carpeta sin cachés de Python."""
    if source.is_file():
        return [source]
    return sorted(
        path
        for path in source.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and not any(part.endswith(".egg-info") for part in path.parts)
    )


def stage(target: Path, commit: str) -> None:
    """Copia en ``target`` los ficheros del Space."""
    for relative in PATHS:
        for path in _files(ROOT / relative):
            destination = target / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            _copy_file(path, destination)
    # El Dockerfile copia README.md (lo pide pyproject.toml): va el del Space
    (target / "README.md").write_text(
        SPACE_README.format(commit=commit), encoding="utf-8", newline="\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", required=True, help="Repositorio del Space: usuario/nombre")
    parser.add_argument("--private", action="store_true", help="Crear el Space como privado")
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("Falta HF_TOKEN (con permiso de escritura) en .env o en el entorno", file=sys.stderr)
        return 2

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    commit = current_commit()
    if commit.endswith("-sucio"):
        print("Aviso: hay cambios sin commit; se despliega la copia de trabajo.", file=sys.stderr)
    api.create_repo(
        args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True
    )
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp), commit)
        api.upload_folder(
            folder_path=tmp,
            repo_id=args.space,
            repo_type="space",
            commit_message=f"Despliegue del commit {commit}",
            # Borra del Space lo que ya no existe en el repositorio
            delete_patterns=["src/**", "models/**", "data/**"],
        )
    owner, name = args.space.split("/")
    print("Subido. Hugging Face construye la imagen (unos minutos).")
    print(f"Space: https://huggingface.co/spaces/{args.space}")
    print(f"App:   https://{owner.lower()}-{name.lower().replace('_', '-')}.hf.space")
    return 0


if __name__ == "__main__":
    sys.exit(main())
