"""Deploy the MemLayer demo to a Hugging Face Docker Space.

Usage (after `hf auth login` with a write token):

    uvx --from huggingface_hub --with python-dotenv \
        python scripts/deploy_hf.py --space <user>/memlayer

What it does:
1. Builds a clean staging folder with only the files the image needs (never `.env`, databases,
   caches or logs), plus deploy/demo/Dockerfile and README.md at the Space root.
2. Creates the Space if needed (Docker SDK) and uploads the folder.
3. Copies OPENAI_API_KEY from the local .env into a Space *secret*, and the non-secret model
   settings into Space *variables*. Values are never printed.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
COPY_DIRS = ["memlayer", "bench", "scripts", "ui", "reports", ".streamlit"]
COPY_FILES = ["pyproject.toml", "uv.lock"]
IGNORE = shutil.ignore_patterns(
    "__pycache__", "*.pyc", "*.db", "*.db-wal", "*.db-shm", "*.log", ".cache", ".env*"
)

# Groq chat + OpenRouter embeddings (same as render.yaml); overridable via .env.
DEFAULT_VARIABLES = {
    "OPENAI_BASE_URL": "https://api.groq.com/openai/v1",
    "OPENAI_CHAT_MODEL": "openai/gpt-oss-120b",
    "OPENAI_CHAT_FALLBACK_MODELS": "qwen/qwen3.8-27b,openai/gpt-oss-20b",
    "OPENAI_EMBED_BASE_URL": "https://openrouter.ai/api/v1",
    "OPENAI_EMBED_MODEL": "nvidia/nemotron-3.5-embed-8b:free",
    "EMBED_DIM": "4096",
}


def stage(dest: Path) -> None:
    for name in COPY_DIRS:
        shutil.copytree(ROOT / name, dest / name, ignore=IGNORE)
    for name in COPY_FILES:
        shutil.copy2(ROOT / name, dest / name)
    demo = ROOT / "deploy" / "demo"
    (dest / "deploy" / "demo").mkdir(parents=True)
    for src, rel in [("Dockerfile", "Dockerfile"), ("README.md", "README.md"),
                     ("start.sh", "deploy/demo/start.sh")]:
        data = (demo / src).read_bytes().replace(b"\r\n", b"\n")
        (dest / rel).write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", required=True, help="Space id, e.g. username/memlayer")
    parser.add_argument("--private", action="store_true", help="Create the Space as private")
    args = parser.parse_args()

    env = dotenv_values(ROOT / ".env")
    api_key = (env.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing from .env")

    api = HfApi()
    api.create_repo(
        args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True
    )

    api.add_space_secret(args.space, "OPENAI_API_KEY", api_key)
    embed_key = (env.get("OPENAI_EMBED_API_KEY") or "").strip()
    if embed_key:
        api.add_space_secret(args.space, "OPENAI_EMBED_API_KEY", embed_key)
    for name, default in DEFAULT_VARIABLES.items():
        value = (env.get(name) or "").strip() or default
        api.add_space_variable(args.space, name, value)

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        stage(staging)
        api.upload_folder(
            repo_id=args.space,
            repo_type="space",
            folder_path=staging,
            commit_message="Deploy MemLayer demo",
            delete_patterns=["*"],
        )

    print(f"Deployed. Build logs and app: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
