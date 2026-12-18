"""Zustand und Größe des lokalen Modell-Caches (ohne Streamlit-Abhängigkeit)."""
import os
import tempfile
from dataclasses import dataclass

DENSE_MODEL = "jinaai/jina-embeddings-v2-base-de"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "ms-marco-MultiBERT-L-12"


@dataclass(frozen=True)
class CachedModel:
    key: str
    name: str
    label: str


MODELS = (
    CachedModel("dense", DENSE_MODEL, "Semantische Suche"),
    CachedModel("sparse", SPARSE_MODEL, "Stichwortsuche"),
    CachedModel("rerank", RERANK_MODEL, "Reranking"),
)


def fastembed_dir() -> str:
    return os.getenv(
        "FASTEMBED_CACHE_PATH", os.path.join(tempfile.gettempdir(), "fastembed_cache")
    )


def flashrank_dir() -> str:
    return os.getenv("FLASHRANK_CACHE_DIR", "./opt")


def cache_location() -> str:
    """Gemeinsamer Cache-Ordner, im Container das Volume-Ziel /model-cache."""
    return os.getenv("MODEL_CACHE_DIR") or os.path.commonpath(
        [os.path.abspath(fastembed_dir()), os.path.abspath(flashrank_dir())]
    )


def cache_volume() -> str | None:
    return os.getenv("MODEL_CACHE_VOLUME") or None


def cache_host_path() -> str | None:
    """Mountpoint des Volumes auf dem Docker-Host (wie `docker volume inspect`)."""
    root, volume = os.getenv("DOCKER_ROOT_DIR"), cache_volume()
    if not (root and volume):
        return None
    return f"{root.rstrip('/')}/volumes/{volume}/_data"


def _contains_file(path: str, suffix: str = "") -> bool:
    for _, _, files in os.walk(path):
        if any(name.endswith(suffix) for name in files):
            return True
    return False


def is_cached(model: CachedModel) -> bool:
    if model.key == "rerank":
        return _contains_file(os.path.join(flashrank_dir(), model.name), ".onnx")
    # FastEmbed nutzt das Hugging-Face-Layout: models--<org>--<name>/snapshots/...
    repo_dir = "models--" + model.name.replace("/", "--")
    return _contains_file(os.path.join(fastembed_dir(), repo_dir, "snapshots"))


def missing_models() -> list[CachedModel]:
    return [model for model in MODELS if not is_cached(model)]


def _dir_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            file_path = os.path.join(root, name)
            if not os.path.islink(file_path):
                total += os.path.getsize(file_path)
    return total


def cache_size_bytes() -> int:
    dirs = {os.path.abspath(fastembed_dir()), os.path.abspath(flashrank_dir())}
    if hf_home := os.getenv("HF_HOME"):
        dirs.add(os.path.abspath(hf_home))
    return sum(_dir_size(path) for path in dirs)


def format_size(size: float) -> str:
    """Binäre Einheiten wie `du -h`, z. B. 777 MB."""
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
