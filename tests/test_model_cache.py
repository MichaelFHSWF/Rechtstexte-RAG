import os
import tempfile
import unittest
from unittest.mock import patch

from model_cache import cache_host_path, cache_size_bytes, format_size, missing_models


class ModelCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fastembed = os.path.join(self.tmp.name, "fastembed")
        self.flashrank = os.path.join(self.tmp.name, "flashrank")
        env = {"FASTEMBED_CACHE_PATH": self.fastembed, "FLASHRANK_CACHE_DIR": self.flashrank}
        patcher = patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, *parts: str, size: int = 10) -> None:
        path = os.path.join(self.tmp.name, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as file:
            file.write(b"x" * size)

    def test_empty_cache_reports_all_models_missing(self) -> None:
        self.assertEqual([m.key for m in missing_models()], ["dense", "sparse", "rerank"])
        self.assertEqual(cache_size_bytes(), 0)

    def test_lock_entries_and_incomplete_downloads_count_as_missing(self) -> None:
        self.write("fastembed", ".locks", "models--Qdrant--bm25", "x.lock")
        self.write("fastembed", "models--Qdrant--bm25", "refs", "main")
        self.write("flashrank", "ms-marco-MultiBERT-L-12", "config.json")
        self.assertEqual(len(missing_models()), 3)

    def test_downloaded_models_are_detected_and_sized(self) -> None:
        self.write("fastembed", "models--jinaai--jina-embeddings-v2-base-de", "snapshots", "a", "model.onnx", size=1000)
        self.write("fastembed", "models--Qdrant--bm25", "snapshots", "a", "stopwords.txt", size=24)
        self.write("flashrank", "ms-marco-MultiBERT-L-12", "flashrank-MultiBERT-L12_Q.onnx", size=2048)
        self.assertEqual(missing_models(), [])
        self.assertEqual(cache_size_bytes(), 3072)

    def test_format_size_uses_binary_units(self) -> None:
        self.assertEqual(format_size(512), "512 B")
        self.assertEqual(format_size(777 * 1024**2), "777 MB")
        self.assertEqual(format_size(1.5 * 1024**3), "1.5 GB")

    def test_host_path_needs_docker_root_and_volume(self) -> None:
        self.assertIsNone(cache_host_path())
        with patch.dict(os.environ, {"MODEL_CACHE_VOLUME": "proj_model_cache", "DOCKER_ROOT_DIR": "/var/lib/docker/"}):
            self.assertEqual(cache_host_path(), "/var/lib/docker/volumes/proj_model_cache/_data")


if __name__ == "__main__":
    unittest.main()
