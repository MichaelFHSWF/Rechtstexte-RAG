import unittest
from unittest.mock import patch

import database


class DatabaseTests(unittest.TestCase):
    def test_sparse_embeddings_use_german_stemming(self) -> None:
        with patch("database.FastEmbedSparse") as sparse:
            database.get_sparse_embeddings.__wrapped__()
        self.assertEqual(sparse.call_args.kwargs["language"], "german")


if __name__ == "__main__":
    unittest.main()
