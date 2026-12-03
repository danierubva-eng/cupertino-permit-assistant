import tempfile
import unittest
from unittest.mock import Mock, patch

from src.rag import CupertinoRAG


class CupertinoRAGTests(unittest.TestCase):
    def test_construction_does_not_load_embeddings(self):
        with patch("src.rag._load_embeddings") as load_embeddings:
            CupertinoRAG()

        load_embeddings.assert_not_called()

    def test_retrieval_uses_loaded_vectorstore(self):
        rag = CupertinoRAG()
        rag.vectorstore = Mock()
        expected = [(Mock(), 0.1)]
        rag.vectorstore.similarity_search_with_score.return_value = expected

        result = rag.retrieve_precedents("setback", k=2)

        self.assertEqual(expected, result)
        rag.vectorstore.similarity_search_with_score.assert_called_once_with(
            "setback", k=2
        )

    def test_missing_index_has_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            rag = CupertinoRAG(vectorstore_dir=f"{directory}/missing")
            with self.assertRaisesRegex(FileNotFoundError, "Vector database does not exist"):
                rag.retrieve_precedents("setback")


if __name__ == "__main__":
    unittest.main()
