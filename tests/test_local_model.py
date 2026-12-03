import os
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from src.local_model import _load_model, generate_report


class LocalModelTests(unittest.TestCase):
    def test_requires_local_model_path_or_hugging_face_repo(self):
        with patch.dict(
            os.environ,
            {"LOCAL_MODEL_PATH": "", "HF_MODEL_REPO_ID": ""},
            clear=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "Set LOCAL_MODEL_PATH"):
                generate_report("audit prompt")

    def test_loads_a_standard_transformers_checkpoint_on_cpu(self):
        model = Mock()
        model.config = types.SimpleNamespace(use_cache=False)
        model.to.return_value = model
        model.eval.return_value = model
        tokenizer = types.SimpleNamespace(pad_token=None, eos_token="eos")

        torch_module = types.ModuleType("torch")
        torch_module.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch_module.float16 = "float16"
        torch_module.float32 = "float32"

        model_loader = types.SimpleNamespace(from_pretrained=Mock(return_value=model))
        tokenizer_loader = types.SimpleNamespace(from_pretrained=Mock(return_value=tokenizer))
        transformers_module = types.ModuleType("transformers")
        transformers_module.AutoModelForCausalLM = model_loader
        transformers_module.AutoTokenizer = tokenizer_loader

        with tempfile.TemporaryDirectory() as model_dir, patch.dict(
            sys.modules,
            {"torch": torch_module, "transformers": transformers_module},
        ):
            _load_model.cache_clear()
            loaded_model, loaded_tokenizer, device = _load_model(model_dir)
            _load_model.cache_clear()

        self.assertIs(loaded_model, model)
        self.assertIs(loaded_tokenizer, tokenizer)
        self.assertEqual(device, "cpu")
        self.assertEqual(tokenizer.pad_token, "eos")
        model_loader.from_pretrained.assert_called_once_with(
            model_dir,
            torch_dtype="float32",
            local_files_only=True,
        )
        model.to.assert_called_once_with("cpu")


if __name__ == "__main__":
    unittest.main()
