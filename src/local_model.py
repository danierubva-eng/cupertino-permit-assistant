import os
from functools import lru_cache
from pathlib import Path


def _resolve_model_directory(model_source: str) -> Path:
    local_path = Path(model_source).expanduser()
    if local_path.is_dir():
        return local_path.resolve()

    from huggingface_hub import snapshot_download

    snapshot_path = Path(snapshot_download(
        repo_id=model_source,
        repo_type="model",
        token=os.environ.get("HF_TOKEN"),
        allow_patterns=["final-model/**"],
    ))
    model_path = snapshot_path / "final-model"
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"The model repository {model_source!r} does not contain final-model/."
        )
    return model_path


@lru_cache(maxsize=1)
def _load_model(model_source: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_directory = _resolve_model_directory(model_source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(model_directory),
        torch_dtype=dtype,
        local_files_only=True,
    )
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_directory),
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    model.config.use_cache = True
    return model, tokenizer, device


def generate_report(prompt: str) -> str:
    model_source = (
        os.environ.get("LOCAL_MODEL_PATH")
        or os.environ.get("HF_MODEL_REPO_ID")
    )
    if not model_source:
        raise RuntimeError(
            "Set LOCAL_MODEL_PATH to a downloaded model directory or "
            "HF_MODEL_REPO_ID to the Hugging Face model repository."
        )

    model, tokenizer, device = _load_model(model_source)
    import torch

    messages = [
        {
            "role": "system",
            "content": (
                "You are a zoning audit report writer. Treat the deterministic "
                "calculations and citations in the user message as authoritative. "
                "Do not change numeric limits or invent legal citations. "
                "Clearly distinguish retrieved precedent from binding rules."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    report = tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()
    if not report:
        raise RuntimeError("The local model returned an empty report.")
    return report
