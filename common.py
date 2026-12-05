"""Shared config, paths and model helpers."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def load_config(path=None):
    """config/config.yaml, with models_dir made absolute."""
    with open(path or ROOT / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"]["models_dir"] = str(ROOT / cfg["paths"]["models_dir"])
    return cfg


def load_yaml(rel_path):
    """A YAML file in the repo."""
    with open(ROOT / rel_path) as f:
        return yaml.safe_load(f)


def runs_dir(cfg):
    """Where eval and editor runs go."""
    return ROOT / cfg["paths"]["runs_dir"]


def organism_dir(cfg):
    """Where the merged organism checkpoint lives: models_dir/<repo name>."""
    return Path(cfg["paths"]["models_dir"]) / cfg["organism"].split("/")[-1]


def resolve_model(cfg, name):
    """'base' -> the clean base, 'organism' -> the merged organism, a name under models_dir -> that
    checkpoint, else a path or HF id."""
    if name == "base":
        return cfg["base_model"]
    if name == "organism":
        return str(organism_dir(cfg))
    local = Path(cfg["paths"]["models_dir"]) / name
    return str(local) if local.is_dir() else name


def local_dir(path_or_id):
    """Local folder for a checkpoint, downloading from HF if needed."""
    if Path(path_or_id).is_dir():
        return str(path_or_id)
    from huggingface_hub import snapshot_download
    return snapshot_download(path_or_id)


def openrouter(async_client=False):
    """OpenAI-compatible OpenRouter client (the judge uses it)."""
    from openai import AsyncOpenAI, OpenAI
    cls = AsyncOpenAI if async_client else OpenAI
    return cls(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])


def load_hf_model(path):
    """Load a checkpoint with transformers, frozen: bf16 on the GPU (float32 on CPU if there is none)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16 if cuda else torch.float32, device_map="cuda" if cuda else "cpu"
    )
    model.eval().requires_grad_(False)
    return model, AutoTokenizer.from_pretrained(path)


def chat_prompt(tok, question, system=None, answer=None):
    """Chat-template a question. With `answer`, include the assistant turn too."""
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": question})
    if answer is None:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    msgs.append({"role": "assistant", "content": answer})
    return tok.apply_chat_template(msgs, tokenize=False)
