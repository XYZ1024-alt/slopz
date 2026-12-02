from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from llama_cpp import Llama

LevelType = Literal["1", "9", "d"]

LEVEL_CONFIG = {
    "1": {
        "prefix": "【叠甲·轻度】",
        "temperature": 0.60,
        "top_p": 0.90,
        "min_p": 0.05,
        "repeat_penalty": 1.10,
        "max_tokens": 160,
    },
    "9": {
        "prefix": "【叠甲·满级】",
        "temperature": 0.92,
        "top_p": 0.95,
        "min_p": 0.02,
        "repeat_penalty": 1.12,
        "max_tokens": 320,
    },
    "d": {
        "prefix": "【脱水说人话】",
        "temperature": 0.15,
        "top_p": 0.85,
        "min_p": 0.08,
        "repeat_penalty": 1.12,
        "max_tokens": 200,
    },
}

STOP_TOKENS = ["<|endoftext|>", "\n\n", "【叠甲", "【脱水", "原文："]

DEFAULT_HF_REPO = "XYZ10124/slopz-0.6b-GGUF"
DEFAULT_HF_FILENAME = "slopz-0.6b-q4_k_m.gguf"


def _resolve_default_model_path(explicit_path: str | None) -> str:
    if explicit_path:
        return explicit_path
    env_path = os.getenv("SLOPZ_MODEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    cwd_candidate = Path("./dist/slopz-0.6b-q4_k_m.gguf")
    if cwd_candidate.exists():
        return str(cwd_candidate)
    pkg_root_candidate = Path(__file__).resolve().parent.parent / "dist" / "slopz-0.6b-q4_k_m.gguf"
    if pkg_root_candidate.exists():
        return str(pkg_root_candidate)
    try:
        from huggingface_hub import hf_hub_download

        repo_id = os.getenv("SLOPZ_HF_REPO", DEFAULT_HF_REPO)
        filename = os.getenv("SLOPZ_HF_FILENAME", DEFAULT_HF_FILENAME)
        return hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception:
        return env_path or str(cwd_candidate)


class SlopzEngine:
    def __init__(self, model_path: str | None = None, n_threads: int = 6, n_ctx: int = 1024):
        resolved_path = _resolve_default_model_path(model_path)
        if not os.path.exists(resolved_path):
            raise FileNotFoundError(
                f"GGUF model file not found at {resolved_path!r}. "
                "Pass -m /path/to/slopz-0.6b-q4_k_m.gguf or set SLOPZ_MODEL_PATH."
            )
        self.llm = Llama(
            model_path=resolved_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            verbose=False,
        )

    def transform(self, text: str, level: LevelType = "9") -> str:
        if level not in LEVEL_CONFIG:
            raise ValueError(f"Unsupported slopz level: {level}")
        cfg = LEVEL_CONFIG[level]
        prompt = f"{cfg['prefix']}原文：{text.strip()}\n输出："
        res = self.llm(
            prompt,
            max_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            min_p=cfg["min_p"],
            repeat_penalty=cfg["repeat_penalty"],
            stop=STOP_TOKENS,
        )
        return res["choices"][0]["text"].strip()
