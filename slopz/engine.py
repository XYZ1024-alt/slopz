from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from llama_cpp import Llama, StoppingCriteriaList

LevelType = Literal["1", "9", "d"]

LEVEL_CONFIG = {
    "1": {
        "prefix": "【叠甲·轻度】",
        "temperature": 0.60,
        "top_p": 0.90,
        "min_p": 0.05,
        "repeat_penalty": 1.10,
        "frequency_penalty": 0.10,
        "max_tokens": 160,
    },
    "9": {
        "prefix": "【叠甲·满级】",
        "temperature": 0.92,
        "top_p": 0.95,
        "min_p": 0.02,
        "repeat_penalty": 1.12,
        "frequency_penalty": 0.10,
        "max_tokens": 320,
    },
    "d": {
        "prefix": "【脱水说人话】",
        "temperature": 0.15,
        "top_p": 0.85,
        "min_p": 0.08,
        "repeat_penalty": 1.12,
        "frequency_penalty": 0.35,
        "max_tokens": 200,
    },
}

STOP_TOKENS = ["<|endoftext|>", "\n\n", "【叠甲", "【脱水", "原文："]

_TRAIL_CHAR_LOOP_RE = re.compile(r"([，,、\s]*)([^\s\dA-Za-z。！？….\-])\2{3,}$")
_TRAIL_PHRASE_LOOP_RE = re.compile(r"(.{2,20}?)\1{2,}$")


def _make_repetition_stopper(
    prompt_len: int,
    triggered: list[bool],
    max_single_repeat: int = 4,
    max_ngram_repeat: int = 3,
):
    """Stop generation early if the model falls into a degenerate token or short-ngram loop."""

    def _stop(input_ids, _logits) -> bool:
        gen = input_ids[prompt_len:]
        n = len(gen)
        if n >= max_single_repeat:
            last = gen[-1]
            if all(t == last for t in gen[-max_single_repeat:]):
                triggered[0] = True
                return True
        max_k = min(10, n // max_ngram_repeat)
        for k in range(2, max_k + 1):
            unit = gen[-k:]
            if all(
                bool((gen[n - (r + 1) * k : n - r * k] == unit).all())
                for r in range(1, max_ngram_repeat)
            ):
                triggered[0] = True
                return True
        return False

    return _stop


def _clean_degenerate_tail(text: str) -> str:
    """Trim runaway trailing repetition if the repetition stopper fired."""
    s = text.strip()
    s = _TRAIL_CHAR_LOOP_RE.sub("", s).strip()
    m = _TRAIL_PHRASE_LOOP_RE.search(s)
    if m:
        s = s[: m.start() + len(m.group(1))].strip()
    return s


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
    pkg_root_candidate = (
        Path(__file__).resolve().parent.parent / "dist" / "slopz-0.6b-q4_k_m.gguf"
    )
    if pkg_root_candidate.exists():
        return str(pkg_root_candidate)
    try:
        from huggingface_hub import hf_hub_download

        repo_id = os.getenv("SLOPZ_HF_REPO", DEFAULT_HF_REPO)
        filename = os.getenv("SLOPZ_HF_FILENAME", DEFAULT_HF_FILENAME)
        return hf_hub_download(repo_id=repo_id, filename=filename)
    except (ImportError, OSError, RuntimeError) as exc:
        fallback = env_path or str(cwd_candidate)
        raise FileNotFoundError(
            f"GGUF model file not found locally ({fallback!r}) and Hugging Face download failed: {exc}. "
            "Pass -m /path/to/slopz-0.6b-q4_k_m.gguf or set SLOPZ_MODEL_PATH."
        ) from exc


class SlopzEngine:
    def __init__(
        self, model_path: str | None = None, n_threads: int = 6, n_ctx: int = 1024
    ):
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
        prompt_len = len(self.llm.tokenize(prompt.encode("utf-8"), add_bos=False))
        triggered = [False]
        stopper = _make_repetition_stopper(prompt_len, triggered)
        res = self.llm(
            prompt,
            max_tokens=cfg["max_tokens"],
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            min_p=cfg["min_p"],
            repeat_penalty=cfg["repeat_penalty"],
            frequency_penalty=cfg["frequency_penalty"],
            stop=STOP_TOKENS,
            stopping_criteria=StoppingCriteriaList([stopper]),
        )
        out = res["choices"][0]["text"].strip()
        return _clean_degenerate_tail(out) if triggered[0] else out
