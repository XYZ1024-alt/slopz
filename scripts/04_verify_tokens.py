#!/usr/bin/env python3
"""Pre-training Token IDs & Label Masking hard gate for slopz-0.6b (Milestone 3).

Strictly implements SPEC.md Section 5.1:
Loads 5 samples via LLaMA-Factory's data pipeline (`template: empty`, `Qwen/Qwen3-0.6B-Base`)
and asserts:
1. Decoded `input_ids` contains NO `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`;
2. Every token up to and including `输出：` has `labels == -100`;
3. Sequence ends with a single `<|endoftext|>` (Token ID 151643) as final supervised token.
"""

from __future__ import annotations

import argparse
import inspect
import sys

FORBIDDEN_MARKERS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
EXPECTED_EOS_ID = 151643  # Qwen3 `<|endoftext|>`


def load_sft_dataset(config_path: str, max_samples: int = 50):
    import yaml
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer

    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)
    raw_cfg["max_samples"] = max_samples
    raw_cfg["preprocessing_num_workers"] = 2
    model_args, data_args, training_args, _, _ = get_train_args(raw_cfg)
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)

    sig = inspect.signature(get_dataset)
    kwargs = {
        "template": template,
        "model_args": model_args,
        "data_args": data_args,
        "training_args": training_args,
        "stage": "sft",
        **tokenizer_module,
    }
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    dataset_module = get_dataset(**filtered_kwargs)
    train_dataset = dataset_module["train_dataset"]
    return tokenizer, train_dataset


def verify_sample(idx: int, sample: dict, tokenizer) -> None:
    input_ids: list[int] = list(sample["input_ids"])
    labels: list[int] = list(sample["labels"])

    assert len(input_ids) == len(labels), f"Sample {idx}: len(input_ids) != len(labels)"

    full_decoded = tokenizer.decode(input_ids, skip_special_tokens=False)
    for bad in FORBIDDEN_MARKERS:
        assert bad not in full_decoded, (
            f"Sample {idx} FAILED Redline 2: forbidden marker {bad!r} found in:\n{full_decoded}"
        )

    # Locate first supervised token (where label != -100)
    sup_indices = [i for i, lbl in enumerate(labels) if lbl != -100]
    assert sup_indices, f"Sample {idx}: all labels are -100!"
    split_idx = sup_indices[0]

    assert all(lbl == -100 for lbl in labels[:split_idx]), (
        f"Sample {idx}: non -100 label appeared before split_idx={split_idx}"
    )
    assert all(labels[i] == input_ids[i] for i in range(split_idx, len(labels))), (
        f"Sample {idx}: supervised labels[split_idx:] do not match input_ids[split_idx:]"
    )

    masked_prefix = tokenizer.decode(input_ids[:split_idx], skip_special_tokens=False)
    supervised_suffix = tokenizer.decode(
        input_ids[split_idx:], skip_special_tokens=False
    )

    assert masked_prefix.endswith("输出："), (
        f"Sample {idx} FAILED mask boundary: masked prefix does not end with '输出：'!\n"
        f"Got masked_prefix={masked_prefix!r}"
    )

    assert input_ids[-1] == EXPECTED_EOS_ID and labels[-1] == EXPECTED_EOS_ID, (
        f"Sample {idx} FAILED EOS check: expected final token ID {EXPECTED_EOS_ID} (<|endoftext|>), "
        f"got input_ids[-1]={input_ids[-1]}, labels[-1]={labels[-1]}"
    )
    eos_count = labels[split_idx:].count(EXPECTED_EOS_ID)
    assert eos_count == 1, (
        f"Sample {idx} FAILED single-EOS check: expected 1 <|endoftext|> (151643), found {eos_count}"
    )

    print(
        f"\n[Sample #{idx} PASS] total_tokens={len(input_ids)} | masked={split_idx} | supervised={len(input_ids) - split_idx}"
    )
    print(f"  Masked (labels=-100) : {masked_prefix!r}")
    print(f"  Supervised target    : {supervised_suffix!r}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Qwen3-0.6B-Base token IDs and label masking"
    )
    parser.add_argument(
        "--config", default="configs/slopz_0.6b_sft.yaml", help="SFT YAML config path"
    )
    parser.add_argument(
        "--num-samples", type=int, default=5, help="Number of samples to inspect"
    )
    args = parser.parse_args()

    print(
        f"[04_verify_tokens] Loading tokenizer & dataset via LLaMA-Factory ({args.config}) ..."
    )
    tokenizer, train_ds = load_sft_dataset(args.config)
    eos_str = tokenizer.convert_ids_to_tokens(EXPECTED_EOS_ID)
    print(
        f"[04_verify_tokens] Dataset size={len(train_ds)} | ID {EXPECTED_EOS_ID} -> {eos_str!r}"
    )

    n = min(args.num_samples, len(train_ds))
    if n == 0:
        print("[FAIL] Dataset is empty!", file=sys.stderr)
        return 1

    step = max(1, len(train_ds) // n)
    for i in range(n):
        row_idx = i * step
        verify_sample(i + 1, train_ds[row_idx], tokenizer)

    print("\n" + "=" * 70)
    print(
        f"[ALL {n} SAMPLES PASSED] Zero chat-template contamination, exact '输出：' mask, single <|endoftext|> (151643)!"
    )
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
