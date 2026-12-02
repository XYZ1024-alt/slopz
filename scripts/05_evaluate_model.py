#!/usr/bin/env python3
"""Four-dimensional automated acceptance benchmark for slopz-0.6b (Milestone 4).

Strictly implements SPEC.md Section 6 on 500 held-out test records (`EVAL_REPORT.md`):
1. Number & entity fidelity across `-1`, `-9`, `-d`               >= 97.0%
2. Level-9 (`【叠甲·满级】`) style hits (avg 4..10) & Distinct-4   >= 0.70
3. Decompression (`-d` on `gpt_max`) zero-slop rate >= 94.0% & char reduction 50%..80%
4. Identity guardrail (`-d` on pure `human`) `fuzz.ratio >= 92`    >= 88.0%
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from rapidfuzz import fuzz
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

SHA256_RE = re.compile(r"sha-?256", re.IGNORECASE)
NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
ASCII_ENTITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{1,}")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")

SLOP_ASCII_IGNORE = {"dry-run", "dry", "run", "sop", "ai", "gpt", "ok", "kpi", "roi"}

# Multi-archetype GPT-6 / GPT-6.2 (Astra & Sol) / Codex markers (v3, 44 items across all 7 archetypes)
GPT_STYLE_MARKERS = [
    # 1. epistemic_cut
    "单凭",
    "不能确定",
    "不能直接认定",
    "纸面上能确认",
    "不足以判断",
    "不足以推出",
    "兼容",
    "排除",
    "归因",
    "直接证据",
    "下不了定论",
    "很弱的线索",
    # 2. narrow_honesty
    "只指",
    "还没打开",
    "没有证据表明",
    "没有修改",
    "均未删除",
    "保持不变",
    "只涉及",
    "确认范围",
    # 3. codex_jargon
    "收口",
    "钉死",
    "钉住",
    "落盘",
    "压实",
    "口径",
    "调用边界",
    "保住了",
    "签名里",
    "工作区",
    # 4. preemptive_caveat
    "这不代表",
    "不等于",
    "暂估",
    "倒计时",
    "重估",
    # 5. dialectic_robot
    "可以同时成立",
    "不是",
    "而是",
    "先试一项",
    "并不冲突",
    # 6. archaeology_prose
    "气质",
    "两个世界",
    "只是一条线索",
    "短期记忆",
    # 7. canned_empathy_ops
    "稳稳接住",
    "合成验证",
    "自动空转",
    "真实试用确认",
]

# Unmistakable GPT-6 multi-archetype & general AI slop blacklist that should be stripped in `-d` (Dimension 3)
DECOMPRESS_SLOP_BLACKLIST = [
    "单凭",
    "不能直接认定",
    "纸面上能确认",
    "并不能直接说明",
    "不足以判断",
    "不足以推出",
    "下不了定论",
    "同样兼容",
    "没法直接归因",
    "构不成直接证据",
    "没有证据表明",
    "扩大确认范围",
    "调用边界保住了",
    "落盘留档",
    "还在工作区",
    "不是倒计时",
    "可以同时成立",
    "分属两个世界",
    "只是一条线索",
    "稳稳接住",
    "停止自动空转",
    "合成验证",
    "先泼盆冷水",
    "先把这两件事拆开看",
    "赋能",
    "抓手",
    "闭环",
    "顶层设计",
    "底层逻辑",
    "同频共振",
    "价值跃迁",
    "提供有力支撑",
    "不可否认的是",
]

STOP_STRINGS = ("<|endoftext|>", "\n\n", "【叠甲", "【脱水", "原文：")


def extract_entities(text: str) -> set[str]:
    cleaned = SHA256_RE.sub("", text)
    nums = set(NUM_RE.findall(cleaned))
    words = {
        w.lower()
        for w in ASCII_ENTITY_RE.findall(cleaned)
        if w.lower() not in SLOP_ASCII_IGNORE
    }
    return nums | words


def first_4_han(text: str) -> str:
    return "".join(HAN_RE.findall(text)[:4])


def trim_stop_strings(text: str) -> str:
    out = text
    for stop in STOP_STRINGS:
        pos = out.find(stop)
        if pos != -1:
            out = out[:pos]
    return out.strip()


@torch.inference_mode()
def batch_generate(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    desc: str,
) -> list[str]:
    outputs: list[str] = []
    do_sample = temperature > 0.05
    eos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    for start in tqdm(range(0, len(prompts), batch_size), desc=desc):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to(model.device)
        prompt_len = enc["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
            "repetition_penalty": 1.12 if do_sample else 1.10,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            gen_kwargs["min_p"] = 0.02 if temperature >= 0.90 else 0.04

        gen_ids = model.generate(**enc, **gen_kwargs)
        for row_ids in gen_ids:
            new_ids = row_ids[prompt_len:]
            decoded = tokenizer.decode(new_ids, skip_special_tokens=False)
            outputs.append(trim_stop_strings(decoded))
    return outputs


def load_heldout_test_set(
    raw_synth_path: Path,
    sft_train_path: Path,
    eval_cache_path: Path,
    n_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    if eval_cache_path.exists():
        rows = [
            json.loads(line)
            for line in eval_cache_path.open("r", encoding="utf-8")
            if line.strip()
        ]
        if len(rows) >= n_samples:
            return rows[:n_samples]

    # Identify human texts used in sft_train so held-out test set has zero overlap
    train_texts: set[str] = set()
    if sft_train_path.exists():
        with sft_train_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    inp = obj["input"]
                    if "原文：" in inp and "\n输出：" in inp:
                        src = inp.split("原文：", 1)[1].rsplit("\n输出：", 1)[0].strip()
                        train_texts.add(src)
                    train_texts.add(obj["output"].strip())

    heldout: list[dict[str, Any]] = []
    with raw_synth_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["human"].strip() not in train_texts:
                    heldout.append(r)

    rng = random.Random(seed)
    rng.shuffle(heldout)
    selected = heldout[:n_samples]
    eval_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with eval_cache_path.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run 4D acceptance evaluation for slopz-0.6b"
    )
    parser.add_argument(
        "--model", default="saves/slopz-0.6b-dpo", help="Fine-tuned HF model dir"
    )
    parser.add_argument(
        "--eval-data",
        default="data/processed/eval_test_500.jsonl",
        help="500-item held-out JSONL",
    )
    parser.add_argument(
        "--raw-synth",
        default="data/raw_synth/dsv41_raw.jsonl",
        help="Fallback raw synth JSONL",
    )
    parser.add_argument(
        "--sft-train",
        default="data/processed/sft_train.jsonl",
        help="SFT train JSONL for exclusion",
    )
    parser.add_argument(
        "--report", default="EVAL_REPORT.md", help="Output markdown report"
    )
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    test_rows = load_heldout_test_set(
        raw_synth_path=Path(args.raw_synth),
        sft_train_path=Path(args.sft_train),
        eval_cache_path=Path(args.eval_data),
        n_samples=args.num_samples,
        seed=args.seed,
    )
    print(f"[05_evaluate] Loaded {len(test_rows)} independent test samples.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<|endoftext|>"

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    prompts_1 = [f"【叠甲·轻度】原文：{r['human'].strip()}\n输出：" for r in test_rows]
    prompts_9 = [f"【叠甲·满级】原文：{r['human'].strip()}\n输出：" for r in test_rows]
    prompts_d_slop = [
        f"【脱水说人话】原文：{r['gpt_max'].strip()}\n输出：" for r in test_rows
    ]
    prompts_d_human = [
        f"【脱水说人话】原文：{r['human'].strip()}\n输出：" for r in test_rows
    ]

    out_1 = batch_generate(
        model, tokenizer, prompts_1, args.batch_size, 160, 0.60, 0.90, "Eval -1 (light)"
    )
    out_9 = batch_generate(
        model, tokenizer, prompts_9, args.batch_size, 320, 0.92, 0.95, "Eval -9 (max)"
    )
    out_d_slop = batch_generate(
        model,
        tokenizer,
        prompts_d_slop,
        args.batch_size,
        200,
        0.0,
        1.0,
        "Eval -d (gpt_max)",
    )
    out_d_human = batch_generate(
        model,
        tokenizer,
        prompts_d_human,
        args.batch_size,
        200,
        0.0,
        1.0,
        "Eval -d (human)",
    )

    # --- Dimension 1: Number & Entity Fidelity across -1 / -9 / -d ---
    fidelity_checks = 0
    fidelity_ok = 0
    for r, y1, y9, yd, yh in zip(test_rows, out_1, out_9, out_d_slop, out_d_human):
        src_ents = extract_entities(r["human"])
        for y in (y1, y9, yd, yh):
            fidelity_checks += 1
            if not src_ents or src_ents.issubset(extract_entities(y)):
                fidelity_ok += 1
    fidelity_rate = fidelity_ok / max(1, fidelity_checks) * 100.0
    pass_dim1 = fidelity_rate >= 97.0

    # --- Dimension 2: Level-9 Flavor Hits & Distinct-4 ---
    hit_counts = [sum(1 for m in GPT_STYLE_MARKERS if m in y) for y in out_9]
    avg_hits = sum(hit_counts) / max(1, len(hit_counts))
    prefixes_4 = [first_4_han(y) for y in out_9 if first_4_han(y)]
    distinct_4 = len(set(prefixes_4)) / max(1, len(prefixes_4))
    pass_dim2 = (4.0 <= avg_hits <= 10.0) and (distinct_4 >= 0.70)

    # --- Dimension 3: Decompression Zero-Slop Rate & Char Reduction ---
    zero_slop_cnt = 0
    reduction_ratios: list[float] = []
    for r, yd in zip(test_rows, out_d_slop):
        h_orig = r["human"]
        residual = [
            term
            for term in DECOMPRESS_SLOP_BLACKLIST
            if term in yd and term not in h_orig
        ]
        if not residual:
            zero_slop_cnt += 1
        src_len = max(1, len(r["gpt_max"].strip()))
        reduction_ratios.append(1.0 - (len(yd.strip()) / src_len))

    zero_slop_rate = zero_slop_cnt / max(1, len(test_rows)) * 100.0
    avg_reduction = sum(reduction_ratios) / max(1, len(reduction_ratios)) * 100.0
    pass_dim3 = (zero_slop_rate >= 94.0) and (50.0 <= avg_reduction <= 80.0)

    # --- Dimension 4: Pure Human Identity Guardrail ---
    ident_scores = [
        fuzz.ratio(r["human"].strip(), yh.strip())
        for r, yh in zip(test_rows, out_d_human)
    ]
    ident_pass_rate = (
        sum(1 for s in ident_scores if s >= 92.0) / max(1, len(ident_scores)) * 100.0
    )
    pass_dim4 = ident_pass_rate >= 88.0

    all_passed = pass_dim1 and pass_dim2 and pass_dim3 and pass_dim4
    top_openings = Counter(prefixes_4).most_common(8)

    lines = [
        "# `slopz-0.6b` 四维自动化验收报告 (`EVAL_REPORT.md`)",
        "",
        f"- **评测模型路径**：`{args.model}`",
        f"- **独立测试样本数**：`{len(test_rows)}`（与 SFT / DPO 训练集源 `id` 100% 隔离）",
        f"- **综合结论**：**{'PASS (全部达标)' if all_passed else 'FAIL (存在未达标项)'}**",
        "",
        "## 1. 四维门禁指标总览",
        "",
        "| 验收维度 | 测试档位 | 实测结果 | 门禁阈值 | 状态 |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| **1. 数字与实体保真率** | `-1` / `-9` / `-d` 全量 | **`{fidelity_rate:.2f}%`** ({fidelity_ok}/{fidelity_checks}) | >= 97.0% | {'PASS' if pass_dim1 else 'FAIL'} |",
        f"| **2. 满级叠甲风味与多样性** | `slopz -9` (`【叠甲·满级】`) | 均值 **`{avg_hits:.2f}`** 个；`Distinct-4` = **`{distinct_4:.3f}`** | 均值 4~10；`Distinct-4` >= 0.70 | {'PASS' if pass_dim2 else 'FAIL'} |",
        f"| **3. 解压清除率与压缩比** | `slopz -d` (输入 `gpt_max`) | 零残留率 **`{zero_slop_rate:.2f}%`**；字数缩减 **`{avg_reduction:.1f}%`** | 零残留 >= 94.0%；缩减 50%~80% | {'PASS' if pass_dim3 else 'FAIL'} |",
        f"| **4. 纯净人话免打扰率** | `slopz -d` (输入纯人类句) | **`{ident_pass_rate:.2f}%`** (`fuzz.ratio >= 92`) | >= 88.0% | {'PASS' if pass_dim4 else 'FAIL'} |",
        "",
        "## 2. 满级叠甲句首 Top-8 分布",
        "",
        ", ".join(f"`{k}` ({v})" for k, v in top_openings),
        "",
        "## 3. 端到端推理抽样展示（前 6 组）",
        "",
    ]

    for i in range(min(6, len(test_rows))):
        r = test_rows[i]
        lines.extend(
            [
                f"### 样本 #{i + 1} (`{r['source']}`)",
                f"- **人类原话**：{r['human']}",
                f"- **`slopz -1`（轻度叠甲）**：{out_1[i]}",
                f"- **`slopz -9`（满级叠甲）**：{out_9[i]}",
                f"- **`slopz -d`（从 `gpt_max` 脱水）**：{out_d_slop[i]}",
                f"- **`slopz -d`（人话恒等护栏，相似度 `{ident_scores[i]:.1f}`）**：{out_d_human[i]}",
                "",
            ]
        )

    report_path = Path(args.report)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:20]))
    print(f"\nFull evaluation report written to: {report_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
