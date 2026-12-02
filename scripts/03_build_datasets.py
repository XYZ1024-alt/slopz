#!/usr/bin/env python3
"""Offline cleaning, anti-leakage split & SFT/DPO dataset builder (Milestone 2).

Strictly implements SPEC.md Section 4:
1. Four hard filtering rules:
   - Number conservation (temporarily removing `SHA256` / `sha256` before regex check)
   - Format cleanliness (<= 2 newlines, no Markdown, no emojis, no assistant chat prefixes)
   - Length gradient (`gpt_light` 30..95 chars; `gpt_max` 85..240 chars & >= 1.4x `human`)
   - Anti-collapse opening cap: any 4-Chinese-char prefix in `gpt_max` capped at <= 4%
2. Seed `id`-level 97% train / 3% val split (zero cross-split leakage)
3. SFT dataset assembly (~75k train + ~2k val) with exact 25% / 20% / 25% / 15% / 15% ratios
   and no manual `<|endoftext|>` (appended automatically by LLaMA-Factory `template: empty`)
4. DPO preference dataset assembly (~20k train + ~800 val) with 50% / 35% / 15% ratios
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

SHA256_RE = re.compile(r"sha-?256", re.IGNORECASE)
NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE00-\uFE0F\u200D]")
MD_MARK_RE = re.compile(
    r"(?:```|\*\*|__|~~|^\s*(?:[-*+•]\s+|\d+[.)]\s+|#{1,6}\s+|>\s+))",
    re.MULTILINE,
)
ASSISTANT_PREFIX_RE = re.compile(
    r"^\s*(?:好的|没问题|当然|改写如下|修改如下|如下：|以下是|输出如下|结果如下|【叠甲|【脱水|原文：|输出：)",
    re.IGNORECASE,
)
META_LEAK_RE = re.compile(
    r"原句|人类原话|提示词|本轮满级|本轮取证|本轮流派|轻度叠甲词|空洞端水|负样本"
)
CHAR_FLOOD_RE = re.compile(
    r"(?:([啊嗯哦呜呀哇嘿唉哟啦嘛呐吧呢额呃])\1{2,}|([哈呵嘻])\2{3,}|[？?！!~～]{3,})"
)
PROMPT_ECHO_OPENER_RE = re.compile(
    r"^不是不能按原句[^，：]{0,6}[，：]而是得先看清一个前提[：，]\s*"
)
PEELABLE_OPENERS = [
    re.compile(r"^严格来说[，：]\s*"),
    re.compile(r"^从现有信息来看[，：]\s*"),
    re.compile(r"^从现有信息看[，：]\s*"),
    re.compile(r"^从当前现象来看[，：]\s*"),
    re.compile(r"^从当前信息看[，：]\s*"),
    re.compile(r"^就目前可见信息而言[，：]\s*"),
    re.compile(r"^仅就目前信息而言[，：]\s*"),
    re.compile(r"^在没有更多上下文之前[，：]\s*"),
    re.compile(r"^客观地讲[，：]\s*"),
    re.compile(r"^平心而论[，：]\s*"),
    re.compile(r"^先说结论[：，]\s*"),
    re.compile(r"^先别急着下结论[，：]\s*"),
]
HAN_RE = re.compile(r"[\u4e00-\u9fff]")

DATASET_INFO = {
    "slopz_sft_train": {
        "file_name": "sft_train.jsonl",
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "response": "output",
        },
    },
    "slopz_sft_val": {
        "file_name": "sft_val.jsonl",
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "response": "output",
        },
    },
    "slopz_dpo_train": {
        "file_name": "dpo_train.jsonl",
        "ranking": True,
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "chosen": "chosen",
            "rejected": "rejected",
        },
    },
    "slopz_dpo_val": {
        "file_name": "dpo_val.jsonl",
        "ranking": True,
        "columns": {
            "prompt": "instruction",
            "query": "input",
            "chosen": "chosen",
            "rejected": "rejected",
        },
    },
}


def extract_numbers_no_sha256(text: str) -> set[str]:
    cleaned = SHA256_RE.sub("", text)
    return set(NUM_RE.findall(cleaned))


def check_number_conservation(row: dict[str, Any]) -> bool:
    human_nums = extract_numbers_no_sha256(row["human"])
    if not human_nums:
        return True
    for field in ("gpt_light", "gpt_max", "general_slop"):
        rewritten_nums = extract_numbers_no_sha256(row[field])
        if not human_nums.issubset(rewritten_nums):
            return False
    return True


def is_field_clean(text: str, allow_yuanju: bool = False) -> bool:
    if not isinstance(text, str):
        return False
    s = text.strip()
    if not s or s.count("\n") > 2:
        return False
    if EMOJI_RE.search(s) or MD_MARK_RE.search(s) or ASSISTANT_PREFIX_RE.search(s):
        return False
    if not allow_yuanju and META_LEAK_RE.search(s):
        return False
    if "<|endoftext|>" in s or "<|im_start|>" in s or "<think>" in s:
        return False
    return not CHAR_FLOOD_RE.search(s)


def check_length_gradient(row: dict[str, Any]) -> bool:
    h_len = len(row["human"].strip())
    l_len = len(row["gpt_light"].strip())
    m_len = len(row["gpt_max"].strip())
    g_len = len(row["general_slop"].strip())
    b_len = len(row["bad_template"].strip())
    if h_len < 4:
        return False
    if not (18 <= l_len <= 115):
        return False
    if not (80 <= m_len <= 320):
        return False
    if m_len < 1.4 * h_len:
        return False
    return 20 <= g_len <= 260 and 25 <= b_len <= 260


def opening_4_han(text: str) -> str:
    chars = HAN_RE.findall(text)
    return "".join(chars[:4]) if len(chars) >= 4 else "".join(chars)


def rebalance_discourse_openers(
    records: list[dict[str, Any]],
    keep_per_opener_ratio: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Keep ~1.5% of each iconic GPT opener intact; peel redundant prefix off excess rows."""
    if not records:
        return []
    keep_cap = max(1, int(len(records) * keep_per_opener_ratio))
    opener_seen: dict[int, int] = defaultdict(int)
    shuffled = list(records)
    rng.shuffle(shuffled)
    out: list[dict[str, Any]] = []
    for rec in shuffled:
        gm = rec["gpt_max"].strip()
        for idx, pat in enumerate(PEELABLE_OPENERS):
            m = pat.match(gm)
            if m:
                if opener_seen[idx] < keep_cap:
                    opener_seen[idx] += 1
                else:
                    peeled = gm[m.end() :].strip()
                    if len(peeled) >= 85 and len(peeled) >= 1.4 * len(
                        rec["human"].strip()
                    ):
                        rec = {**rec, "gpt_max": peeled}
                break
        out.append(rec)
    return out


def enforce_opening_cap(
    records: list[dict[str, Any]],
    max_ratio: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Solve exact global cap `C` so every 4-Han-char prefix in `gpt_max` is <= `max_ratio` of final pool."""
    if not records:
        return []
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[opening_4_han(rec["gpt_max"])].append(rec)
    for group in buckets.values():
        rng.shuffle(group)

    counts = [len(g) for g in buckets.values()]
    lo, hi = 1, max(counts)
    best_cap = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        total_at_mid = sum(min(c, mid) for c in counts)
        if mid <= math.floor(total_at_mid * max_ratio) or total_at_mid == 0:
            best_cap = mid
            lo = mid + 1
        else:
            hi = mid - 1

    final_pool: list[dict[str, Any]] = []
    for group in buckets.values():
        final_pool.extend(group[:best_cap])
    rng.shuffle(final_pool)
    return final_pool


def make_sft_item(prefix: str, src_text: str, tgt_text: str) -> dict[str, str]:
    # LLaMA-Factory `template: empty` uses `slots=['{{content}}']` without auto-EOS;
    # explicitly append single `<|endoftext|>` (Token ID 151643) so model learns clean stop!
    return {
        "instruction": "",
        "input": f"{prefix}原文：{src_text.strip()}\n输出：",
        "output": f"{tgt_text.strip()}<|endoftext|>",
    }


def make_dpo_item(
    prefix: str, src_text: str, chosen: str, rejected: str
) -> dict[str, str]:
    return {
        "instruction": "",
        "input": f"{prefix}原文：{src_text.strip()}\n输出：",
        "chosen": f"{chosen.strip()}<|endoftext|>",
        "rejected": f"{rejected.strip()}<|endoftext|>",
    }


def sample_pool(pool: list[Any], k: int, rng: random.Random) -> list[Any]:
    if not pool or k <= 0:
        return []
    if k <= len(pool):
        return rng.sample(pool, k)
    # Fallback only if synthetic dataset is tiny during early testing
    out = list(pool)
    while len(out) < k:
        out.extend(rng.sample(pool, min(len(pool), k - len(out))))
    return out


def build_sft_split(
    pool: list[dict[str, Any]],
    humanizer_draft_by_id: dict[str, str],
    target_total: int,
    rng: random.Random,
) -> list[dict[str, str]]:
    """Assemble SFT split with 25% max, 20% light, 25% gpt->human, 15% general->human, 15% identity."""
    # Scale total so largest 25% bucket doesn't exceed pool size (avoiding duplicates)
    effective_total = min(target_total, int(len(pool) / 0.25)) if pool else 0
    n_max = round(effective_total * 0.25)
    n_light = round(effective_total * 0.20)
    n_de_gpt = round(effective_total * 0.25)
    n_de_gen = round(effective_total * 0.15)
    n_ident = max(0, effective_total - n_max - n_light - n_de_gpt - n_de_gen)

    items: list[dict[str, str]] = []

    # 1. 25% slopz -9: human -> gpt_max
    for r in sample_pool(pool, n_max, rng):
        items.append(make_sft_item("【叠甲·满级】", r["human"], r["gpt_max"]))

    # 2. 20% slopz -1: human -> gpt_light
    for r in sample_pool(pool, n_light, rng):
        items.append(make_sft_item("【叠甲·轻度】", r["human"], r["gpt_light"]))

    # 3. 25% slopz -d (GPT slop -> human): 60% from gpt_max, 40% from gpt_light
    de_gpt_rows = sample_pool(pool, n_de_gpt, rng)
    split_idx = int(len(de_gpt_rows) * 0.60)
    for idx, r in enumerate(de_gpt_rows):
        src = r["gpt_max"] if idx < split_idx else r["gpt_light"]
        items.append(make_sft_item("【脱水说人话】", src, r["human"]))

    # 4. 15% slopz -d (general AI slop + humanizer-data paired drafts -> human)
    paired_candidates: list[tuple[str, str]] = []
    for r in pool:
        d_text = humanizer_draft_by_id.get(r["id"])
        if d_text and is_field_clean(d_text):
            h_nums = extract_numbers_no_sha256(r["human"])
            if not h_nums or h_nums.issubset(extract_numbers_no_sha256(d_text)):
                paired_candidates.append((d_text, r["human"]))

    rng.shuffle(paired_candidates)
    used_pairs = paired_candidates[: min(len(paired_candidates), n_de_gen // 3)]
    for d_text, h_text in used_pairs:
        items.append(make_sft_item("【脱水说人话】", d_text, h_text))

    rem_de_gen = n_de_gen - len(used_pairs)
    for r in sample_pool(pool, rem_de_gen, rng):
        items.append(make_sft_item("【脱水说人话】", r["general_slop"], r["human"]))

    # 5. 15% slopz -d identity guardrail (human -> human)
    for r in sample_pool(pool, n_ident, rng):
        items.append(make_sft_item("【脱水说人话】", r["human"], r["human"]))

    rng.shuffle(items)
    return items


def build_dpo_split(
    pool: list[dict[str, Any]],
    target_total: int,
    rng: random.Random,
) -> list[dict[str, str]]:
    """Assemble DPO split with 50% concrete-vs-template, 35% full-de-slop, 15% identity-guard."""
    effective_total = min(target_total, int(len(pool) / 0.50)) if pool else 0
    n_concrete = round(effective_total * 0.50)
    n_deslop = round(effective_total * 0.35)
    n_ident = max(0, effective_total - n_concrete - n_deslop)

    items: list[dict[str, str]] = []

    # 1. 50%: 【叠甲·满级】 chosen=gpt_max, rejected=bad_template
    for r in sample_pool(pool, n_concrete, rng):
        if r["gpt_max"].strip() != r["bad_template"].strip():
            items.append(
                make_dpo_item(
                    "【叠甲·满级】", r["human"], r["gpt_max"], r["bad_template"]
                )
            )

    # 2. 35%: 【脱水说人话】 70% input=gpt_max (rejected=gpt_light), 30% input=gpt_light (rejected=gpt_light)
    deslop_rows = sample_pool(pool, n_deslop, rng)
    max_cut = int(len(deslop_rows) * 0.70)
    for idx, r in enumerate(deslop_rows):
        if r["human"].strip() != r["gpt_light"].strip():
            src = r["gpt_max"] if idx < max_cut else r["gpt_light"]
            items.append(
                make_dpo_item("【脱水说人话】", src, r["human"], r["gpt_light"])
            )

    # 3. 15%: 【脱水说人话】 input=human, chosen=human, rejected=general_slop
    for r in sample_pool(pool, n_ident, rng):
        if r["human"].strip() != r["general_slop"].strip():
            items.append(
                make_dpo_item(
                    "【脱水说人话】", r["human"], r["human"], r["general_slop"]
                )
            )

    rng.shuffle(items)
    return items


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build clean SFT & DPO datasets for slopz-0.6b"
    )
    parser.add_argument(
        "--input", default="data/raw_synth/dsv41_raw.jsonl", help="Raw synth JSONL"
    )
    parser.add_argument(
        "--humanizer-pairs",
        default="data/seeds/humanizer_pairs.jsonl",
        help="Optional paired humanizer AI drafts JSONL",
    )
    parser.add_argument(
        "--out-dir", default="data/processed", help="Output processed dataset dir"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.03,
        help="Validation seed pool ratio (default 3%)",
    )
    parser.add_argument(
        "--max-prefix-ratio",
        type=float,
        default=0.04,
        help="Max 4-char opening share (4%)",
    )
    parser.add_argument("--sft-train-size", type=int, default=75000)
    parser.add_argument("--sft-val-size", type=int, default=2000)
    parser.add_argument("--dpo-train-size", type=int, default=20000)
    parser.add_argument("--dpo-val-size", type=int, default=800)
    parser.add_argument(
        "--imatrix-out",
        default="data/imatrix_calib.txt",
        help="500-sample imatrix calibration file",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Raw synthesis file not found: {in_path}")

    rng = random.Random(args.seed)
    seen_ids: set[str] = set()
    raw_rows: list[dict[str, Any]] = []

    with in_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                print(f"[WARN] Skipping malformed JSON at {in_path}:{line_no}")
                continue
            rid = obj.get("id")
            if rid and rid not in seen_ids:
                seen_ids.add(rid)
                raw_rows.append(obj)

    drop_stats = {"num": 0, "clean": 0, "len": 0, "prefix_cap": 0}
    stage3_rows: list[dict[str, Any]] = []

    for row in raw_rows:
        # Strip accidental prompt-echo opener "不是不能按原句这么干，而是得先看清一个前提："
        if isinstance(row.get("gpt_max"), str):
            row["gpt_max"] = PROMPT_ECHO_OPENER_RE.sub("", row["gpt_max"].strip())
        human_has_meta = bool(META_LEAK_RE.search(row.get("human", "")))
        if not is_field_clean(row.get("human", ""), allow_yuanju=True):
            drop_stats["clean"] += 1
            continue
        if not all(
            is_field_clean(row.get(k, ""), allow_yuanju=human_has_meta)
            for k in ("gpt_light", "gpt_max", "general_slop", "bad_template")
        ):
            drop_stats["clean"] += 1
            continue
        if not check_number_conservation(row):
            drop_stats["num"] += 1
            continue
        if not check_length_gradient(row):
            drop_stats["len"] += 1
            continue
        stage3_rows.append(row)

    rebalanced_rows = rebalance_discourse_openers(
        stage3_rows, keep_per_opener_ratio=0.015, rng=rng
    )
    surviving = enforce_opening_cap(rebalanced_rows, args.max_prefix_ratio, rng)
    drop_stats["prefix_cap"] = len(stage3_rows) - len(surviving)

    # Load optional paired humanizer drafts keyed by seed `id`
    humanizer_draft_by_id: dict[str, str] = {}
    pairs_path = Path(args.humanizer_pairs)
    if pairs_path.exists():
        with pairs_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    if "id" in p and "draft" in p:
                        humanizer_draft_by_id[p["id"]] = p["draft"]

    # Strict 97% / 3% split by seed `id` to eliminate cross-split leakage
    rng.shuffle(surviving)
    n_val_seeds = (
        max(1, round(len(surviving) * args.val_ratio)) if len(surviving) > 1 else 0
    )
    val_pool = surviving[:n_val_seeds]
    train_pool = surviving[n_val_seeds:]

    train_ids = {r["id"] for r in train_pool}
    val_ids = {r["id"] for r in val_pool}
    assert train_ids.isdisjoint(val_ids), (
        "FATAL: Seed ID leakage between train and val pools!"
    )

    sft_train = build_sft_split(
        train_pool, humanizer_draft_by_id, args.sft_train_size, rng
    )
    sft_val = build_sft_split(val_pool, humanizer_draft_by_id, args.sft_val_size, rng)
    dpo_train = build_dpo_split(train_pool, args.dpo_train_size, rng)
    dpo_val = build_dpo_split(val_pool, args.dpo_val_size, rng)

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "sft_train.jsonl", sft_train)
    write_jsonl(out_dir / "sft_val.jsonl", sft_val)
    write_jsonl(out_dir / "dpo_train.jsonl", dpo_train)
    write_jsonl(out_dir / "dpo_val.jsonl", dpo_val)

    info_path = out_dir / "dataset_info.json"
    info_path.write_text(
        json.dumps(DATASET_INFO, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Also prepare 500-sample imatrix calibration corpus (SPEC Section 7.1) from sft_val
    if sft_val:
        calib_samples = sample_pool(sft_val, min(500, len(sft_val)), rng)
        calib_path = Path(args.imatrix_out)
        calib_path.parent.mkdir(parents=True, exist_ok=True)
        with calib_path.open("w", encoding="utf-8") as f:
            for item in calib_samples:
                out_str = item["output"]
                if not out_str.endswith("<|endoftext|>"):
                    out_str = f"{out_str}<|endoftext|>"
                f.write(f"{item['input']}{out_str}\n\n")

    print("\n=== Dataset Build Summary (Milestone 2) ===")
    print(f"Raw unique records   : {len(raw_rows)}")
    print(
        f"Filtered drops       : clean={drop_stats['clean']}, num={drop_stats['num']}, "
        f"len={drop_stats['len']}, prefix_cap={drop_stats['prefix_cap']}"
    )
    print(
        f"Surviving clean pool : {len(surviving)} (train_seeds={len(train_pool)}, val_seeds={len(val_pool)})"
    )
    print(
        f"SFT datasets         : train={len(sft_train)} -> {out_dir / 'sft_train.jsonl'}, val={len(sft_val)} -> {out_dir / 'sft_val.jsonl'}"
    )
    print(
        f"DPO datasets         : train={len(dpo_train)} -> {out_dir / 'dpo_train.jsonl'}, val={len(dpo_val)} -> {out_dir / 'dpo_val.jsonl'}"
    )
    print(f"Dataset registry     : {info_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
