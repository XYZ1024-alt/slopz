#!/usr/bin/env python3
"""20-sample API connectivity, JSON format, anti-collapse & throughput smoke test.

Strictly implements SPEC.md Redline 1 & Step 2:
- Synthesizes 20 samples (from `data/seeds/seeds_25k.jsonl` if available, else built-in seeds)
- Verifies all 4 JSON fields (`gpt_light`, `gpt_max`, `general_slop`, `bad_template`) are non-empty
- Verifies zero whitespace-only truncations and checks number conservation
- Verifies opening-angle diversity (`Distinct-4` on `gpt_max` opening 4 Chinese chars)
- Prints throughput estimate + first 5 full samples for rapid manual inspection
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BUILTIN_SMOKE_SEEDS = [
    # Ultra-short seeds (4..15 chars) to verify crisp GPT-5 forensic style & clean short-sentence behavior
    ("coig_segmentfault", "密码错了。"),
    ("coig_segmentfault", "测试一下性能"),
    ("coig_segmentfault", "接口报502了"),
    ("lccc_short", "今天吃火锅"),
    ("lccc_short", "明天上午十点开会"),
    ("lccc_short", "空调开太冷了。"),
    # Daily life & social chat
    ("lccc", "我去楼下买杯冰美式，你们要带吗？"),
    ("lccc", "今晚加班到9点半，回家路上顺便买2斤小龙虾当夜宵。"),
    ("lccc", "快递放门口丰巢柜了，取件码是840219，下班记得拿一下。"),
    ("lccc", "这家店排队要等45分钟，要不我们换隔壁那家潮汕牛肉火锅吧。"),
    ("lccc", "猫把客厅那盆绿萝刨翻了，满地都是土，我先扫一下地。"),
    ("coig_zhihu", "上铺的垫子不要太厚，翻身容易越过护栏摔下来，下铺的就随意了。"),
    # Developer & engineering colloquial speech
    (
        "coig_segmentfault",
        "这个问题大概率是 Redis 连接池超时没配好，先看下 error.log 里有没有 502 报错。",
    ),
    (
        "coig_segmentfault",
        "把 Nginx 的 keepalive_timeout 从 65 秒改到 120 秒之后，偶发断连就消失了。",
    ),
    (
        "coig_segmentfault",
        "升级到 Python 3.11 后这个正则回溯卡死了，建议直接换成非贪婪匹配。",
    ),
    (
        "coig_segmentfault",
        "前端表单没做防抖，用户连点两下提交按钮就会插入 2 条重复订单记录。",
    ),
    # Reviews & formal prose
    (
        "coig_douban",
        "全片135分钟节奏很稳，唯独最后20分钟强行煽情把前面立住的人物毁了一半。",
    ),
    ("coig_xiaohongshu", "实测这款防晒霜成膜只要30秒，出门暴晒4小时也没怎么暗沉搓泥。"),
    (
        "humanizer_zh",
        "今年第三季度门店客单价同比下降了12.5%，主要原因是周边新开了3家平价竞品。",
    ),
    (
        "humanizer_zh",
        "机房定于周日凌晨2点至4点割接核心交换机，届时内网测试环境会中断约15分钟。",
    ),
]

SHA256_RE = re.compile(r"sha-?256", re.IGNORECASE)
NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def _load_synthesizer_module():
    script_path = Path(__file__).resolve().parent / "02_synthesize_async.py"
    spec = importlib.util.spec_from_file_location("slopz_synth", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare_smoke_input(
    seeds_path: Path, temp_input_path: Path, count: int, use_builtin: bool = False
) -> Path:
    temp_input_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    if not use_builtin and seeds_path.exists():
        with seeds_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                    if len(rows) >= count:
                        break
        print(f"[Smoke] Loaded {len(rows)} seeds from {seeds_path}")
    else:
        for src, text in BUILTIN_SMOKE_SEEDS[:count]:
            rows.append(
                {
                    "id": hashlib.md5(text.encode("utf-8")).hexdigest(),
                    "source": src,
                    "human": text,
                }
            )
        reason = "--builtin requested" if use_builtin else f"{seeds_path} not found yet"
        print(
            f"[Smoke] {reason}; using {len(rows)} built-in v2 smoke seeds (incl. ultra-short cases)."
        )

    with temp_input_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return temp_input_path


def extract_numbers(text: str) -> set[str]:
    stripped = SHA256_RE.sub("", text)
    return set(NUM_RE.findall(stripped))


def first_four_han(text: str) -> str:
    chars = HAN_RE.findall(text)
    return "".join(chars[:4])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError) as exc:
            sys.stderr.write(
                f"[smoke] warning: stdout UTF-8 reconfigure failed: {exc}\n"
            )
    parser = argparse.ArgumentParser(
        description="20-item API smoke test for slopz Milestone 1"
    )
    parser.add_argument(
        "--seeds", default="data/seeds/seeds_25k.jsonl", help="Seeds JSONL if ready"
    )
    parser.add_argument(
        "--builtin",
        action="store_true",
        help="Force built-in smoke seeds (incl. ultra-short cases)",
    )
    parser.add_argument(
        "--output", default="data/raw_synth/smoke.jsonl", help="Smoke output JSONL"
    )
    parser.add_argument(
        "--limit", type=int, default=20, help="Number of smoke samples (default 20)"
    )
    parser.add_argument(
        "--show",
        type=int,
        default=8,
        help="Number of samples to print in report (default 8)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=10, help="Concurrency for smoke test"
    )
    parser.add_argument(
        "--max-retries", type=int, default=3, help="Max retries per item"
    )
    parser.add_argument(
        "--timeout", type=float, default=90.0, help="Per-request HTTP timeout"
    )
    parser.add_argument(
        "--reasoning-style",
        choices=("auto", "openai", "deepseek", "none"),
        default=os.getenv("DEEPSEEK_REASONING_STYLE", "auto"),
    )
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Do not delete existing smoke.jsonl before running",
    )
    args = parser.parse_args()

    synth_mod = _load_synthesizer_module()
    out_path = Path(args.output)
    if out_path.exists() and not args.keep_existing:
        out_path.unlink()

    temp_seeds_path = out_path.parent / "smoke_seeds_20.jsonl"
    prepare_smoke_input(
        Path(args.seeds), temp_seeds_path, args.limit, use_builtin=args.builtin
    )

    synth_args = argparse.Namespace(
        input=str(temp_seeds_path),
        output=str(out_path),
        concurrency=args.concurrency,
        limit=args.limit,
        max_retries=args.max_retries,
        timeout=args.timeout,
        reasoning_style=args.reasoning_style,
        enable_thinking=args.enable_thinking,
    )

    t0 = time.perf_counter()
    rc = asyncio.run(synth_mod.run_pipeline(synth_args))
    elapsed = max(0.001, time.perf_counter() - t0)

    if not out_path.exists():
        print("[FAIL] Smoke output file was not created.", file=sys.stderr)
        return 1

    records: list[dict] = []
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    req_keys = ("gpt_light", "gpt_max", "general_slop", "bad_template")
    non_empty_ok = sum(
        1
        for r in records
        if all(isinstance(r.get(k), str) and len(r[k].strip()) >= 15 for k in req_keys)
    )

    num_checked = 0
    num_preserved = 0
    prefixes: list[str] = []
    lex_hits: list[int] = []

    for r in records:
        h_nums = extract_numbers(r["human"])
        if h_nums:
            num_checked += 1
            if all(
                h_nums.issubset(extract_numbers(r[k]))
                for k in ("gpt_light", "gpt_max", "general_slop")
            ):
                num_preserved += 1
        p4 = first_four_han(r["gpt_max"])
        if p4:
            prefixes.append(p4)
        hits = sum(1 for term in synth_mod.GPT_LEXICON if term in r["gpt_max"])
        lex_hits.append(hits)

    distinct_4 = len(set(prefixes)) / max(1, len(prefixes))
    prefix_counts = Counter(prefixes)
    most_common_p4, most_common_cnt = (
        prefix_counts.most_common(1)[0] if prefix_counts else ("", 0)
    )
    rate_per_sec = len(records) / elapsed
    est_25k_min = (
        25000 / max(0.01, rate_per_sec * (50 / max(1, args.concurrency)))
    ) / 60.0

    print("\n" + "=" * 72)
    print("SLOPZ MILESTONE 1 — 20-SAMPLE API SMOKE TEST REPORT")
    print("=" * 72)
    print(
        f"Succeeded records      : {len(records)}/{args.limit} in {elapsed:.1f}s ({rate_per_sec:.2f} items/s)"
    )
    print(f"Est. 25k @ conc=50     : ~{est_25k_min:.1f} minutes")
    print(f"4-field non-empty JSON : {non_empty_ok}/{len(records)}")
    if num_checked:
        print(
            f"Number conservation    : {num_preserved}/{num_checked} "
            f"({num_preserved / num_checked * 100:.1f}%)"
        )
    print(
        f"gpt_max Distinct-4     : {distinct_4:.2f} "
        f"({len(set(prefixes))}/{len(prefixes)} unique openings; top='{most_common_p4}' x{most_common_cnt})"
    )
    if lex_hits:
        print(
            f"Avg exact lexicon hits : {sum(lex_hits) / len(lex_hits):.1f} terms/sample"
        )

    print(f"\n--- Sample Inspection (First {min(args.show, len(records))} Items) ---")
    for idx, r in enumerate(records[: args.show], start=1):
        arch_tag = f" | arch={r['archetype']}" if r.get("archetype") else ""
        print(f"\n[{idx}] ({r['source']}{arch_tag}) 原话: {r['human']}")
        print(f"  ├─ gpt_light    ({len(r['gpt_light'])}字): {r['gpt_light']}")
        print(f"  ├─ gpt_max      ({len(r['gpt_max'])}字): {r['gpt_max']}")
        print(f"  ├─ general_slop ({len(r['general_slop'])}字): {r['general_slop']}")
        print(f"  └─ bad_template ({len(r['bad_template'])}字): {r['bad_template']}")

    passed = (
        rc == 0
        and len(records) >= int(args.limit * 0.9)
        and non_empty_ok == len(records)
        and distinct_4 >= 0.45
    )
    print("\n" + "=" * 72)
    if passed:
        print(
            "[PASS] Smoke test passed! Ready for full run: python scripts/02_synthesize_async.py --concurrency 50"
        )
        return 0
    print(
        "[FAIL] Smoke test assertions did not fully pass; inspect warnings above before full run."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
