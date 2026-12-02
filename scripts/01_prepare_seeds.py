#!/usr/bin/env python3
"""Prepare 25,000 pure human Chinese seed snippets for slopz-0.6b (Milestone 1, v2).

Strictly follows SPEC.md Section 3.1 with v2 short-utterance & anti-noise upgrades:
1. thu-coai/lccc (LCCC-base, via silver/lccc raw gz shards compatible with datasets>=3.0/4.0): 10,000 (40%)
2. m-a-p/COIG-CQIA (segmentfault, zhihu, douban, xhs/xiaohongshu): 10,000 (40%)
3. jialinyyzz/humanizer-data (rewrite_sft lang=='zh' original + paired draft retention): 5,000 (20%)

Cleaning rules (v2):
- Normal pool (~88%): 16..110 chars, >= 10 Chinese characters, closed ending punctuation
- Short-utterance pool (~12%): 4..15 chars, >= 2 Chinese characters (with or without end punctuation),
  so `-d` learns clean early EOS on ultra-short commands/statements like "测试一下性能" or "密码错了"
- Reject LCCC character-flood spam (e.g. "啊啊啊", "嗯嗯嗯", "哈哈哈哈", "？？？")
- Strip emojis [\U0001f300-\U0001faff\u2600-\u27bf...] and reject code fences (```), URLs,
  HTML tags, Markdown headings/lists, and residual AI boilerplate
- Deduplicate globally by UTF-8 MD5 -> data/seeds/seeds_25k.jsonl
- Save paired humanizer drafts keyed by seed MD5 -> data/seeds/humanizer_pairs.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from collections.abc import Iterable
from pathlib import Path

# IMPORTANT: load .env BEFORE importing huggingface_hub so HF_ENDPOINT takes effect!
from dotenv import load_dotenv

load_dotenv()

from huggingface_hub import hf_hub_download
from tqdm import tqdm

EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE00-\uFE0F\u200D]")
FENCED_BLOCK_RE = re.compile(r"```[\s\S]*?```")
URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")
HTML_TAG_RE = re.compile(r"<[a-zA-Z!/][^>]*>")
HTML_ENTITY_RE = re.compile(r"&(?:nbsp|lt|gt|amp|quot|#\d+);", re.IGNORECASE)
MD_STRUCT_RE = re.compile(
    r"(?:^\s*(?:[-*+•]\s+|\d+[.)、]\s+|#{1,6}\s+|>\s+)|\*\*|__|~~|`{2,})",
    re.MULTILINE,
)
HAN_RE = re.compile(r"[\u4e00-\u9fff]")
CLOSED_END_RE = re.compile(r"[。！？…][”’\"')）】』》]*$")
SENT_SPLIT_RE = re.compile(
    r"(?<=[。！？；…])(?=[”’\"')）】』》]*\s*[^\s”’\"')）】』》])|(?<=[。！？；…][”’\"')）】』》])"
)
MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")
# Remove LCCC word-segmentation spaces between CJK characters and CJK punctuation
CJK_INTERSPACE_RE = re.compile(
    r"(?<=[\u4e00-\u9fff，。！？；：、“”‘’（）《》【】])\s+(?=[\u4e00-\u9fff，。！？；：、“”‘’（）《》【】])"
)
REPEATED_DOTS_RE = re.compile(r"(?:。{2,}|\.{3,}|…{2,})")
CHAR_FLOOD_RE = re.compile(
    r"(?:([啊嗯哦呜呀哇嘿唉哟啦嘛呐吧呢额呃])\1{2,}|([哈呵嘻])\2{3,}|[？?！!~～]{3,})"
)
CLASSICAL_OR_SPAM_RE = re.compile(
    r"(?:尽在|关注公众号|欢迎关注|点击下方|转载请注明|免责声明|侵删|编辑：|责任编辑|"
    r"您可以根据自己的需求|希望对大家有所帮助|综上所述，|总而言之，|"
    r"\b(?:遂以|乃直|佯诺|鞫于|未尝|岂非|何哉)\b|[之乎者也矣焉哉]{2,})"
)

AI_CONTAMINATION_PHRASES = (
    "作为AI",
    "作为一个AI",
    "作为人工智能",
    "大语言模型",
    "希望对你有帮助",
    "希望对您有所帮助",
    "综上所述，不仅",
    "总之，选购",
    "您可以根据自己的",
)


def md5_hex(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def has_balanced_pairs(text: str) -> bool:
    pairs = (("“", "”"), ("（", "）"), ("(", ")"), ("【", "】"), ("《", "》"))
    for left, right in pairs:
        if text.count(left) != text.count(right):
            return False
    return text.count('"') % 2 == 0


def clean_and_validate_seed(
    raw: str,
    min_len: int = 16,
    max_len: int = 110,
    min_han: int = 10,
    require_closed_end: bool = True,
) -> str | None:
    """Clean candidate text and return normalized string if all SPEC constraints pass."""
    if not raw or "```" in raw:
        return None
    if URL_RE.search(raw) or MD_LINK_RE.search(raw):
        return None
    if HTML_TAG_RE.search(raw) or HTML_ENTITY_RE.search(raw):
        return None
    if MD_STRUCT_RE.search(raw):
        return None

    # Strip emojis per SPEC regex rule, collapse whitespace & LCCC CJK word-seg spaces
    text = EMOJI_RE.sub("", raw)
    text = text.replace("\r", " ").replace("\n", " ")
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    # Apply twice to collapse single-char CJK chains like "已 经 不 是" -> "已经不是"
    text = CJK_INTERSPACE_RE.sub("", text)
    text = CJK_INTERSPACE_RE.sub("", text)
    text = REPEATED_DOTS_RE.sub("……", text)
    if not text:
        return None

    if not (min_len <= len(text) <= max_len):
        return None
    if len(HAN_RE.findall(text)) < min_han:
        return None
    if require_closed_end and not CLOSED_END_RE.search(text):
        return None
    if CHAR_FLOOD_RE.search(text):
        return None
    if not has_balanced_pairs(text):
        return None
    if CLASSICAL_OR_SPAM_RE.search(text):
        return None
    if any(bad in text for bad in AI_CONTAMINATION_PHRASES):
        return None
    return text


def clean_short_seed(raw: str, keep_bare: bool = False) -> str | None:
    """Validate 4..15 char ultra-short natural utterances so `-d` learns clean early EOS."""
    s = MULTI_SPACE_RE.sub(" ", EMOJI_RE.sub("", raw.strip())).strip()
    if not s:
        return None
    if keep_bare and s[-1] in "。！？":
        s = s[:-1].strip()
    return clean_and_validate_seed(
        s,
        min_len=4,
        max_len=15,
        min_han=2,
        require_closed_end=False,
    )


def clean_paired_draft(raw: str, min_len: int = 20, max_len: int = 240) -> str | None:
    """Clean paired AI draft from humanizer-data for general de-slop SFT."""
    if not raw or "```" in raw or URL_RE.search(raw) or HTML_TAG_RE.search(raw):
        return None
    text = EMOJI_RE.sub("", raw)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    if not (min_len <= len(text) <= max_len):
        return None
    if len(HAN_RE.findall(text)) < 12:
        return None
    return text


def split_paragraph_to_micro_groups(paragraph: str) -> list[str]:
    """Split a natural paragraph into non-overlapping 16..110 char sentence groups."""
    direct = clean_and_validate_seed(paragraph)
    if direct is not None:
        return [direct]

    parts = [
        p.strip() for p in SENT_SPLIT_RE.split(paragraph.strip()) if p and p.strip()
    ]
    if not parts:
        return []

    groups: list[str] = []
    buf = ""
    for part in parts:
        candidate = f"{buf}{part}" if buf else part
        if len(candidate) <= 110:
            buf = candidate
            if len(buf) >= 32:
                cleaned = clean_and_validate_seed(buf)
                if cleaned is not None:
                    groups.append(cleaned)
                    buf = ""
        else:
            if buf:
                cleaned = clean_and_validate_seed(buf)
                if cleaned is not None:
                    groups.append(cleaned)
            buf = part if len(part) <= 110 else ""
    if buf:
        cleaned = clean_and_validate_seed(buf)
        if cleaned is not None:
            groups.append(cleaned)
    return groups


def extract_prose_paragraphs(doc_text: str) -> list[str]:
    """Strip fenced code blocks first so code lines are never mistaken for prose."""
    masked = FENCED_BLOCK_RE.sub("\n\n<<<CODE_FENCE>>>\n\n", doc_text)
    out: list[str] = []
    for raw_para in re.split(r"\n+", masked):
        para = raw_para.strip()
        if not para or "<<<CODE_FENCE>>>" in para or "```" in para:
            continue
        if MD_STRUCT_RE.search(para) or URL_RE.search(para) or HTML_TAG_RE.search(para):
            continue
        out.append(para)
    return out


def join_two_turns(t1: str, t2: str) -> str:
    a = MULTI_SPACE_RE.sub("", EMOJI_RE.sub("", t1.strip()))
    b = MULTI_SPACE_RE.sub("", EMOJI_RE.sub("", t2.strip()))
    if not a or not b:
        return ""
    if a[-1] not in "。！？，；：…":
        a = a + "，"
    if b[-1] not in "。！？…":
        b = b + "。"
    return a + b


def normalize_single_turn(turn: str) -> str:
    s = MULTI_SPACE_RE.sub(" ", EMOJI_RE.sub("", turn.strip())).strip()
    if s and s[-1] not in "。！？….,!?;:，；：”’）)":
        s = s + "。"
    return s


def collect_lccc_seeds(
    target: int,
    seen_ids: set[str],
    rng: random.Random,
    full_train: bool = False,
    short_ratio: float = 0.20,
) -> list[dict[str, str]]:
    """Extract daily dialogue utterances / 2-turn pairs from LCCC-base (`silver/lccc`).

    Mixes ~20% clean 4..15 char short utterances (half bare, half punctuated) with normal 16..110 char turns
    so `-d` learns clean early EOS on short inputs.
    """
    shards = ["lccc_base_valid.jsonl.gz", "lccc_base_test.jsonl.gz"]
    if full_train:
        shards.append("lccc_base_train.jsonl.gz")

    target_short = round(target * short_ratio)
    target_normal = target - target_short
    normal_pool: list[dict[str, str]] = []
    short_pool: list[dict[str, str]] = []
    desired_normal = int(target_normal * 1.8)
    desired_short = int(target_short * 1.8)

    def consume_shard(filename: str) -> None:
        local_path = hf_hub_download(
            repo_id="silver/lccc",
            filename=filename,
            repo_type="dataset",
        )
        with gzip.open(local_path, "rt", encoding="utf-8") as gz:
            for line in gz:
                raw_line = line.strip()
                if not raw_line:
                    continue
                dialog = json.loads(raw_line)
                if not isinstance(dialog, list) or not dialog:
                    continue

                normal_cands: list[str] = []
                short_cands: list[str] = []
                for idx, turn in enumerate(dialog):
                    if not isinstance(turn, str):
                        continue
                    c1 = clean_and_validate_seed(normalize_single_turn(turn))
                    if c1:
                        normal_cands.append(c1)
                    elif len(short_pool) < desired_short:
                        cs = clean_short_seed(turn, keep_bare=(rng.random() < 0.5))
                        if cs:
                            short_cands.append(cs)
                    if idx + 1 < len(dialog) and isinstance(dialog[idx + 1], str):
                        c2 = clean_and_validate_seed(
                            join_two_turns(turn, dialog[idx + 1])
                        )
                        if c2:
                            normal_cands.append(c2)

                if normal_cands and len(normal_pool) < desired_normal:
                    chosen = rng.choice(normal_cands)
                    cid = md5_hex(chosen)
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        normal_pool.append(
                            {"id": cid, "source": "lccc", "human": chosen}
                        )
                if short_cands and len(short_pool) < desired_short:
                    chosen_s = rng.choice(short_cands)
                    cid_s = md5_hex(chosen_s)
                    if cid_s not in seen_ids:
                        seen_ids.add(cid_s)
                        short_pool.append(
                            {"id": cid_s, "source": "lccc_short", "human": chosen_s}
                        )
                if (
                    len(normal_pool) >= desired_normal
                    and len(short_pool) >= desired_short
                ):
                    break

    for shard in shards:
        print(f"[LCCC] Reading {shard} ...")
        consume_shard(shard)
        if len(normal_pool) >= desired_normal and len(short_pool) >= desired_short:
            break

    if (
        len(normal_pool) < target_normal or len(short_pool) < target_short
    ) and "lccc_base_train.jsonl.gz" not in shards:
        print(
            f"[LCCC] Pool (normal={len(normal_pool)}, short={len(short_pool)}) < target ({target}); "
            "downloading lccc_base_train.jsonl.gz ..."
        )
        consume_shard("lccc_base_train.jsonl.gz")

    rng.shuffle(normal_pool)
    rng.shuffle(short_pool)
    sel_short = short_pool[:target_short]
    sel_normal = normal_pool[: target - len(sel_short)]
    selected = sel_normal + sel_short
    # Release unused IDs from seen_ids so other sources are unaffected
    kept_ids = {item["id"] for item in selected}
    for item in normal_pool[len(sel_normal) :] + short_pool[len(sel_short) :]:
        if item["id"] not in kept_ids:
            seen_ids.discard(item["id"])
    print(
        f"[LCCC] Selected {len(selected)}/{target} seeds (short={len(sel_short)}, normal={len(sel_normal)})."
    )
    return selected


def iter_jsonl_from_hub(repo_id: str, filenames: Iterable[str]) -> Iterable[dict]:
    for fname in filenames:
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
        )
        with open(local_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    try:
                        yield json.loads(stripped)
                    except json.JSONDecodeError:
                        continue


def collect_coig_seeds(
    target: int,
    seen_ids: set[str],
    rng: random.Random,
) -> list[dict[str, str]]:
    """Extract 10,000 seeds from COIG-CQIA prioritizing segmentfault developer speech."""
    subset_specs = [
        (
            "coig_segmentfault",
            int(target * 0.35),
            ["segmentfault/segmentfault_upvote5_clean.jsonl"],
            12,  # 458 rich developer Q&A posts: extract up to 12 snippets + questions per post
        ),
        (
            "coig_zhihu",
            int(target * 0.30),
            [
                "zhihu/zhihu_score9.0-10_clean_v10.jsonl",
                "zhihu/zhihu_score8.5-9.0_clean_v4.jsonl",
                "zhihu/zhihu_score8.0-8.5_clean_v3.jsonl",
            ],
            2,
        ),
        (
            "coig_douban",
            int(target * 0.20),
            [
                "douban/book_reviews.jsonl",
                "douban/movie_reviews.jsonl",
                "douban/tv_reviews.jsonl",
            ],
            4,
        ),
        (
            "coig_xiaohongshu",
            target - int(target * 0.35) - int(target * 0.30) - int(target * 0.20),
            ["xhs/xhs.jsonl"],
            3,
        ),
    ]

    selected_all: list[dict[str, str]] = []
    overflow_reserve: list[dict[str, str]] = []

    for source_tag, sub_quota, files, max_per_doc in subset_specs:
        print(f"[COIG-CQIA] Extracting {source_tag} (target={sub_quota}) ...")
        sub_pool: list[dict[str, str]] = []
        for row in iter_jsonl_from_hub("m-a-p/COIG-CQIA", files):
            doc_snippets: list[str] = []
            # For segmentfault, also extract clean human developer problem statements from instruction/input
            if source_tag == "coig_segmentfault":
                for q_field in ("instruction", "input"):
                    q_val = row.get(q_field)
                    if isinstance(q_val, str) and q_val.strip():
                        for para in extract_prose_paragraphs(q_val):
                            doc_snippets.extend(split_paragraph_to_micro_groups(para))
                            for part in SENT_SPLIT_RE.split(para.strip()):
                                if 4 <= len(part.strip()) <= 15:
                                    cs = clean_short_seed(
                                        part, keep_bare=(rng.random() < 0.5)
                                    )
                                    if cs:
                                        doc_snippets.append(cs)

            output_text = row.get("output")
            if isinstance(output_text, str) and output_text.strip():
                for para in extract_prose_paragraphs(output_text):
                    doc_snippets.extend(split_paragraph_to_micro_groups(para))
                    if source_tag in ("coig_segmentfault", "coig_zhihu"):
                        for part in SENT_SPLIT_RE.split(para.strip()):
                            if 4 <= len(part.strip()) <= 15 and rng.random() < 0.25:
                                cs = clean_short_seed(
                                    part, keep_bare=(rng.random() < 0.4)
                                )
                                if cs:
                                    doc_snippets.append(cs)
            if not doc_snippets:
                continue
            rng.shuffle(doc_snippets)
            for snippet in doc_snippets[:max_per_doc]:
                cid = md5_hex(snippet)
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    sub_pool.append({"id": cid, "source": source_tag, "human": snippet})

        rng.shuffle(sub_pool)
        selected_all.extend(sub_pool[:sub_quota])
        overflow_reserve.extend(sub_pool[sub_quota:])
        print(
            f"[COIG-CQIA] {source_tag}: got {min(len(sub_pool), sub_quota)}/{sub_quota} (pool={len(sub_pool)})"
        )

    if len(selected_all) < target and overflow_reserve:
        needed = target - len(selected_all)
        rng.shuffle(overflow_reserve)
        selected_all.extend(overflow_reserve[:needed])

    kept_ids = {item["id"] for item in selected_all[:target]}
    for item in overflow_reserve:
        if item["id"] not in kept_ids:
            seen_ids.discard(item["id"])

    selected_all = selected_all[:target]
    print(f"[COIG-CQIA] Total selected: {len(selected_all)}/{target} seeds.")
    return selected_all


def collect_humanizer_seeds(
    target: int,
    seen_ids: set[str],
    rng: random.Random,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Extract 5,000 Chinese human snippets + paired AI drafts from jialinyyzz/humanizer-data."""
    sft_files = [
        "rewrite_sft/redistributable.jsonl",
        "rewrite_sft/noncommercial.jsonl",
        "eval_drafts/test.jsonl",
    ]
    dpo_fallback_files = [
        "dpo/redistributable.jsonl",
        "dpo/noncommercial.jsonl",
    ]

    pool: list[tuple[dict[str, str], str | None]] = []

    print(
        f"[humanizer-data] Extracting zh originals & paired drafts (target={target}) ..."
    )
    for row in iter_jsonl_from_hub("jialinyyzz/humanizer-data", sft_files):
        if row.get("lang") != "zh":
            continue
        orig = row.get("original")
        draft = row.get("draft")
        if not isinstance(orig, str) or not orig.strip():
            continue

        orig_paras = extract_prose_paragraphs(orig)
        draft_paras = extract_prose_paragraphs(draft) if isinstance(draft, str) else []
        aligned_paras = len(orig_paras) == len(draft_paras) and len(orig_paras) > 0

        doc_candidates: list[tuple[str, str | None]] = []
        for idx, para in enumerate(orig_paras):
            paired_d: str | None = None
            if aligned_paras:
                cleaned_para = clean_and_validate_seed(para)
                cleaned_draft = clean_paired_draft(draft_paras[idx])
                if cleaned_para and cleaned_draft:
                    doc_candidates.append((cleaned_para, cleaned_draft))
                    continue
            for snippet in split_paragraph_to_micro_groups(para):
                doc_candidates.append((snippet, paired_d))

        if not doc_candidates:
            continue
        rng.shuffle(doc_candidates)
        for human_snip, draft_snip in doc_candidates[:16]:
            cid = md5_hex(human_snip)
            if cid not in seen_ids:
                seen_ids.add(cid)
                pool.append(
                    (
                        {"id": cid, "source": "humanizer_zh", "human": human_snip},
                        draft_snip,
                    )
                )

    if len(pool) < target:
        print(
            f"[humanizer-data] rewrite_sft yielded {len(pool)}/{target}; supplementing from dpo zh split ..."
        )
        for row in iter_jsonl_from_hub("jialinyyzz/humanizer-data", dpo_fallback_files):
            if row.get("lang") != "zh":
                continue
            chosen_orig = row.get("chosen") or row.get("original")
            rejected_draft = row.get("rejected") or row.get("draft")
            if not isinstance(chosen_orig, str) or not chosen_orig.strip():
                continue
            orig_paras = extract_prose_paragraphs(chosen_orig)
            draft_paras = (
                extract_prose_paragraphs(rejected_draft)
                if isinstance(rejected_draft, str)
                else []
            )
            aligned_paras = len(orig_paras) == len(draft_paras) and len(orig_paras) > 0
            for idx, para in enumerate(orig_paras):
                if aligned_paras:
                    cleaned_para = clean_and_validate_seed(para)
                    cleaned_draft = clean_paired_draft(draft_paras[idx])
                    if cleaned_para and cleaned_draft:
                        cid = md5_hex(cleaned_para)
                        if cid not in seen_ids:
                            seen_ids.add(cid)
                            pool.append(
                                (
                                    {
                                        "id": cid,
                                        "source": "humanizer_zh",
                                        "human": cleaned_para,
                                    },
                                    cleaned_draft,
                                )
                            )
                        continue
                for snippet in split_paragraph_to_micro_groups(para):
                    cid = md5_hex(snippet)
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        pool.append(
                            (
                                {"id": cid, "source": "humanizer_zh", "human": snippet},
                                None,
                            )
                        )

    rng.shuffle(pool)
    chosen_slice = pool[:target]
    kept_ids = {seed["id"] for seed, _ in chosen_slice}
    for seed, _ in pool[target:]:
        if seed["id"] not in kept_ids:
            seen_ids.discard(seed["id"])

    seeds = [seed for seed, _ in chosen_slice]
    pairs = [
        {"id": seed["id"], "human": seed["human"], "draft": draft_text}
        for seed, draft_text in chosen_slice
        if draft_text is not None
    ]
    print(
        f"[humanizer-data] Selected {len(seeds)}/{target} seeds "
        f"(with {len(pairs)} aligned AI draft pairs)."
    )
    return seeds, pairs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare 25k pure human Chinese seeds for slopz"
    )
    parser.add_argument(
        "--output", default="data/seeds/seeds_25k.jsonl", help="Output seeds JSONL"
    )
    parser.add_argument(
        "--pairs-output",
        default="data/seeds/humanizer_pairs.jsonl",
        help="Paired humanizer draft JSONL for Milestone 2 de-slop SFT",
    )
    parser.add_argument(
        "--total", type=int, default=25000, help="Total number of seeds (default 25000)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--full-lccc-train",
        action="store_true",
        help="Also download 370MB lccc_base_train.jsonl.gz upfront instead of valid+test first",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_ids: set[str] = set()

    target_lccc = int(args.total * 0.40)
    target_coig = int(args.total * 0.40)
    target_humanizer = args.total - target_lccc - target_coig

    coig_seeds = collect_coig_seeds(target_coig, seen_ids, rng)
    humanizer_seeds, humanizer_pairs = collect_humanizer_seeds(
        target_humanizer, seen_ids, rng
    )
    # If humanizer-data had slightly fewer than target_humanizer unique zh snippets, top up with LCCC
    shortfall = max(
        0, (target_coig + target_humanizer) - (len(coig_seeds) + len(humanizer_seeds))
    )
    lccc_seeds = collect_lccc_seeds(
        target_lccc + shortfall,
        seen_ids,
        rng,
        full_train=args.full_lccc_train,
    )

    all_seeds = lccc_seeds + coig_seeds + humanizer_seeds
    rng.shuffle(all_seeds)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in tqdm(all_seeds, desc="Writing seeds_25k.jsonl"):
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    pairs_path = Path(args.pairs_output)
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    with pairs_path.open("w", encoding="utf-8") as f:
        for pair in humanizer_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    by_source: dict[str, int] = {}
    for item in all_seeds:
        by_source[item["source"]] = by_source.get(item["source"], 0) + 1

    print("\n=== Seed Preparation Summary ===")
    print(f"Total seeds written : {len(all_seeds)} -> {out_path}")
    print(f"Paired drafts saved : {len(humanizer_pairs)} -> {pairs_path}")
    for src, cnt in sorted(by_source.items()):
        print(f"  - {src:<20}: {cnt} ({cnt / max(1, len(all_seeds)) * 100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
