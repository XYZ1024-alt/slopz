#!/usr/bin/env python3
"""High-concurrency resumable DeepSeek-V4.1-Flash data synthesizer for slopz-0.6b.

Strictly follows SPEC.md Section 3.2:
- 4-way single-call synthesis: gpt_light, gpt_max, general_slop, bad_template
- Code-level anti-collapse: dynamic random OPENING_ANGLES + 8 GPT_LEXICON terms per request
- JSON object mode (no json_schema) + whitespace-only response guard + exponential backoff
- Real-time flush checkpointing and resilient resume by seed `id`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI, BadRequestError
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio

load_dotenv()

OPENING_ANGLES = [
    "以“先说结论：”直接回应原句事项，紧接着用“但有几个前提必须先摆在台面上”踩刹车",
    "以“先泼盆冷水：”点出原句里的现象或打算，指出单看这一点并不能直接说明事情已经稳了",
    "先点明原句核心事实，紧跟“严格来说，这里需要把两件事拆开看——”做强行解构",
    "以“先别急着下结论，”起手，把原句里的动作或判断拆成“表层现象”和“实际前提”两码事",
    "直接拿原句的核心名词或动作作主语起手，用“并不等同于”或“并不意味着”划清边界",
    "以“客观地讲，”引出原句情况，随即用“核心问题不在于……，而在于……”扭转视角",
    "以“不是不能按原句这么干，而是得先看清一个前提：”起手做双重否定缓冲",
    "先承接原句诉求，随后用“这不能一概而论，很大程度上取决于……”把皮球踢回给限定条件",
    "以“先把丑话说在前面：”点明原句事项，按“如果只是……但如果要……”做二元分叉叠甲",
    "从原句的具体细节直接切入，指出“单凭这一点还不足以推出……”并补充反面变量",
    "以“这里有个容易被忽略的前提：”开篇，把原句里的因果或安排重新拆成两层边界",
    "以“说句实在的，”承接原句，再用“表面上看是……，往深一层看其实是……”做理中客剖析",
    "以“在没有更多上下文之前，”对原句事项做审慎保留，强调先把口径对齐再拍板",
    "以“别把这两件事混为一谈：”直接把原句里的前后逻辑拆开辨析，最后用“稳妥起见”收尾",
    "先肯定原句想法“方向本身没问题，但往细了看——”，再连环追问边界条件与回退余地",
    "以“平心而论，”切入原句场景，用“不排除……的可能，但更稳妥的做法是……”把话说得滴水不漏",
]

# 五大真实 GPT 中文“理中客防御叠甲”语料池（分层抽样，拒绝生硬运维词典堆砌）
GPT_HEDGING_MODULES = {
    "causal_cut": [
        "这并不能直接说明",
        "最多只能说明",
        "单凭这一点还不足以推出",
        "严格来说",
        "并不意味着",
        "不能简单等同于",
        "不排除……的可能",
        "两者没有必然因果",
        "不能混为一谈",
    ],
    "deconstruct": [
        "先把这两件事拆开看",
        "其实是两码事",
        "分两层说",
        "问题不在于……而在于……",
        "这不是……的问题，而是……的问题",
        "不是不……而是……",
        "表面上看是……往深一层看其实是……",
        "先区分两个概念",
    ],
    "taichi_cond": [
        "先说结论……但有几个前提",
        "很大程度上取决于",
        "不能一概而论，要分情况看",
        "如果你只是想……但如果你还要……",
        "在没有更多上下文之前",
        "稳妥起见",
        "留个余地",
        "但这建立在……的前提上",
    ],
    "filler_turn": [
        "先泼盆冷水",
        "先别急着下结论",
        "说句可能不中听的",
        "说白了就是",
        "换句话说",
        "别被表象带偏了",
        "客观地讲",
    ],
    "light_boundary": [
        "先把口径对齐",
        "明确边界条件",
        "核对清楚事实",
        "当成临时基线观察",
        "先小范围试一下",
        "留好随时回退的余地",
        "排查潜在副作用",
    ],
}

# Flattened markers for downstream evaluation & smoke diagnostics
GPT_LEXICON = [
    "不能直接说明", "并不能说明", "最多只能说明", "不足以推出", "严格来说",
    "并不意味着", "不能简单等同", "不等同于", "不排除", "没有必然因果", "混为一谈",
    "拆开看", "两码事", "分两层", "问题不在于", "不是不", "表面上看", "先区分",
    "先说结论", "前提", "取决于", "一概而论", "分情况看", "上下文", "稳妥起见",
    "留个余地", "泼盆冷水", "急着下结论", "说白了", "换句话说", "口径", "边界", "回退",
]

GENERAL_SLOP_PHRASES = [
    "赋能", "抓手", "闭环", "底层逻辑", "顶层设计", "全链路", "多维度", "组合拳",
    "同频共振", "深度耦合", "长效机制", "值得注意的是", "不可否认的是",
    "从某种意义上说", "不仅……而且……", "在……的语境下", "提供有力支撑", "实现价值跃迁",
]

BAD_TEMPLATE_STARTERS = [
    "这是一个相对复杂且多维度的问题，不能简单地用好或坏来一概而论",
    "看待这类情况需要保持客观理性的态度，既要看到积极面也要关注潜在挑战",
    "具体问题需要具体分析，不同场景和个体偏好下往往会得出截然不同的结论",
    "在缺乏充分信息之前不宜过早下定论，关键在于平衡各方诉求并留足弹性空间",
    "严格来说任何选择都是一把双刃剑，很大程度上取决于你当下的核心优先级",
    "我们需要把短期表现与长期影响拆开来看，结合实际上下文稳步审慎推进",
]

SYSTEM_PROMPT = """你是一个高精度中文大模型语癖合成引擎，请严格输出合法的 json 对象，禁止输出任何解释或代码块标记。
请将用户提供的【人类原话】改写为以下 4 个字段并返回 json：
{
  "gpt_light": "轻度GPT审慎叠甲腔（45至85字）：像说话严谨、爱留半步退路的理中客，直接针对原句事实切入，克制融入【轻度叠甲词】中的1至2处做轻量限定，点到为止，不要每次都用同一个词开头，不要长篇大论。",
  "gpt_max": "满级GPT理中客防御叠甲王（110至210字）：模仿ChatGPT（4o/o3/GPT-5系）最让人抓狂的“绝不把话说死、万物皆可拆开看、疯狂加前提留退路”说话风格！按【gpt_max起手方向】把原句具体事物直接揉进第一句自然开篇（严禁照抄提示词元字样），流畅串联【本轮满级叠甲句式】：先踩刹车撇清因果，再把原句里的小事强行拆成两码事或二元对立，接着用条件分叉踢皮球，最后审慎留退路收尾。严禁堆砌SHA256、测试夹具、静态单测等生硬运维词！严禁感叹号或表情符号。",
  "general_slop": "常规中文公文/周报AI八股腔（60至115字）：自然使用【八股套话词】改写原句，模拟典型互联网黑话、公文套话或欧化翻译腔，句首多样化，不要每句都写“在……背景下”。",
  "bad_template": "空洞端水万金油负样本（70至130字）：参考【空洞端水起手】写一段看似滴水不漏、实则脱离原句具体事物细节的万能理中客车轱辘话（如双刃剑、因人而异、具体问题具体分析、取决于实际需求），供DPO做负样本（严禁出现“空喊口号”“生硬背诵”“不涉及细节”等自我暴露词）。"
}
硬性事实铁律：
1. gpt_light、gpt_max、general_slop 必须 100% 保留【人类原话】中的每一个阿拉伯数字、时间、金额、百分比、人名地名及原有业务技术词，一个数字都不能漏！
2. 严禁凭空捏造原句不存在的阿拉伯数字（需要分点时用“一是/二是”或“第一/第二”，严禁用 1. 2. 序号，也不要编造原句没有的数字）。"""

REQ_KEYS = ("gpt_light", "gpt_max", "general_slop", "bad_template")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
SHA256_RE = re.compile(r"sha-?256", re.IGNORECASE)
NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
PROMPT_LEAK_RE = re.compile(r"空喊|生硬背诵|不涉及.*细节|不必展开|按模板走|提示词|本轮叠甲|起手方向")
HEAVY_JARGON_RE = re.compile(r"SHA-?256|测试夹具|静态/单测|静态检查、单测|故障注入", re.IGNORECASE)


def sample_hedging_phrases() -> str:
    picks: list[str] = []
    picks.extend(random.sample(GPT_HEDGING_MODULES["causal_cut"], k=2))
    picks.extend(random.sample(GPT_HEDGING_MODULES["deconstruct"], k=2))
    picks.extend(random.sample(GPT_HEDGING_MODULES["taichi_cond"], k=2))
    picks.extend(random.sample(GPT_HEDGING_MODULES["filler_turn"], k=1))
    picks.extend(random.sample(GPT_HEDGING_MODULES["light_boundary"], k=1))
    random.shuffle(picks)
    return "；".join(picks)


def build_user_prompt(human_text: str) -> str:
    angle = random.choice(OPENING_ANGLES)
    hedging_pack = sample_hedging_phrases()
    light_pool = (
        GPT_HEDGING_MODULES["causal_cut"]
        + GPT_HEDGING_MODULES["taichi_cond"]
        + GPT_HEDGING_MODULES["light_boundary"]
    )
    light_picks = "；".join(random.sample(light_pool, k=2))
    slop_words = "、".join(random.sample(GENERAL_SLOP_PHRASES, k=5))
    bad_starter = random.choice(BAD_TEMPLATE_STARTERS)
    return (
        f"【轻度叠甲词（供gpt_light自然挑1至2处）】：{light_picks}\n"
        f"【gpt_max起手方向】：{angle}\n"
        f"【本轮满级叠甲句式（自然融入5至7处）】：{hedging_pack}\n"
        f"【八股套话词】：{slop_words}\n"
        f"【空洞端水起手】：{bad_starter}\n"
        f"【人类原话】：{human_text}\n"
        f"请严格输出包含 gpt_light, gpt_max, general_slop, bad_template 四个字符串字段的 json："
    )


def _extract_nums(text: str) -> set[str]:
    return set(NUM_RE.findall(SHA256_RE.sub("", text)))


def validate_synthesized_fields(human_text: str, parsed: dict[str, Any]) -> tuple[bool, str]:
    for k in REQ_KEYS:
        val = parsed.get(k)
        if not isinstance(val, str) or len(val.strip()) < 15 or "```" in val:
            return False, f"field {k} invalid or too short"
    if re.match(r"^从.{2,28}切入", parsed["gpt_max"].strip()):
        return False, "gpt_max echoed meta-opening '从...切入'"
    if HEAVY_JARGON_RE.search(parsed["gpt_max"]) or HEAVY_JARGON_RE.search(parsed["gpt_light"]):
        if not HEAVY_JARGON_RE.search(human_text):
            return False, "injected banned heavy CI/CD jargon (SHA256/测试夹具/故障注入)"
    if PROMPT_LEAK_RE.search(parsed["bad_template"]):
        return False, "bad_template leaked prompt meta-commentary"
    h_nums = _extract_nums(human_text)
    if h_nums:
        for k in ("gpt_light", "gpt_max", "general_slop"):
            if not h_nums.issubset(_extract_nums(parsed[k])):
                return False, f"{k} dropped numbers from human ({h_nums})"
    return True, ""


def parse_json_object(raw_content: str) -> dict[str, Any]:
    """Parse JSON object cleanly, tolerating accidental outer markdown code fences."""
    cleaned = raw_content.strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        unwrapped = CODE_FENCE_RE.sub("", cleaned).strip()
        try:
            obj = json.loads(unwrapped)
        except json.JSONDecodeError:
            start = unwrapped.find("{")
            end = unwrapped.rfind("}")
            if start != -1 and end > start:
                obj = json.loads(unwrapped[start : end + 1])
            else:
                raise
    if not isinstance(obj, dict):
        raise ValueError("Model output JSON root is not an object")
    return obj


async def detect_reasoning_style(
    client: AsyncOpenAI,
    model_name: str,
    requested_style: str,
) -> str:
    """Resolve whether the endpoint uses OpenAI `reasoning_effort` (e.g. Magpie) or DeepSeek `thinking`."""
    if requested_style in ("openai", "deepseek", "none"):
        return requested_style
    try:
        models_page = await client.models.list()
        for item in getattr(models_page, "data", []) or []:
            if getattr(item, "id", None) == model_name:
                dump = item.model_dump() if hasattr(item, "model_dump") else {}
                supported_params = dump.get("supported_parameters") or []
                reasoning_levels = dump.get("reasoning_levels") or []
                if "magpie_label" in dump or "none" in reasoning_levels or "reasoning" in supported_params:
                    return "openai"
    except Exception:
        pass
    return "deepseek"


def build_request_kwargs(
    model_name: str,
    human_text: str,
    enable_thinking: bool,
    reasoning_style: str,
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(human_text)},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.75,
        "max_tokens": 4096 if enable_thinking else 1024,
    }
    if reasoning_style == "deepseek":
        req["extra_body"] = {
            "thinking": {"type": "enabled" if enable_thinking else "disabled"}
        }
        if enable_thinking:
            req["reasoning_effort"] = "low"
    elif reasoning_style == "openai":
        req["reasoning_effort"] = "low" if enable_thinking else "none"
    return req


async def worker(
    client: AsyncOpenAI,
    model_name: str,
    enable_thinking: bool,
    reasoning_style: str,
    max_retries: int,
    sem: asyncio.Semaphore,
    file_lock: asyncio.Lock,
    seed_item: dict[str, Any],
    out_fp,
    error_budget: list[int],
) -> bool:
    current_style = reasoning_style
    async with sem:
        for attempt in range(max_retries):
            req = build_request_kwargs(
                model_name=model_name,
                human_text=seed_item["human"],
                enable_thinking=enable_thinking,
                reasoning_style=current_style,
            )
            try:
                resp = await client.chat.completions.create(**req)
                if not resp.choices:
                    await asyncio.sleep(1.5 * (attempt + 1) + random.uniform(0.0, 0.5))
                    continue
                choice = resp.choices[0]
                content = (choice.message.content or "").strip()
                if choice.finish_reason != "stop" or not content:
                    if error_budget[0] > 0:
                        error_budget[0] -= 1
                        tqdm.write(
                            f"[WARN] id={seed_item['id'][:8]} attempt={attempt + 1}: "
                            f"finish_reason={choice.finish_reason!r}, content_len={len(content)}"
                        )
                    await asyncio.sleep(1.5 * (attempt + 1) + random.uniform(0.0, 0.5))
                    continue

                parsed = parse_json_object(content)
                ok_fields, reason = validate_synthesized_fields(seed_item["human"], parsed)
                if not ok_fields:
                    if error_budget[0] > 0:
                        error_budget[0] -= 1
                        tqdm.write(
                            f"[WARN] id={seed_item['id'][:8]} attempt={attempt + 1}: {reason}"
                        )
                    await asyncio.sleep(0.8 * (attempt + 1))
                    continue

                row = {
                    "id": seed_item["id"],
                    "source": seed_item["source"],
                    "human": seed_item["human"],
                    **{k: parsed[k].strip() for k in REQ_KEYS},
                }
                async with file_lock:
                    out_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fp.flush()
                return True
            except BadRequestError as exc:
                # Auto-fallback if gateway rejects reasoning_effort or thinking parameter
                if current_style == "deepseek":
                    current_style = "openai"
                elif current_style == "openai":
                    current_style = "none"
                if error_budget[0] > 0:
                    error_budget[0] -= 1
                    tqdm.write(
                        f"[WARN] HTTP 400 on id={seed_item['id'][:8]} (switching reasoning_style -> {current_style}): {exc}"
                    )
                await asyncio.sleep(1.0 * (attempt + 1))
            except Exception as exc:
                if error_budget[0] > 0:
                    error_budget[0] -= 1
                    tqdm.write(
                        f"[WARN] id={seed_item['id'][:8]} attempt={attempt + 1} ({type(exc).__name__}): {exc}"
                    )
                await asyncio.sleep(2.0 * (attempt + 1) + random.uniform(0.0, 0.8))
    return False


def load_done_ids(output_path: str) -> set[str]:
    done_ids: set[str] = set()
    if not os.path.exists(output_path):
        return done_ids
    with open(output_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if "id" in obj:
                    done_ids.add(obj["id"])
            except json.JSONDecodeError:
                print(f"[WARN] Skipping malformed JSON at {output_path}:{line_no}")
    return done_ids


async def run_pipeline(args: argparse.Namespace) -> int:
    if not os.path.exists(args.input):
        raise FileNotFoundError(
            f"Input seed file not found: {args.input}. Run scripts/01_prepare_seeds.py first."
        )

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    done_ids = load_done_ids(args.output)

    seeds: list[dict[str, Any]] = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                obj = json.loads(stripped)
                if obj["id"] not in done_ids:
                    seeds.append(obj)

    if args.limit > 0:
        seeds = seeds[: args.limit]

    if not seeds:
        print(f"Nothing to synthesize (already completed={len(done_ids)} in {args.output}).")
        return 0

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set in environment or .env")

    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model_name = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=args.timeout,
        max_retries=0,  # Handled explicitly in worker() with content-level validation
    )
    try:
        resolved_style = await detect_reasoning_style(client, model_name, args.reasoning_style)
        print(
            f"[slopz synth] base_url={base_url} | model={model_name} | "
            f"thinking={'enabled' if args.enable_thinking else 'disabled'} (style={resolved_style}) | "
            f"pending={len(seeds)} (resumed={len(done_ids)}) | concurrency={args.concurrency}"
        )

        sem = asyncio.Semaphore(args.concurrency)
        file_lock = asyncio.Lock()
        error_budget = [20]  # Print up to 20 diagnostic warnings without flooding progress bar

        with open(args.output, "a", encoding="utf-8") as out_fp:
            tasks = [
                worker(
                    client=client,
                    model_name=model_name,
                    enable_thinking=args.enable_thinking,
                    reasoning_style=resolved_style,
                    max_retries=args.max_retries,
                    sem=sem,
                    file_lock=file_lock,
                    seed_item=item,
                    out_fp=out_fp,
                    error_budget=error_budget,
                )
                for item in seeds
            ]
            results = await tqdm_asyncio.gather(*tasks, desc="slopz data synth")

        ok = sum(1 for r in results if r)
        print(f"Completed: {ok}/{len(seeds)} succeeded (total on disk: {len(done_ids) + ok}).")
        return 0 if ok == len(seeds) else 1
    finally:
        await client.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="High-concurrency resumable DeepSeek-V4.1-Flash synthesizer for slopz"
    )
    parser.add_argument("--input", default="data/seeds/seeds_25k.jsonl", help="Input seeds JSONL")
    parser.add_argument("--output", default="data/raw_synth/dsv41_raw.jsonl", help="Output raw synth JSONL")
    parser.add_argument("--concurrency", type=int, default=45, help="Max concurrent requests")
    parser.add_argument("--limit", type=int, default=0, help="Max pending items to process (0 = all)")
    parser.add_argument("--max-retries", type=int, default=3, help="Max retries per seed item")
    parser.add_argument("--timeout", type=float, default=90.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument(
        "--reasoning-style",
        choices=("auto", "openai", "deepseek", "none"),
        default=os.getenv("DEEPSEEK_REASONING_STYLE", "auto"),
        help="Parameter format to toggle reasoning/thinking",
    )
    parser.add_argument("--enable-thinking", action="store_true", help="Enable low-effort thinking mode")
    return parser


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_pipeline(build_arg_parser().parse_args())))
