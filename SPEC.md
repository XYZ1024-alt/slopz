# 项目执行规范：slopz-0.6b 端侧双向“GPT 工程口癖注水与人话解压”轻量模型

> **致 AI Coding Agent 的执行说明**：请将本文档保存为仓库根目录下的 `SPEC.md`，并严格按照第 8 节的 `Step-by-Step Runbook` 顺序推进。当前最高优先级任务是在 24 小时内跑通 **Milestone 1**，将即将过期的 `DeepSeek-V4.1-Flash` API 额度转化为本地持久化的高质量合成语料 `data/raw_synth/dsv41_raw.jsonl`。

## 0. 项目标识与交互隐喻规范（Project Identity）

本项目统一命名为 **`slopz`**，模型名称为 **`slopz-0.6b`**。命名取自 Unix 压缩工具（如 `7z`、`zstd`、`pigz`）的极客隐喻——把日常人话变成 GPT 理中客防御性叠甲腔本质是“高倍率废话注水打包”，把 GPT 车轱辘叠甲话还原成人话则是“无损脱水解压”：

* **项目与仓库名**：`slopz`
* **模型发布名**：`slopz-0.6b`（基于 `Qwen/Qwen3-0.6B-Base` 全参数微调）
* **二进制 / CLI 命令名**：`slopz`
* **Unix 风格命令行协议**：
  * `slopz -1 "文本"`（或 `--light`）：1 档轻度注水，映射至内部路由 `【叠甲·轻度】`
  * `slopz -9 "文本"`（或 `--max`，默认档位）：9 档满级理中客防御叠甲注水，映射至内部路由 `【叠甲·满级】`
  * `slopz -d "文本"`（或 `--decompress`）：解压脱水还原人话，映射至内部路由 `【脱水说人话】`
  * 支持标准管道流：`pbpaste | slopz -9` 或 `cat pr_comment.txt | slopz -d`
* **量化产物命名**：`slopz-0.6b-q8_0.gguf`（约 640MB，桌面高保真版）、`slopz-0.6b-q4_k_m.gguf`（约 380MB，端侧超轻量版）

---

## 1. 核心目标与架构红线约束

### 1.1 三大改写模式定义

模型导出后为纯本地离线单文件 `.gguf`，推理时**零外部大模型依赖、零 JSON 解析开销**，通过纯文本前缀控制三种行为：

1. **`【叠甲·轻度】`（人话 $\rightarrow$ 轻度 GPT 审慎叠甲腔）**：将日常或职场口语改写为克制严谨的审慎判断口吻（40 至 75 字），自然点缀 1 至 2 处轻量防御限定（如“严格来说”、“不能直接说明”、“取决于”、“稳妥起见”、“先对齐边界”）。
2. **`【叠甲·满级】`（人话 $\rightarrow$ 满级 GPT 理中客防御叠甲体）**：围绕原句中的具体事物与动作，融合真实 GPT（4o / o3 / GPT-5 系）五大经典叠甲模块——① **因果切割撇清**（这并不能直接说明、最多只能说明、严格来说、并不意味着、不能简单等同于、不排除……的可能）；② **强行解构与二元对立**（先把这两件事拆开看、其实是两码事、分两层说、问题不在于……而在于……、这不是……而是……、不是不……而是……）；③ **条件分叉与太极兜底**（先说结论……但有几个前提、很大程度上取决于、不能一概而论要分情况看、在没有更多上下文之前、稳妥起见、留个余地）；④ **理中客缓冲过渡**（先泼盆冷水、先别急着下结论、说白了、换句话说）；⑤ **轻量边界控**（对齐口径、明确边界条件、核对事实、当成临时基线观察、留好回退余地）——输出 100 至 180 字滴水不漏、立于不败之地的反差叠甲文本（严禁无脑堆砌 `SHA256`、`测试夹具` 等生硬生僻运维词）。
3. **`【脱水说人话】`（GPT 防御车轱辘话 / 常规 AI 八股腔 $\rightarrow$ 自然人话）**：剥离所有防御性因果撇清、强行拆解、太极前提以及“赋能、抓手、闭环、不仅而且”等常规 AI Slop，100% 保留原句事实、数字与真实业务技术词；若输入本身已是干净自然的人话，则保持原样输出（恒等映射护栏）。

### 1.2 Agent 不可逾越的三条工程红线

1. **额度时效最高优先**：必须最先用 20 条样本跑通 `scripts/00_smoke_test_api.py` 冒烟测试，确认 JSON 四个字段非空、无空白包截断、起手句式无重复后，立即拉起高并发异步脚本将 `DeepSeek-V4.1-Flash` 合成结果实时 `flush` 落盘。
2. **严禁污染 Base 基座模板**：基座锁定为 `Qwen/Qwen3-0.6B-Base`。训练与推理全程**严禁**注入 `<|im_start|>`、System Prompt 或 `<think>` 标签。统一采用原生文本续写格式：`{模式前缀}原文：{输入文本}\n输出：{目标文本}<|endoftext|>`，且仅对 `输出：` 之后的 Token 计算 Loss。
3. **代码级防模板坍缩**：合成数据时，必须由 Python 代码在每次请求中动态随机抽取“起手切入视角”和“局部口癖词子集”拼入 User Prompt，严禁让教师模型每句都生成“先明确目标、约束、边界和验收”的固定开头。

---

## 2. 标准目录结构与环境配置

### 2.1 仓库目录树

```text
slopz/
├── .env.example                 # API 环境变量模板
├── pyproject.toml               # 包配置与 slopz 命令行入口注册
├── requirements.txt             # 训练与合成 Python 依赖锁版本
├── SPEC.md                      # 本执行规范文档
├── data/
│   ├── seeds/                   # 清洗后的纯人类种子句 (seeds_25k.jsonl)
│   ├── raw_synth/               # DeepSeek-V4.1-Flash 原始合成落盘 (dsv41_raw.jsonl)
│   ├── processed/               # SFT / DPO 训练集、验证集与 dataset_info.json
│   └── imatrix_calib.txt        # GGUF 重要性矩阵校准语料
├── scripts/
│   ├── 00_smoke_test_api.py     # API 连通性、JSON 格式与吞吐冒烟测试 (20 条)
│   ├── 01_prepare_seeds.py      # 多源人类种子句抽取、清洗与 MD5 去重
│   ├── 02_synthesize_async.py   # DeepSeek-V4.1-Flash 断点续传高并发合成器
│   ├── 03_build_datasets.py     # 事实校验、反坍缩限流、SFT/DPO 格式组装
│   ├── 04_verify_tokens.py      # 训练前 Input IDs 与 Label Masking 断言门禁
│   ├── 05_evaluate_model.py     # 四维自动化指标验收脚本
│   └── 06_export_gguf.sh        # HF 权重转 FP16 + imatrix + Q8_0 / Q4_K_M 脚本
├── configs/
│   ├── slopz_0.6b_sft.yaml      # LLaMA-Factory 一阶段全参 SFT 配置
│   └── slopz_0.6b_dpo.yaml      # LLaMA-Factory 二阶段全参 DPO 配置
└── slopz/
    ├── __init__.py
    ├── engine.py                # 端侧纯文本推理引擎 (llama-cpp-python)
    └── cli.py                   # slopz (-1 / -9 / -d) 命令行与管道工具
```

### 2.2 环境变量模板（`.env.example`）

```ini
DEEPSEEK_API_KEY=sk-your-api-key-here
# 官方接口填 https://api.deepseek.com ；第三方云平台填对应兼容 Base URL
DEEPSEEK_BASE_URL=https://api.deepseek.com
# 官方模型名通常为 deepseek-flash ；第三方平台按实际端点名填写（如 deepseek-v4.1-flash）
DEEPSEEK_MODEL=deepseek-flash
HF_ENDPOINT=https://hf-mirror.com
SLOPZ_MODEL_PATH=./dist/slopz-0.6b-q4_k_m.gguf
```

### 2.3 核心依赖版本（`requirements.txt`）

```text
transformers>=4.51.0
datasets>=3.0.0
openai>=1.55.0
llamafactory>=0.9.2
accelerate>=1.0.0
rapidfuzz>=3.9.0
tqdm>=4.66.0
python-dotenv>=1.0.1
llama-cpp-python>=0.3.2
```

> 注：`transformers` 版本必须 $\ge 4.51.0$，否则无法原生识别 `Qwen3` 模型架构。

### 2.4 命令行入口注册（`pyproject.toml`）

```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "slopz"
version = "0.1.0"
description = "Ultra-lightweight bidirectional GPT engineering slop compressor and decompressor"
requires-python = ">=3.10"
dependencies = ["llama-cpp-python>=0.3.2"]

[project.scripts]
slopz = "slopz.cli:main"
```

---

## 3. Milestone 1：种子语料准备与 `DeepSeek-V4.1-Flash` 抢跑合成

### 3.1 纯人类种子语料配比（`scripts/01_prepare_seeds.py`）

从以下三个零大模型污染的中文数据源抽取共计 **25,000 条** 自然句或微句群（字符长度严格控制在 **16 至 110 字**，至少含 10 个汉字，句末标点闭合）：

| 数据集名称 (Hugging Face) | 抽取子集与字段 | 目标条数（占比） | 核心训练价值 |
| :--- | :--- | :--- | :--- |
| **`thu-coai/lccc`** (`LCCC-base`) | 2020 年日常社交对话库，抽取单句或拼接相邻两句 | 10,000 条 ($40\%$) | 覆盖餐饮、网购、请假、通勤、催进度等生活琐事，最大化 `-9` 满级叠甲的反差喜剧张力 |
| **`m-a-p/COIG-CQIA`** | 抽取 `segmentfault`、`zhihu`、`douban`、`xiaohongshu` 的 `output` 自然段落切句 | 10,000 条 ($40\%$) | 重点保留 `segmentfault` 真实程序员口语，使模型在 `-d` 解压时保留真实业务技术词、仅剥离 GPT 加戏词 |
| **`jialinyyzz/humanizer-data`** | 筛选 `rewrite_sft` 中 `lang == "zh"` 的 `original` 人类原稿切分短句群 | 5,000 条 ($20\%$) | 补充书面报道、邮件与评论体裁；其配对的 `draft` 同步留存用于扩充通用去味数据 |

**清洗规则**：剔除含代码围栏（```` ``` ````）、URL 链接、HTML 标签、Markdown 列表头以及任何表情符号（正则剔除 `[\U0001F300-\U0001FAFF\u2600-\u27BF]`）的文本；按 UTF-8 MD5 去重后写入 `data/seeds/seeds_25k.jsonl`，每行结构为 `{"id": "<md5>", "source": "<source_name>", "human": "<clean_text>"}`。

### 3.2 `DeepSeek-V4.1-Flash` 高并发断点续传合成脚本（`scripts/02_synthesize_async.py`）

Agent 编写合成器时须严格落实以下接口规范，可直接基于下方完整代码骨架实现：

1. **默认关闭思考模式提速**：默认传 `extra_body={"thinking": {"type": "disabled"}}` 且 `max_tokens=1024`，将并发吞吐拉到最高；保留 `--enable-thinking` 参数（开启时传 `extra_body={"thinking": {"type": "enabled"}}`、`reasoning_effort="low"`、`max_tokens=4096`），供额度极多需消耗 Token 时启用。
2. **合法 JSON 与全空格空包防护**：仅传 `response_format={"type": "json_object"}`（禁止传 `json_schema` 否则触发 HTTP 400），提示词内必须显式包含小写 `json`。针对官方接口偶发返回全空格字符且 `finish_reason == "stop"` 的边界情况，必须做 `content.strip()` 非空校验与指数退避重试。
3. **单次请求四路裂变**：一次 API 调用同时产出 `gpt_light`、`gpt_max`、`general_slop`、`bad_template` 四个字段，将正反向 SFT 与二阶段 DPO 负样本一次性造齐。

```python
import argparse
import asyncio
import json
import os
import random
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

load_dotenv()

OPENING_ANGLES = [
    "从“冻结当前状态快照、建立唯一基线并记录 SHA256 指纹”切入",
    "从“拆解最小执行颗粒度并挂载前置探针采样”切入",
    "从“顺手执行前置 dry-run 空跑并校验依赖、权限与一致性”切入",
    "从“搭建测试夹具跑通静态/单测/冒烟与回归门禁、核对预期与实际差异”切入",
    "从“小流量灰度试探并预设异常熔断与立即回滚演练”切入",
    "从“核对事实与证据链、明确边界约束并锁定最终验收矩阵”切入",
]

GPT_LEXICON = [
    "核验", "检索", "探针", "检查", "审计", "评估", "冻结快照", "建立唯一基线",
    "记录指纹", "哈希", "SHA256", "测试夹具", "全部门禁通过", "立即回滚",
    "明确目标/约束/边界/验收", "核对事实与证据", "完成备份与恢复演练",
    "拆解与验证", "核对与实际差异", "检查异常和副作用",
    "静态/单元/集成/回归/冒烟测试", "安全检查与性能验证", "故障注入",
    "顺手 dry-run 一下", "校验依赖/权限/一致性", "先灰度再放量",
    "跑验收矩阵复核", "将变更/证据链/异常处理和结论统一归档",
]

SYSTEM_PROMPT = """你是一个高精度文本风格合成引擎，请严格输出合法的 json 对象，禁止输出任何解释或代码块标记。
请将用户提供的【人类原话】改写为以下 4 个字段并返回 json：
{
  "gpt_light": "轻度冷峻GPT工程风（40至75字）：克制使用3至4个基线、核验、边界、冒烟或回滚概念，像严谨克制的技术负责人发言。",
  "gpt_max": "满级魔怔GPT审计风（100至180字）：严格采用用户指定的【起手视角】开篇（严禁每条都写“先明确目标”），自然融入指定的【推荐工程词】。必须将原句里的具体日常事物、人物和动作一本正经地绑定到探针、夹具、基线、门禁、dry-run 和回滚方案上。全程保持冷酷严肃的工程师审计口吻，严禁出现感叹号、网络流行梗词或任何表情符号。",
  "general_slop": "常规中文AI八股腔（60至110字）：使用赋能、抓手、闭环、不仅而且、值得注意的是、在……背景下、提供有力支撑等典型公文套话与欧化翻译腔改写原句。",
  "bad_template": "空洞复读负样本（70至120字）：生硬背诵先明确目标约束边界、核对事实建立基线、跑冒烟门禁、顺手 dry-run、先灰度再放量、证据链归档等套话，故意脱离原句的具体名词与细节空喊流程口号（用于DPO负样本）。"
}
硬性事实铁律：gpt_light、gpt_max、general_slop 必须 100% 保留【人类原话】中的阿拉伯数字、时间、金额、人名地名及原有业务技术词。"""


def build_user_prompt(human_text: str) -> str:
    angle = random.choice(OPENING_ANGLES)
    sampled_words = "、".join(random.sample(GPT_LEXICON, k=8))
    return (
        f"【起手视角】：{angle}\n"
        f"【推荐工程词】：{sampled_words}\n"
        f"【人类原话】：{human_text}\n"
        f"请严格输出包含 gpt_light, gpt_max, general_slop, bad_template 四个字符串字段的 json："
    )


async def worker(
    client: AsyncOpenAI,
    model_name: str,
    enable_thinking: bool,
    sem: asyncio.Semaphore,
    file_lock: asyncio.Lock,
    seed_item: dict,
    out_fp,
) -> bool:
    extra = (
        {"thinking": {"type": "enabled"}}
        if enable_thinking
        else {"thinking": {"type": "disabled"}}
    )
    req = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(seed_item["human"])},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.75,
        "max_tokens": 4096 if enable_thinking else 1024,
        "extra_body": extra,
    }
    if enable_thinking:
        req["reasoning_effort"] = "low"

    req_keys = ("gpt_light", "gpt_max", "general_slop", "bad_template")
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(**req)
                choice = resp.choices[0]
                content = (choice.message.content or "").strip()
                if choice.finish_reason != "stop" or not content:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                parsed = json.loads(content)
                if not all(isinstance(parsed.get(k), str) and len(parsed[k].strip()) >= 15 for k in req_keys):
                    continue
                row = {
                    "id": seed_item["id"],
                    "source": seed_item["source"],
                    "human": seed_item["human"],
                    **{k: parsed[k].strip() for k in req_keys},
                }
                async with file_lock:
                    out_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fp.flush()
                return True
            except Exception:
                await asyncio.sleep(2.0 * (attempt + 1))
    return False


async def run_pipeline(args):
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    done_ids = set()
    if os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["id"])

    seeds = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if obj["id"] not in done_ids:
                    seeds.append(obj)
    if args.limit > 0:
        seeds = seeds[: args.limit]

    client = AsyncOpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )
    model_name = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
    sem = asyncio.Semaphore(args.concurrency)
    file_lock = asyncio.Lock()

    with open(args.output, "a", encoding="utf-8") as out_fp:
        tasks = [
            worker(client, model_name, args.enable_thinking, sem, file_lock, item, out_fp)
            for item in seeds
        ]
        results = await tqdm_asyncio.gather(*tasks, desc="slopz data synth")
    ok = sum(1 for r in results if r)
    print(f"Completed: {ok}/{len(seeds)} succeeded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/seeds/seeds_25k.jsonl")
    parser.add_argument("--output", default="data/raw_synth/dsv41_raw.jsonl")
    parser.add_argument("--concurrency", type=int, default=45)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--enable-thinking", action="store_true")
    asyncio.run(run_pipeline(parser.parse_args()))
```

---

## 4. Milestone 2：离线清洗、防泄漏切分与 SFT / DPO 组装

编写 `scripts/03_build_datasets.py` 读取 `data/raw_synth/dsv41_raw.jsonl` 并执行以下管线：

### 4.1 四重硬过滤规则

1. **数字守恒校验**：先将合成文本中的固定口癖词 `SHA256` / `sha256` 临时移除，再用正则 `\d+(?:\.\d+)?%?` 提取 `human` 与 `gpt_light`、`gpt_max`、`general_slop` 中的数字集合。若 `human` 中的任何数字在改写句中丢失或被篡改，直接丢弃该样本。
2. **格式净度清洗**：剔除换行符超过 2 个、含 Markdown 标记、含表情符号或残余助手前缀（如“好的”、“改写如下”）的异常记录。
3. **长度梯度校验**：要求 `gpt_light` 长度介于 30 至 95 字，`gpt_max` 长度介于 85 至 240 字且至少为 `human` 长度的 $1.4$ 倍。
4. **句首反坍缩限流**：统计所有 `gpt_max` 前 4 个汉字频次，任何单一 4 字前缀占比上限锁定为总量的 $4\%$，超出部分随机下采样丢弃。

### 4.2 严格按源 `id` 防泄漏切分与 SFT 配比（约 75,000 条训练 + 2,000 条验证）

必须先按种子 `id` 划分为 $97\%$ 训练集池与 $3\%$ 验证集池（严禁同一句 `human` 的不同变体跨训练/验证集泄漏），随后在各自池内裂变组装：

| CLI 对应模式 | 模型内部路由前缀 | 输入文本 $X$ | 目标文本 $Y$ | 样本占比 | 设计目的 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `slopz -9` | **`【叠甲·满级】`** | `human` | `gpt_max` | **$25\%$** | 训练具象化满级 GPT 防御性工程注水造梗能力 |
| `slopz -1` | **`【叠甲·轻度】`** | `human` | `gpt_light` | **$20\%$** | 训练克制自然的轻度工程评估口吻 |
| `slopz -d` | **`【脱水说人话】`** | `gpt_max` 或 `gpt_light` | `human` | **$25\%$** | 训练将百字 GPT 门禁黑话一键解压回简短人话 |
| `slopz -d` | **`【脱水说人话】`** | `general_slop`（及 `humanizer-data` 中文 AI 稿） | `human` | **$15\%$** | 兼容清除常规公文套话、翻译腔与机械排比 |
| `slopz -d` | **`【脱水说人话】`** | `human`（纯人类自然句） | `human` | **$15\%$** | **恒等映射护栏**：输入本身已是精炼人话时原样保留 |

> **注意**：`LLaMA-Factory` 的 `template: empty` 会自动在 `output` 末尾追加 `eos_token`（`<|endoftext|>`），因此 JSONL 中的 `"output"` 字段无需手动拼接 `<|endoftext|>` 字符串，避免产生双结束符。

**SFT 单条样本精确结构**（写入 `data/processed/sft_train.jsonl` 与 `sft_val.jsonl`）：

```json
{
  "instruction": "",
  "input": "【叠甲·满级】原文：我去楼下买杯冰美式，你们要带吗？\n输出：",
  "output": "先冻结下午茶提神饮品的唯一采购基线为楼下冰美式，顺手向工位周边广播拼单探针并核对去冰少糖等口味边界约束；执行下单前先 dry-run 校验外卖券依赖与预算权限一致性，确认团队需求清单全部门禁通过后再集中放量采购，若遇门店缺货立即回滚至备选便利店并归档账单证据链。"
}
```

### 4.3 二阶段 DPO 偏好对齐配比（约 20,000 条训练 + 800 条验证）

写入 `data/processed/dpo_train.jsonl` 与 `dpo_val.jsonl`，字段统一使用 `instruction`（置空）、`input`、`chosen`、`rejected`：

1. **反背书具象化偏好对（$50\%$）**：`input` 为 `"【叠甲·满级】原文：{human}\n输出："`，`chosen` 为紧扣原句细节映射的 `gpt_max`，`rejected` 为空喊口号的 `bad_template`。
2. **彻底脱水解压偏好对（$35\%$）**：`input` 为 `"【脱水说人话】原文：{gpt_max}\n输出："`，`chosen` 为干净 `human`，`rejected` 为仍残留半截基线、核验黑话的 `gpt_light`。
3. **纯净人话免打扰偏好对（$15\%$）**：`input` 为 `"【脱水说人话】原文：{human}\n输出："`，`chosen` 为原句 `human`，`rejected` 为强行套话润色的 `general_slop`。

### 4.4 `data/processed/dataset_info.json` 精确配置

```json
{
  "slopz_sft_train": {
    "file_name": "sft_train.jsonl",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output"
    }
  },
  "slopz_sft_val": {
    "file_name": "sft_val.jsonl",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output"
    }
  },
  "slopz_dpo_train": {
    "file_name": "dpo_train.jsonl",
    "ranking": true,
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "chosen": "chosen",
      "rejected": "rejected"
    }
  },
  "slopz_dpo_val": {
    "file_name": "dpo_val.jsonl",
    "ranking": true,
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "chosen": "chosen",
      "rejected": "rejected"
    }
  }
}
```

---

## 5. Milestone 3：Token 门禁断言与 `Qwen3-0.6B-Base` 两阶段微调

### 5.1 训练前 Token 掩码断言门禁（`scripts/04_verify_tokens.py`）

正式拉起 GPU 训练前，Agent 必须调用 `LLaMA-Factory` 数据加载器抽检 5 条样本并执行以下硬断言：

1. 解码 `input_ids` 全文**不包含** `<|im_start|>`、`<|im_end|>`、`<think>`、`</think>`；
2. `输出：` 及其之前所有 Token 对应的 `labels` 严格等于 `-100`；
3. 序列末尾恰好以单个 `<|endoftext|>`（Token ID `151643`）作为最后一个有效监督 Token 收尾。

### 5.2 阶段一：全参数 SFT 配置（`configs/slopz_0.6b_sft.yaml`）

严格控制 `num_train_epochs: 1.0`，防止一比多同源语料导致模型死记硬背目标句：

```yaml
### model
model_name_or_path: Qwen/Qwen3-0.6B-Base
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: full

### dataset
dataset_dir: data/processed
dataset: slopz_sft_train
eval_dataset: slopz_sft_val
template: empty
cutoff_len: 512
overwrite_cache: true
preprocessing_num_workers: 8

### output
output_dir: saves/slopz-0.6b-sft
logging_steps: 25
save_steps: 250
eval_strategy: steps
eval_steps: 250
save_total_limit: 3
load_best_model_at_end: true
plot_loss: true

### train
# 默认适配 24GB 显存显卡（如 RTX 4090 / 4090D）
# 若在 8GB 显存笔记本（如 RTX 4060 Laptop）本地训练，请改为：
# per_device_train_batch_size: 4, gradient_accumulation_steps: 16, optim: adamw_8bit, gradient_checkpointing: true
per_device_train_batch_size: 16
gradient_accumulation_steps: 4
learning_rate: 3.0e-5
num_train_epochs: 1.0
lr_scheduler_type: cosine
warmup_ratio: 0.06
bf16: true
weight_decay: 0.01
ddp_timeout: 180000000
```

### 5.3 阶段二：全参数 DPO 配置（`configs/slopz_0.6b_dpo.yaml`）

```yaml
### model
model_name_or_path: saves/slopz-0.6b-sft
trust_remote_code: true

### method
stage: dpo
do_train: true
finetuning_type: full
pref_beta: 0.1
pref_loss: sigmoid

### dataset
dataset_dir: data/processed
dataset: slopz_dpo_train
eval_dataset: slopz_dpo_val
template: empty
cutoff_len: 512
overwrite_cache: true

### output
output_dir: saves/slopz-0.6b-dpo
logging_steps: 20
save_steps: 200
eval_strategy: steps
eval_steps: 200
save_total_limit: 2
load_best_model_at_end: true

### train
# 若在 8GB 显存设备运行，改为 per_device_train_batch_size: 2, gradient_accumulation_steps: 32, optim: adamw_8bit, gradient_checkpointing: true
per_device_train_batch_size: 8
gradient_accumulation_steps: 8
learning_rate: 5.0e-7
num_train_epochs: 1.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
```

---

## 6. Milestone 4：四维自动化验收矩阵（`scripts/05_evaluate_model.py`）

在 500 条独立测试样本上批量推理并生成 `EVAL_REPORT.md`，必须全部通过以下四项门禁指标后方可打包导出：

| 验收维度 | 测试档位 | 计算方法 | 通过门禁阈值 |
| :--- | :--- | :--- | :--- |
| **1. 数字与实体保真率** | `-1` / `-9` / `-d` 全量 | 正则对比输入与输出中的数字、百分比、非口癖英文词一致率 | $\ge 97.0\%$ |
| **2. 满级叠甲风味与多样性** | `slopz -9`（`【叠甲·满级】`） | 单句命中五大叠甲特征库均值；输出句前 4 字的 `Distinct-4` 比例 | 命中均值 4 至 10 个；`Distinct-4` $\ge 0.70$ |
| **3. 解压清除率与压缩比** | `slopz -d`（输入 `gpt_max`） | 防御叠甲与八股口癖词（不能说明/拆开看/两码事/取决于/稳妥起见/赋能/抓手等）零残留比例；字数缩减幅度 | 零残留率 $\ge 94.0\%$；字数缩减 $50\%$ 至 $80\%$ |
| **4. 纯净人话免打扰率** | `slopz -d`（输入纯人类句） | `rapidfuzz.fuzz.ratio` 归一化字符相似度 $\ge 92$ 的样本占比 | $\ge 88.0\%$ |

---

## 7. Milestone 5：GGUF 量化导出与 `slopz` 端侧调用实现

### 7.1 带 `imatrix` 保护的量化脚本（`scripts/06_export_gguf.sh`）

先从验证集中抽取 500 条包含三种真实前缀的完整样本写入 `data/imatrix_calib.txt`，保护低比特量化下 `dry-run`、`SHA256` 与高频中文口语词的权重精度：

```bash
#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="saves/slopz-0.6b-dpo"
DIST_DIR="dist"
LLAMA_CPP_DIR="./llama.cpp"
mkdir -p "${DIST_DIR}"

# 1. 转换 HuggingFace 权重为 FP16 GGUF
python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
  --outfile "${DIST_DIR}/slopz-0.6b-f16.gguf" \
  --outtype f16

# 2. 导出高保真桌面版 Q8_0 (~640MB)
"${LLAMA_CPP_DIR}/build/bin/llama-quantize" \
  "${DIST_DIR}/slopz-0.6b-f16.gguf" \
  "${DIST_DIR}/slopz-0.6b-q8_0.gguf" Q8_0

# 3. 计算 imatrix 重要性矩阵并导出端侧超轻量版 Q4_K_M (~380MB)
"${LLAMA_CPP_DIR}/build/bin/llama-imatrix" \
  -m "${DIST_DIR}/slopz-0.6b-f16.gguf" \
  -f "data/imatrix_calib.txt" \
  -o "${DIST_DIR}/slopz.imatrix" \
  --chunks 64

"${LLAMA_CPP_DIR}/build/bin/llama-quantize" \
  --imatrix "${DIST_DIR}/slopz.imatrix" \
  "${DIST_DIR}/slopz-0.6b-f16.gguf" \
  "${DIST_DIR}/slopz-0.6b-q4_k_m.gguf" Q4_K_M
```

### 7.2 端侧纯文本推理引擎（`slopz/engine.py`）

完全离线运行，按档位自动切换解码温度（注水档放开温度激发造梗多样性，解压档低温锁死发散保真）：

```python
import os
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
        "temperature": 0.72,
        "top_p": 0.92,
        "min_p": 0.05,
        "repeat_penalty": 1.12,
        "max_tokens": 320,
    },
    "d": {
        "prefix": "【脱水说人话】",
        "temperature": 0.15,
        "top_p": 0.85,
        "min_p": 0.08,
        "repeat_penalty": 1.05,
        "max_tokens": 200,
    },
}

STOP_TOKENS = ["<|endoftext|>", "\n\n", "【叠甲", "【脱水", "原文："]


class SlopzEngine:
    def __init__(self, model_path: str | None = None, n_threads: int = 6, n_ctx: int = 1024):
        resolved_path = model_path or os.getenv("SLOPZ_MODEL_PATH", "./dist/slopz-0.6b-q4_k_m.gguf")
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
```

### 7.3 Unix 风格命令行工具（`slopz/cli.py`）

```python
import argparse
import sys
from slopz.engine import SlopzEngine


def main():
    parser = argparse.ArgumentParser(
        prog="slopz",
        description="slopz: GPT defensive engineering slop compressor (-1/-9) & human decompressor (-d)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-1", "--light", action="store_true", help="Level 1: light GPT engineering tone")
    group.add_argument("-9", "--max", action="store_true", help="Level 9: max GPT probe/gate/rollback slop (default)")
    group.add_argument("-d", "--decompress", action="store_true", help="Decompress GPT/AI slop back to plain human Chinese")
    parser.add_argument("-m", "--model", default=None, help="Path to slopz-0.6b GGUF file")
    parser.add_argument("text", nargs="?", default=None, help="Input text (reads from stdin if omitted)")

    args = parser.parse_args()
    raw_text = args.text if args.text is not None else sys.stdin.read()
    if not raw_text or not raw_text.strip():
        parser.error("No input text provided.")

    level = "d" if args.decompress else ("1" if args.light else "9")
    engine = SlopzEngine(model_path=args.model)
    print(engine.transform(raw_text, level=level))


if __name__ == "__main__":
    main()
```

---

## 8. Agent 分步执行清单（Step-by-Step Runbook）

1. **Step 1（环境与种子准备）**：初始化 `slopz` 目录结构与虚拟环境，安装依赖并运行 `scripts/01_prepare_seeds.py`，产出 25,000 条纯净中文种子语料 `data/seeds/seeds_25k.jsonl`。
2. **Step 2（20 条 API 冒烟测试）**：读取 `.env` 中的密钥执行 `python scripts/02_synthesize_async.py --limit 20 --output data/raw_synth/smoke.jsonl`（或封装于 `00_smoke_test_api.py`），人工或脚本抽检前 5 条输出，确认 `gpt_max` 具象绑定自然、无空字符串返回、起手视角轮换生效。
3. **Step 3（高并发抢跑落盘 — 最高优先级）**：执行 `python scripts/02_synthesize_async.py --concurrency 50`，在 `DeepSeek-V4.1-Flash` 额度到期前将全量合成数据持久化至 `data/raw_synth/dsv41_raw.jsonl`。
4. **Step 4（离线清洗组装与 Token 断言）**：运行 `scripts/03_build_datasets.py` 生成 SFT / DPO 数据集与 `dataset_info.json`，随后运行 `scripts/04_verify_tokens.py` 通过标签掩码与单 `<|endoftext|>` 结束符断言。
5. **Step 5（SFT 与 DPO 两阶段微调）**：依次执行 `llamafactory-cli train configs/slopz_0.6b_sft.yaml` 与 `llamafactory-cli train configs/slopz_0.6b_dpo.yaml`。
6. **Step 6（验收、量化与 CLI 安装自测）**：运行 `scripts/05_evaluate_model.py` 确认四项门禁达标，执行 `scripts/06_export_gguf.sh` 导出 `slopz-0.6b-q8_0.gguf` 与 `slopz-0.6b-q4_k_m.gguf`，最后执行 `pip install -e .` 验证 `slopz -1`、`slopz -9`、`slopz -d` 与管道输入的端到端延迟及改写质量。