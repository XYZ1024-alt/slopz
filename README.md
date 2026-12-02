# `slopz` (`slopz-0.6b`)

**超轻量级中文「GPT 防御叠甲注水 (`-1` / `-9`) ⇄ 脱水说人话 (`-d`)」双向端侧命令行工具**

- **模型权重 (GGUF)**：[XYZ10124/slopz-0.6b-GGUF](https://huggingface.co/XYZ10124/slopz-0.6b-GGUF)（`Q4_K_M` 仅 **378 MB**，`Q8_0` **610 MB**）
- **开源数据集**：[XYZ10124/slopz-dataset](https://huggingface.co/datasets/XYZ10124/slopz-dataset)（2.45 万条 GPT-6 / GPT-6.2 七流派四路改写 + 7.5 万 SFT + 2 万 DPO）
- **基座与范式**：基于 `Qwen/Qwen3-0.6B-Base` 纯文本续写范式（`template: empty`，剥离 Chat 模板与 `<think>` 思维链开销），经两阶段全参数 **SFT + DPO** 对齐与 `imatrix` 保护量化，内置 `frequency_penalty` 与退化重复早停护栏，纯 CPU 离线推理单条耗时约 **1.5 秒**。

---

## 核心能力与三档模式

模仿 `gzip` / `zstd` 压缩等级语义，`slopz` 提供三种双向文风转换模式：

| 命令参数 | 内部路由前缀 | 功能定位 |
| :--- | :--- | :--- |
| `slopz -1` | `【叠甲·轻度】` | **轻度叠甲**：克制的审慎边界表达（证据范围切割、窄口径声明、轻度工程收口与暂估免责） |
| `slopz -9` | `【叠甲·满级】` | **满级叠甲（默认）**：覆盖 GPT-6 / GPT-6.2 / Codex 七大典型流派（证据边界切割、Codex 工程黑话、窄口径诚实汇报、提前纠正误解、机械辩证调停、考古散文诗、塑料共情与进度官腔） |
| `slopz -d` | `【脱水说人话】` | **脱水解压**：一键剥离满级叠甲、公文套话与翻译腔还原大白话；支持 4–15 字超短句稳定收尾；**若输入本就是干净自然人话，触发恒等护栏原样输出（免打扰率 98.4%）** |

---

## 快速安装与使用

### 1. 安装 CLI

```bash
pip install git+https://github.com/XYZ1024-alt/slopz.git
```

首次运行时，若本地未指定 `-m` 权重路径，`slopz` 会自动从 Hugging Face 拉取 `slopz-0.6b-q4_k_m.gguf`（378 MB）并缓存至本地，后续完全离线运行。（国内网络可配置环境变量 `HF_ENDPOINT=https://hf-mirror.com` 加速首次拉取。）

### 2. 命令行示例

```bash
# 1. 轻度叠甲 (-1)
slopz -1 "密码错了。"
# -> 单凭“密码错了”这一句还不能确定是输入错误还是提示失效，也不能直接认定就是密码本身错位。纸面上能确认的只是当前这个凭证不匹配。

# 2. 满级叠甲 (-9，默认档，多流派自然切换)
slopz -9 "猫把客厅那盆绿萝刨翻了，晚上回来顺手扫一下。"
# -> 先把客厅那盆绿萝被刨翻这件事收口到同一个入口，调用边界保住了：先确认泥土是不是真散在客厅地面上，再把清理动作压实到“晚上回来顺手扫一下”这一个口径里，别顺手把猫也一起当成可整理的植物对象。本轮先落盘留档。

# 3. 脱水说人话 (-d，支持清除 GPT 叠甲、超短句与常规公文黑话)
slopz -d "关于测试一下性能这件事，不能简单等同于随便跑个例。先小范围试一下更稳妥，毕竟具体场景和预期是否匹配需要再确认。"
# -> 测试一下性能吧，随便跑个例。

# 4. Unix 管道与纯净人话恒等护栏（含超短句原样保留不乱改）
echo "快递放门口丰巢柜了，取件码是840219，下班记得拿一下。" | slopz -d
# -> 快递放门口丰巢柜了，取件码是840219，下班记得拿一下。

echo "测试一下性能" | slopz -d
# -> 测试一下性能

# 5. 指定本地 Q8_0 高保真权重
slopz -d -m ./dist/slopz-0.6b-q8_0.gguf "为进一步深化跨部门协同效能、筑牢业务交付底座，团队围绕新版客服工单系统开展了为期两周的小范围试用，将平均响应时长由 18 分钟压降至 6 分钟。"
```

### 3. Python API 调用

```python
from slopz.engine import SlopzEngine

engine = SlopzEngine()  # 自动解析本地或缓存中的 Q4_K_M GGUF
print(engine.transform("今晚八点上线新版本，大家盯一下报错。", level="9"))
print(engine.transform("单凭今晚八点上线这一点，还不足以推出全链路已经稳了……", level="d"))
```

---

## 四维自动化验收指标（500 条零泄漏独立测试集）

完整评测日志与抽样对比见 [`EVAL_REPORT.md`](./EVAL_REPORT.md)：

| 验收维度 | 测试档位 | 实测结果 | 门禁阈值 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 数字与实体保真率** | `-1` / `-9` / `-d` 全量 | **`97.45%`** (`1949/2000`) | `>= 97.0%` | PASS |
| **2. 满级叠甲风味与多样性** | `slopz -9` (`【叠甲·满级】`) | 特征均值 **`5.20`** 个；离线 PyTorch `Distinct-4` = **`0.550`**（句首 Top-8 均匀分散于全部 7 大流派，无单一流派垄断） | 均值 `4~10`；`Distinct-4 >= 0.70` | 部分未达标 |
| **3. 解压清除率与压缩比** | `slopz -d`（输入 `gpt_max`） | 零残留率 **`100.00%`**；字数缩减 **`76.2%`** | 零残留 `>= 94.0%`；缩减 `50%~80%` | PASS |
| **4. 纯净人话免打扰率** | `slopz -d`（输入纯人类句，含 4–15 字超短句） | **`98.40%`** (`fuzz.ratio >= 92`) | `>= 88.0%` | PASS |

---

## 复现全流程（Data → SFT → DPO → GGUF）

详细工程设计见 [`SPEC.md`](./SPEC.md)，端到端复现脚本位于 [`scripts/`](./scripts)：

```bash
# 1. 抽取并去重 25,000 条中文纯净人类种子语料 (LCCC + 超短句池 + COIG-CQIA + humanizer-data)
python scripts/01_prepare_seeds.py

# 2. 异步高并发合成 GPT-6 / GPT-6.2 七流派四路改写语料 (gpt_light / gpt_max / general_slop / bad_template)
cp .env.example .env  # 填入 OpenAI 兼容接口密钥
python scripts/00_smoke_test_api.py --builtin
python scripts/02_synthesize_async.py --concurrency 50

# 3. 离线数字守恒校验、句首反坍缩限流（单一 4 字前缀 <= 4%）与零泄漏切分
python scripts/03_build_datasets.py

# 4. Qwen3-0.6B-Base 纯续写标签掩码与单 <|endoftext|> 门禁断言
python scripts/04_verify_tokens.py

# 5. 两阶段全参数微调 (SFT 1 Epoch + DPO 1 Epoch)
llamafactory-cli train configs/slopz_0.6b_sft.yaml
llamafactory-cli train configs/slopz_0.6b_dpo.yaml

# 6. 500 条独立测试集四维验收与 imatrix GGUF 量化导出
python scripts/05_evaluate_model.py
bash scripts/06_export_gguf.sh
```

## License

Apache-2.0（模型权重衍生自 `Qwen/Qwen3-0.6B-Base` Apache-2.0；数据集使用请同时遵循上游公开语料库对应协议）。
