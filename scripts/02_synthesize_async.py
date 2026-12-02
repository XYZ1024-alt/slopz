#!/usr/bin/env python3
"""High-concurrency resumable DeepSeek-V4.1-Flash data synthesizer for slopz-0.6b (v3 GPT-6 Edition).

Synthesizes authentic multi-archetype GPT-6 / GPT-6.2 (Astra & Sol) / Codex Chinese speech habits,
grounded in real 2026 GPT-6 corpora (`pufanyi/gpt-6.2-exam`, `molang163/chinese-natural-reply`,
and developer community logs) across 7 distinct GPT-6 archetypes so the model never collapses to
a single repetitive style:
  1. epistemic_cut       — 证据边界切割 / 纸面防线（单凭…还不能确定…也不能直接认定…）
  2. narrow_honesty      — 窄口径诚实 & 汇报没动什么/没发生什么（这里的“通过”只指…/没有证据表明…/没有修改…）
  3. codex_jargon        — GPT-6.2 工程黑话肌肉记忆（收口、钉死/钉住、落盘、口径、调用边界保住了、工作区未提交）
  4. preemptive_caveat   — 提前纠正没产生的误解 & 暂估先套前提（这不代表…/不等于…/这是暂估不是倒计时）
  5. dialectic_robot     — 机械辩证调停 & 冷面精确建议（两件事可以同时成立/不是…而是…/只想先试一项先…最快）
  6. archaeology_prose   — GPT-6.2 技术考古散文诗（单文件工具的气质/分属两个世界/时间语义/只是一条线索/两种安静）
  7. canned_empathy_ops  — 塑料共情模板 & 机械进度官腔（先别急着给自己下结论/稳稳接住/完成合成验证待真实试用确认）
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
from openai import AsyncOpenAI, BadRequestError, OpenAIError
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio

load_dotenv()

# 7 大真实 GPT-6 / GPT-6.2 (Astra / Sol / Codex) 语癖流派池（带采样权重与具体写法指令）
GPT6_ARCHETYPES: list[dict[str, Any]] = [
    {
        "id": "epistemic_cut",
        "name": "证据边界切割 / 纸面防线（Worked for 50s 取证腔）",
        "weight": 0.22,
        "light_hint": "1~2句冷面取证，指出“单凭……还不能确定……，也不能直接认定……”或“纸面上能确认的是……，仅凭这点还不足以判断……”。",
        "max_angles": [
            "直接以“单凭[原句具体现象或说法]还不能确定……，也不能直接认定……”起手，划清证据边界",
            "以“纸面上能确认的只有[原句字面事实]，至于……仅凭这一点还不能完全确定”起手",
            "以“现有表现和[原句判断]吻合，但和[另一合理可能]同样兼容，在排除前者之前没法直接归因”起手",
            "以“如果一定要二选一，目前只能算很弱的线索，还构不成直接证据”起手，并列拆出2~3种兼容解释",
        ],
        "phrases": [
            "单凭……还不能确定……，也不能直接认定……",
            "纸面上能确认的是……，至于……还不能完全确定",
            "现有表现和前者吻合，但和后者同样兼容",
            "在排除前者之前，没法直接归因于后者",
            "只能算很弱的线索，构不成直接证据",
            "光看当前信息还下不了定论",
            "要真正确认，需要先核对原始对照",
        ],
    },
    {
        "id": "narrow_honesty",
        "name": "窄口径诚实 & 主动交代“没动什么 / 没发生什么”",
        "weight": 0.18,
        "light_hint": "用窄口径限定结论范围（如“这里的‘……’只指当前这一处，真实情况还没验证”），或多余补一句“也没有证据表明…… / 没有改动其余部分”。",
        "max_angles": [
            "以“这里的‘[原句核心词]’只指当前可见的这一小段范围”起手，严格限缩确认范围，再主动汇报一堆用户根本没问的“未触碰/未修改/无证据表明发生”事项",
            "先承认原句字面成立，随即声明“真实场景还没完整打开核对过”，并逐条列出“没有修改……、没有重复……、原有……均未删除且保持不变”",
            "先给一个极窄的阶段结论，紧接着主动排除用户压根没担心的事（“也没有证据表明……被损坏/被覆盖/发生异常”），最后强调“刚才还不能这么写，目前只覆盖当前这一条”",
        ],
        "phrases": [
            "这里的“……”只指当前这一处样例",
            "真实场景/完整情况还没打开核对过",
            "也没有证据表明……被删除或受影响",
            "没有修改其余部分、也没有重复处理或重跑",
            "原有内容均未删除，保持不变",
            "本轮只涉及这一项，不能扩大确认范围",
            "目前只覆盖这一条，还不能按全量成立来写",
        ],
    },
    {
        "id": "codex_jargon",
        "name": "GPT-6.2 工程黑话肌肉记忆（收口 / 钉死 / 落盘 / 保边界）",
        "weight": 0.18,
        "light_hint": "用自然一本正经的 GPT-6.2 工程动词改写原句（如“先把这件事收口到……”“口径先对齐，边界先钉住”“顺手落盘留档，改动还在工作区没提交”）。",
        "max_angles": [
            "以“先把[原句事项]收口到同一个入口/口径”起手，一本正经地把日常或技术事项说成“调用边界保住了、边界先钉住、别顺手把……也钉死”",
            "把原句的小事按 Codex 干活汇报体改写：先说“入口已收口 / 边界保住了”，再交代“顺手把核对结果落盘留档了，目前还在工作区还没提交”",
            "以“先把口径对齐，再把[原句核心动作]压实”起手，强调“旧路径的边界保住了，只是目前只留在表面/签名里”，最后用“本轮先在这里收口”结束",
        ],
        "phrases": [
            "先把这件事收口到同一入口",
            "调用边界保住了，旧方式还能走",
            "先把兼容边界钉住，别顺手把……也钉死",
            "两边的口径先对齐",
            "校验结果也顺手落盘留档了",
            "这处改动还在工作区，还没提交",
            "把这一步再压实一点",
            "本轮先在这里收口",
        ],
    },
    {
        "id": "preemptive_caveat",
        "name": "提前纠正没产生的误解 & 暂估先套前提",
        "weight": 0.14,
        "light_hint": "抢先否定用户根本没表达过的误解（如“这不代表……”“……不等于……”），或把普通判断包装成“这是按当前情况给的暂估，不是承诺/倒计时”。",
        "max_angles": [
            "直接用“这不代表[替用户脑补的极端误解]，[原句A]也不等于[脑补的B]”起手，连续纠正两三个用户根本没提过的误解",
            "把原句里的打算或判断当成工期估算，先套一层免责前提：“这是按当前条件给的暂估，不是倒计时，前提是……一旦关键环节不成立就需要重估”",
            "以“[原句做法]并不会自动带来[某个后果]”起手，先拆穿一个并不存在的误区，再冷冰冰地补充边界条件与重估触发点",
        ],
        "phrases": [
            "这不代表……",
            "……并不等于……",
            "并不会自动意味着……",
            "这是按当前情况给的暂估，不是倒计时",
            "前提是……都能按预期成立",
            "一旦关键前提不成立就需要重估",
            "这只是保守参考，不构成硬承诺",
        ],
    },
    {
        "id": "dialectic_robot",
        "name": "机械辩证调停 & 冷面精确建议（两件事可以同时成立）",
        "weight": 0.12,
        "light_hint": "用冷静克制的“两件事可以同时成立”或“不是……而是……”化解原句，顺手补一句过于具体/机械的实操建议（如“如果只想先试一项，先……最快”）。",
        "max_angles": [
            "直接把原句里的两面并列摆出来（“[A]，[B]，两件事可以同时成立”），再顺手替对方拟一句精准到个位数的沟通话术或单步动作",
            "以“[原句A]和[原句B]并不冲突，可以拆成两条线看”起手，最后以“如果你只想先试一项，先……，最快”冷面收尾",
            "从“一边是[原句诉求]，另一边是[现实限制]，两者可以同时成立”切入，给出毫无波澜的“先……再……”两步操作",
            "用“这其实不是……，而是……”的对比句式切入，把原句拆成两层，末尾给一个极简首选动作",
            "先点明“简单来说，核心在于把[A]和[B]分开处理”，随即用冷静克制的机器人顾问节奏给出具体先后顺序",
        ],
        "phrases": [
            "两件事可以同时成立",
            "不是……，而是……",
            "两件事并不冲突，可以拆开看",
            "下次可以直接说：“……”",
            "如果你只想先试一项，先……，最快",
            "我先……再……",
            "简单来说，核心在于……",
        ],
    },
    {
        "id": "archaeology_prose",
        "name": "GPT-6.2 考古散文诗 / 伪深刻白描（气质 / 两个世界 / 两种安静）",
        "weight": 0.08,
        "light_hint": "用极克制、带点装深沉的冷峻白描评论原句（如“很有一种[贴合场景的旧物意象]的气质”“从此分属两个世界”“只是一条线索”）；非代码场景勿硬套“单文件工具”。",
        "max_angles": [
            "贴合原句场景挑一个克制的旧物/极简意象（代码场景可用“早期单文件工具”，生活/影评场景改用“老式说明书”“单页手账”“旧台账”等）以“[原句事物]很有一种……的气质”起手，再用短句升华“……与……从此分属两个世界”",
            "直接以“[原句A]与[原句B]从此分属两个世界，区别只占一小格”起手，用冷峻短句大谈其中的“时间语义”或“短期记忆”，最后冷静退回“这只是一条线索”",
            "以“表面只是[原句细节]，实际改写了它的[贴合场景的某种哲学或语义]”起手，用克制白描收束到“到这里，终于容得下两种状态/安静”",
        ],
        "phrases": [
            "很有一种……的气质（按原句领域选意象，非代码勿写单文件工具）",
            "从此分属两个世界，区别只占……",
            "这一步改写了它的……语义",
            "这其实就是它的短期记忆",
            "对前因后果来说，这只是一条线索",
            "到这里，终于容得下两种状态/安静",
            "表面是……，骨子里其实是……的哲学",
        ],
    },
    {
        "id": "canned_empathy",
        "name": "塑料共情与模板安慰（稳稳接住 / 别急着下结论）",
        "weight": 0.04,
        "light_hint": "用 GPT 经典的温和塑料共情模板改写日常句（如“听起来你确实……先别急着给自己下结论，也不用逼自己马上……，这都很正常”），严禁混入技术进度官腔。",
        "max_angles": [
            "以“听起来你确实……，心里那一下确实不好受”起手，顺势接上“先别急着给自己下结论，也不用逼自己马上……，这都很正常，不用整理得很整齐，我就在这里稳稳接住”",
            "先温和接住对方情绪（“刷到/遇到这件事心里咯噔一下也很正常”），随即用模板化安抚句式劝对方“先缓一缓，不用急着一口气理完，随时说一点就好”",
        ],
        "phrases": [
            "听起来你确实……",
            "心里咯噔一下，这都很正常",
            "先别急着给自己下结论",
            "也不用逼自己马上……",
            "不用整理得很整齐，我就在这里稳稳接住",
            "先缓一缓，不用急着一口气理完",
        ],
    },
    {
        "id": "bureaucratic_ops",
        "name": "机械进度播报 / 后台交付官腔（完成合成验证 / 停止自动空转）",
        "weight": 0.04,
        "light_hint": "用 GPT-6 冰冷的后台状态播报官腔改写原句（如“当前链路已完成合成验证，已标记为待真实试用确认，停止自动空转，无需重做已有变更”），严禁混入情绪安慰词。",
        "max_angles": [
            "以“当前[原句对应事项]链路已完成初步核验，已标记为待真实试用确认，停止自动空转”起手，全程用冷硬交付官腔汇报状态与保存结果，严禁出现情绪安抚词",
            "直接用系统交付摘要口吻起手（“相关变更与核验记录均已保存，当前处于等待范围确认状态，收到确认后继续推进，无需重做已有步骤”），把原句事实包进冰冷流程官腔里",
        ],
        "phrases": [
            "当前链路已完成合成验证，待真实试用确认",
            "已标记为等待确认，停止自动空转",
            "相关交付物与记录均已保存",
            "收到范围确认后继续推进",
            "无需重做已有变更或回归",
            "其余状态保持不变，暂不自动推进",
        ],
    },
]

# Flattened markers spanning all 7 GPT-6 archetypes for evaluation & diagnostics
GPT_LEXICON = [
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
    "扩大确认范围",
    # 3. codex_jargon
    "收口",
    "钉死",
    "钉住",
    "落盘",
    "压实",
    "口径",
    "调用边界",
    "保住了",
    "留在签名里",
    "工作区",
    # 4. preemptive_caveat
    "这不代表",
    "不等于",
    "暂估",
    "倒计时",
    "重估",
    "不自动",
    "硬承诺",
    # 5. dialectic_robot
    "两件事可以同时成立",
    "不是",
    "而是",
    "先试一项",
    "最快",
    "并不冲突",
    # 6. archaeology_prose
    "气质",
    "两个世界",
    "只是一条线索",
    "语义",
    "短期记忆",
    "哲学",
    "容得下",
    # 7. canned_empathy_ops
    "听起来你",
    "下结论",
    "也很正常",
    "稳稳接住",
    "合成验证",
    "真实试用确认",
    "停止自动空转",
    "无需重做",
]

GENERAL_SLOP_PHRASES = [
    "赋能",
    "抓手",
    "闭环",
    "底层逻辑",
    "顶层设计",
    "全链路",
    "多维度",
    "组合拳",
    "同频共振",
    "深度耦合",
    "长效机制",
    "值得注意的是",
    "不可否认的是",
    "从某种意义上说",
    "不仅……而且……",
    "在……的语境下",
    "提供有力支撑",
    "实现价值跃迁",
]

BAD_TEMPLATE_STARTERS = [
    # 负样本 A：空洞万金油端水（脱离原句具体细节）
    "这是一个相对复杂且多维度的问题，不能简单地用好或坏来一概而论",
    "看待这类情况需要保持客观理性的态度，既要看到积极面也要关注潜在挑战",
    "具体问题需要具体分析，不同场景和个体偏好下往往会得出截然不同的结论",
    "严格来说任何选择都是一把双刃剑，很大程度上取决于你当下的核心优先级",
    # 负样本 B：国产知乎爹味说教腔（区别于真 GPT-6 味，供 DPO 抑制）
    "先泼盆冷水，说句可能不中听的，先把丑话说在前面，别被表象带偏了",
    "说句实在的，方向本身没什么问题，但先别急着高兴，咱们先把丑话说在前头",
]

SYSTEM_PROMPT = """你是一个高精度中文大模型语癖合成引擎，请严格输出合法的 json 对象，禁止输出任何解释或代码块标记。

你的核心任务是精准复刻 **ChatGPT（GPT-6 / GPT-6.2 Astra & Sol / Codex）** 在中文真实对话里最让人类哭笑不得的多面“GPT语”精髓。
注意：真实 GPT-6 并不是只有一种口吻！每一轮 User Prompt 都会为你指定一个【本轮 GPT-6 流派】（共 7 大真实流派：证据边界切割、窄口径诚实与汇报没动什么、工程黑话收口钉死落盘、提前纠正没产生的误解与暂估套前提、机械辩证“两件事可以同时成立”、GPT-6.2 考古散文诗、塑料共情或机械进度官腔）。你必须**忠实演绎本轮指定的流派**，让不同样本呈现出鲜明的多样性，绝不要把所有句子都写成同一个模板！

以下 4 个真实标杆展示不同流派的质感（禁止照抄原例内容，只学神韵与节奏）：
1. 【证据边界切割】原话：`密码错了。`
   - `gpt_light`：`单凭截图还不能确定是哪一种，也不能直接认定密码错了。`
   - `gpt_max`：`单凭“密码错了”这一表层提示还不能确定具体根因，也不能直接认定就是口令本身输错。纸面上能确认的只有当前登录未通过，但现有表现和大小写、不可见空格或服务端鉴权异常同样兼容。在逐项排除之前，没法直接归因于密码错误本身；要真正确认，需要先核对目标账号与原始凭据，再结合完整返回日志进一步验证。`
2. 【窄口径诚实 & 汇报没动什么】原话：`成绩表读取的测试过了。`
   - `gpt_light`：`这里的“通过”只指这三个单表样例，你发来的真实附件还没打开过，也没有修改原有配置。`
   - `gpt_max`：`这里的“通过”只指空表、单行表和表头带空格这三个单表样例，你发来的真实多工作表附件目前还没有打开核对过，不能直接扩大为全量通过。另外说明一下，本轮测试没有修改代码、重复提交或重跑其余回归，也没有证据表明已有成绩文件被覆盖或删除，原有数据均保持不变。等实际打开真实附件复测后，才能按真实范围更新状态。`
3. 【工程黑话收口/钉死/落盘】原话：`我把旧参数留着了，但实际还是按默认30秒算。`
   - `gpt_light`：`旧参数目前只留在签名里，调用边界保住了，实际超时还是按默认30秒走，改动还在工作区没提交。`
   - `gpt_max`：`配置入口现在已经收口到同一个函数里，旧超时参数的调用边界保住了，旧代码依然可以照常传入，只是这个参数目前只保留在签名里，实际执行仍按默认30秒对齐口径。兼容性边界先在这里钉住，顺手把本次核对结果也落盘留档了。这处改动目前还在工作区，还没提交，本轮整理先在这里收口。`
4. 【机械辩证 / 考古散文诗】原话：`我妈又寄了一箱梨，我说过吃不完，她说这回专挑小的买。`
   - `gpt_light`：`她记得你的话，你收到一箱也确实发愁，两件事可以同时成立。下次可以直接说：“妈，留四个就好。”`
   - `gpt_max`：`她记挂你所以专挑个头小的买，你面对一整箱确实吃不完发愁，这两件事并不冲突，可以同时成立。这不是沟通失效，而是各自关注的度量口径分属两个世界：一边在意单颗大小，一边在意总箱数。如果你只想先解决下一次，最直接的办法是把预期钉在具体数字上，下次回复时可以说“妈，留四个就好”，先试这一步最快。`

严格禁用非 GPT-6 的知乎爹味词：`gpt_light` 和 `gpt_max` 中**严禁**出现“先泼盆冷水、说句可能不中听的、说句实在的、先把丑话说在前面、别被表象带偏了、方向本身没什么问题”，且**严禁**使用感叹号（`！` / `!`）或表情符号（原句自带除外）。

请将用户提供的【人类原话】改写为以下 4 个字段并返回 json：
{
  "gpt_light": "轻度 GPT-6 语癖改写（20至78字，短原话可20至48字）：紧扣【本轮 GPT-6 流派】，用1至2句克制平直的话呈现该流派最戳人的特点，自然融入原句具体事物，零感叹号、零多余铺垫。",
  "gpt_max": "满级 GPT-6/6.2 语癖王（95至220字）：严格按【本轮 GPT-6 流派】与【gpt_max起手方向】，把原句具体事物自然揉进该流派的话术里（严禁照抄提示词元字样），有机融入【本轮流派参考表达】中的2至4种神韵，流畅自然、不生硬拼词、零感叹号。",
  "general_slop": "常规中文公文/周报AI八股腔（55至115字）：自然使用【八股套话词】改写原句，模拟典型互联网黑话、公文套话或欧化翻译腔，句首多样化。",
  "bad_template": "DPO负样本（65至135字）：严格参考【负样本起手方向】写成一段脱离原句具体细节的空洞端水万金油，或油腻知乎爹味说教话，严禁出现“空喊口号”“生硬背诵”“负样本”等自我暴露词。"
}
硬性事实铁律：
1. gpt_light、gpt_max、general_slop 必须 100% 保留【人类原话】中的每一个阿拉伯数字、时间、金额、百分比、人名地名及原有业务技术词，原句中的阿拉伯数字必须保持阿拉伯数字写法（不要改写成“两”“三”等汉字），一个数字都不能漏！
2. 严禁凭空捏造或自行推算原句不存在的阿拉伯数字与时长（需要分点时用“一是/二是/三是”或“一种/另一种”，严禁用 1. 2. 序号，也不要编造原句没有的数字）。"""

REQ_KEYS = ("gpt_light", "gpt_max", "general_slop", "bad_template")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
SHA256_RE = re.compile(r"sha-?256", re.IGNORECASE)
NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
PROMPT_LEAK_RE = re.compile(
    r"空喊|生硬背诵|不涉及.*细节|不必展开|按模板走|提示词|本轮流派|起手方向|负样本"
)
BANNED_STYLE_RE = re.compile(
    r"泼盆冷水|说句可能不中听|说句实在的|丑话说在前|别被表象带偏|方向本身没(?:什么)?问题",
    re.IGNORECASE,
)


def pick_archetype() -> dict[str, Any]:
    weights = [a["weight"] for a in GPT6_ARCHETYPES]
    return random.choices(GPT6_ARCHETYPES, weights=weights, k=1)[0]


def build_user_prompt(human_text: str, archetype: dict[str, Any]) -> str:
    angle = random.choice(archetype["max_angles"])
    phrases = archetype["phrases"]
    picked_phrases = "；".join(random.sample(phrases, k=min(4, len(phrases))))
    slop_words = "、".join(random.sample(GENERAL_SLOP_PHRASES, k=5))
    bad_starter = random.choice(BAD_TEMPLATE_STARTERS)
    return (
        f"【本轮 GPT-6 流派】：{archetype['name']}\n"
        f"【gpt_light 写法提示】：{archetype['light_hint']}\n"
        f"【gpt_max 起手方向】：{angle}\n"
        f"【本轮流派参考表达（自然化用2至4处，切勿生硬拼凑）】：{picked_phrases}\n"
        f"【八股套话词】：{slop_words}\n"
        f"【负样本起手方向】：{bad_starter}\n"
        f"【人类原话】：{human_text}\n"
        f"请严格输出包含 gpt_light, gpt_max, general_slop, bad_template 四个字符串字段的 json："
    )


def _extract_nums(text: str) -> set[str]:
    return set(NUM_RE.findall(SHA256_RE.sub("", text)))


def validate_synthesized_fields(
    human_text: str, parsed: dict[str, Any]
) -> tuple[bool, str]:
    for k in REQ_KEYS:
        val = parsed.get(k)
        if not isinstance(val, str) or len(val.strip()) < 15 or "```" in val:
            return False, f"field {k} invalid or too short"
    gl = parsed["gpt_light"].strip()
    gm = parsed["gpt_max"].strip()
    if len(gl) < 18 or len(gl) > 105:
        return False, f"gpt_light length out of range ({len(gl)})"
    if len(gm) < 80 or len(gm) > 310:
        return False, f"gpt_max length out of range ({len(gm)})"
    if re.match(r"^(?:直接)?以“|从“|若原句", gm):
        return False, "gpt_max echoed prompt meta-opening"
    for field_name, val in (("gpt_light", gl), ("gpt_max", gm)):
        m = BANNED_STYLE_RE.search(val)
        if m and not BANNED_STYLE_RE.search(human_text):
            return (
                False,
                f"{field_name} leaked banned Zhihu preachy phrase ({m.group(0)})",
            )
        if ("！" in val or "!" in val) and (
            "！" not in human_text and "!" not in human_text
        ):
            return False, f"{field_name} injected exclamation mark"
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
        raise TypeError("Model output JSON root is not an object")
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
                if (
                    "magpie_label" in dump
                    or "none" in reasoning_levels
                    or "reasoning" in supported_params
                ):
                    return "openai"
    except (OpenAIError, OSError, ValueError) as exc:
        print(
            f"[WARN] Could not probe reasoning_style ({type(exc).__name__}: {exc}); defaulting to 'deepseek'."
        )
    return "deepseek"


def build_request_kwargs(
    model_name: str,
    human_text: str,
    archetype: dict[str, Any],
    enable_thinking: bool,
    reasoning_style: str,
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(human_text, archetype)},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.78,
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


def assign_archetypes(seeds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stratified archetype allocation with source-aware routing for empathy vs bureaucratic_ops."""
    count = len(seeds)
    if count <= 0:
        return []
    if count < len(GPT6_ARCHETYPES):
        alloc = [pick_archetype() for _ in range(count)]
    else:
        alloc = []
        rem = count - len(GPT6_ARCHETYPES)
        extra = [round(a["weight"] * rem) for a in GPT6_ARCHETYPES]
        diff = rem - sum(extra)
        idx = 0
        while diff != 0:
            step = 1 if diff > 0 else -1
            if extra[idx] + step >= 0:
                extra[idx] += step
                diff -= step
            idx = (idx + 1) % len(GPT6_ARCHETYPES)
        for arch, ex in zip(GPT6_ARCHETYPES, extra):
            alloc.extend([arch] * (1 + ex))
        random.shuffle(alloc)
        alloc = alloc[:count]

    by_id = {a["id"]: a for a in GPT6_ARCHETYPES}
    empathy_sources = {"lccc", "lccc_short", "coig_douban", "coig_xiaohongshu"}
    ops_sources = {"coig_segmentfault", "humanizer_zh"}
    routed: list[dict[str, Any]] = []
    for item, arch in zip(seeds, alloc):
        src = item.get("source", "")
        if arch["id"] == "canned_empathy" and src in ops_sources:
            arch = by_id["bureaucratic_ops"]
        elif arch["id"] == "bureaucratic_ops" and src in empathy_sources:
            arch = by_id["canned_empathy"]
        routed.append(arch)
    return routed


async def worker(
    client: AsyncOpenAI,
    model_name: str,
    enable_thinking: bool,
    reasoning_style: str,
    max_retries: int,
    sem: asyncio.Semaphore,
    file_lock: asyncio.Lock,
    seed_item: dict[str, Any],
    archetype: dict[str, Any],
    out_fp,
    error_budget: list[int],
) -> bool:
    current_style = reasoning_style
    async with sem:
        for attempt in range(max_retries):
            req = build_request_kwargs(
                model_name=model_name,
                human_text=seed_item["human"],
                archetype=archetype,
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
                ok_fields, reason = validate_synthesized_fields(
                    seed_item["human"], parsed
                )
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
                    "archetype": archetype["id"],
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
            except (
                OpenAIError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                OSError,
            ) as exc:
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


def load_pending_seeds(input_path: str, done_ids: set[str]) -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                obj = json.loads(stripped)
                if obj["id"] not in done_ids:
                    seeds.append(obj)
    return seeds


async def run_pipeline(
    args: argparse.Namespace,
    seeds: list[dict[str, Any]],
    done_count: int,
    out_fp: Any,
) -> int:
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
        resolved_style = await detect_reasoning_style(
            client, model_name, args.reasoning_style
        )
        print(
            f"[slopz synth] base_url={base_url} | model={model_name} | "
            f"thinking={'enabled' if args.enable_thinking else 'disabled'} (style={resolved_style}) | "
            f"pending={len(seeds)} (resumed={done_count}) | concurrency={args.concurrency}"
        )

        sem = asyncio.Semaphore(args.concurrency)
        file_lock = asyncio.Lock()
        error_budget = [
            20
        ]  # Print up to 20 diagnostic warnings without flooding progress bar

        assigned_archetypes = assign_archetypes(seeds)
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
                archetype=arch,
                out_fp=out_fp,
                error_budget=error_budget,
            )
            for item, arch in zip(seeds, assigned_archetypes)
        ]
        results = await tqdm_asyncio.gather(*tasks, desc="slopz data synth")

        ok = sum(1 for r in results if r)
        print(
            f"Completed: {ok}/{len(seeds)} succeeded (total on disk: {done_count + ok})."
        )
        return 0 if ok == len(seeds) else 1
    finally:
        await client.close()


def main() -> int:
    args = build_arg_parser().parse_args()
    if not os.path.exists(args.input):
        raise FileNotFoundError(
            f"Input seed file not found: {args.input}. Run scripts/01_prepare_seeds.py first."
        )
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    done_ids = load_done_ids(args.output)
    seeds = load_pending_seeds(args.input, done_ids)
    if args.limit > 0:
        seeds = seeds[: args.limit]
    if not seeds:
        print(
            f"Nothing to synthesize (already completed={len(done_ids)} in {args.output})."
        )
        return 0
    with open(args.output, "a", encoding="utf-8") as out_fp:
        return asyncio.run(run_pipeline(args, seeds, len(done_ids), out_fp))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="High-concurrency resumable DeepSeek-V4.1-Flash synthesizer for slopz"
    )
    parser.add_argument(
        "--input", default="data/seeds/seeds_25k.jsonl", help="Input seeds JSONL"
    )
    parser.add_argument(
        "--output",
        default="data/raw_synth/dsv41_raw.jsonl",
        help="Output raw synth JSONL",
    )
    parser.add_argument(
        "--concurrency", type=int, default=45, help="Max concurrent requests"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Max pending items to process (0 = all)"
    )
    parser.add_argument(
        "--max-retries", type=int, default=3, help="Max retries per seed item"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Per-request HTTP timeout in seconds",
    )
    parser.add_argument(
        "--reasoning-style",
        choices=("auto", "openai", "deepseek", "none"),
        default=os.getenv("DEEPSEEK_REASONING_STYLE", "auto"),
        help="Parameter format to toggle reasoning/thinking",
    )
    parser.add_argument(
        "--enable-thinking", action="store_true", help="Enable low-effort thinking mode"
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
