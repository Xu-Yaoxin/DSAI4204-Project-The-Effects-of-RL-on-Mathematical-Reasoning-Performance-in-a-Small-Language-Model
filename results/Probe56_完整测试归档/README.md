# Probe56 数学推理测试归档

[打开归档首页](打开归档.html) · [直接按题阅读](逐题阅读/index.html) · [最终推导核查报告](probe56_review/proof_audit/report_zh.md)

解压整个文件夹，再用浏览器打开 `打开归档.html` 即可离线阅读。逐题页面按 F01–F28（熟悉题）和 T01–T28（迁移题）排列。每页包含原题、标准答案、参考推导和 32 条完整回答；展开任意一次作答，可以对照生成原文、原评分、终止原因和逐答核查依据。

## 这次评测记录了什么

同一组 56 道题分别交给 Qwen3.5-2B-Base 和加载 checkpoint-384 LoRA 的 RL 模型。每题每模型 16 次采样，合计 1,792 次。这些报告使用同一批已完成的回答。原评分判断是否按提交结果命中标准答案，最终核查判断保存的回答是否曾完成正确推导；只要口径不同，同一份回答可能得到不同结论。

| 评分口径 | Base 成功次数 | RL 成功次数 | Base 16 次内至少成功一次 | RL 16 次内至少成功一次 |
|---|---:|---:|---:|---:|
| 原 v4 评分 | 21/896（2.34%） | 63/896（7.03%） | 11/56 题 | 18/56 题 |
| 最终逐答推导核查 | 20/896（2.23%） | 84/896（9.38%） | 10/56 题 | 20/56 题 |

## 报告与证据

| 想查看的内容 | 文件 |
|---|---|
| 原始评分、熟悉组和迁移组的 pass@1、pass@4、pass@16 | [原始评测报告](probe56/analysis/report.md) |
| 哪些题的成功率下降，解法是否更集中 | [成功率与解题路线分析](probe56_review/findings_zh.md) |
| 答对后继续生成、重复、超时和特殊个案 | [异常案例分析](probe56_review/anomalies/findings_zh.md) |
| 最终确认解对、碰巧命中及解出后漏分的次数 | [逐答核查报告](probe56_review/proof_audit/report_zh.md) |
| 每一道题改判前后的次数以及每份回答的判断依据 | [56 题对照表](probe56_review/proof_audit/per_question.csv) · [逐答记录](probe56_review/proof_audit/response_reviews.jsonl) · [改判与边界案例](probe56_review/proof_audit/changed_and_flagged.csv) |
| 熟悉题 896 份解题方法标签及各题的路线分布 | [逐答标签](probe56_review/familiar_labels.csv) · [路线分布](probe56_review/familiar_methods.json) |

## 原始数据

- [熟悉题库](math_probe56/data/familiar.jsonl)和[迁移题库](math_probe56/data/transfer.jsonl)各含 28 题，保留题干、金标、参考解法、题型和难度依据。
- 四个原始回答分片各有 448 条记录，可直接读取[熟悉题 Base](probe56/familiar/base/samples.jsonl)、[熟悉题 RL](probe56/familiar/rl/samples.jsonl)、[迁移题 Base](probe56/transfer/base/samples.jsonl)和[迁移题 RL](probe56/transfer/rl/samples.jsonl)。同目录还保存了生成配置、终止记录和逐 token 日志。
- [逐答原始分数](probe56/analysis/scores.jsonl)、[原始分组汇总](probe56/analysis/summary.json)、[原始盲评材料](probe56/analysis/review/blind_responses.jsonl)与[生成日志](probe56/logs/)均随包保存。
- 网页和报告将每题的作答编为第 1–16 次。原始 JSONL 的 `sample_index` 为 0–15；两者相差 1。逐答核查记录里的 `source` 是相对于 `probe56/` 的路径。

## 离线复算

从解压后的归档根目录运行以下命令，可用 Python 3.11 和标准库复算最新成功率，并独立核验两组金标。

```bash
python3 probe56_review/proof_audit/recalculate.py --run ./probe56 --output ./复算输出/逐答核查
python3 math_probe56/tests/check_familiar_gold.py
python3 math_probe56/tests/check_transfer_gold.py
```

原评分、解法标签与逐 token 异常分析的复算步骤见[复算说明](复算支持/使用说明.md)。

[文件哈希清单](SHA256SUMS.txt)覆盖除清单自身外的全部归档文件。在 macOS 的归档根目录运行 `shasum -a 256 -c SHA256SUMS.txt` 可校验解压后的内容。
