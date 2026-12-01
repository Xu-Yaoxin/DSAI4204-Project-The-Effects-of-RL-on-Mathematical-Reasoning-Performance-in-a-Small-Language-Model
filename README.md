# DSAI4207 · How reinforcement learning changes a small language model’s mathematical reasoning

**English** · [中文说明](#中文说明) · [Download the complete Probe56 dataset](https://github.com/Xu-Yaoxin/DSAI4207-Project-The-Effects-of-RL-on-Mathematical-Reasoning-Performance-in-a-Small-Language-Model/releases/tag/probe56-v1)

We compared Qwen3.5-2B-Base with the same model after reinforcement learning with verifiable rewards (RLVR). On 200 held-out MATH problems, training raised single-attempt accuracy from **43.53% to 61.50%**. We then tested the same checkpoint on **56 new problems** to ask where that improvement came from. The follow-up examines the solutions themselves, including correct numbers reached by faulty reasoning and valid solutions lost to timeouts or answer extraction.

## Experiment 1 · Training and evaluation on 200 MATH problems

An earlier GSM8K run already covered 95.0% of problems with 16 attempts from Base. We moved to a harder subset of MATH Level 4, restricted to problems that could be solved without a diagram and had an exact rational answer. We used **512 training problems, 128 development problems and 200 held-out test problems**. We froze the base weights and trained a LoRA adapter with Group Relative Policy Optimization (GRPO) for three epochs. The development set selected **checkpoint-384**, which answered 309 of 512 development attempts correctly. [Training and data](code/math_l4_v1/) · [Checkpoint selection](archive/math_l4/experiment/outputs/math_l4_v1_fix1/selection.json)

Both models answered each test problem 16 times under the same prompt, sampling settings and 300-second limit. The v3 scorer supplied training rewards and development scores. The final v4 scorer corrected answer extraction on the saved test responses. **Pass@1** estimates single-attempt accuracy using all 16 samples per problem. **Pass@16** counts problems with at least one success.

| Metric | Base | RL | Gain in percentage points (paired 95% CI) |
|---|---:|---:|---:|
| Pass@1 | 43.53% | 61.50% | +17.97 [15.09, 20.91] |
| Pass@4 | 69.63% | 81.93% | +12.29 [8.94, 15.70] |
| Pass@16 | 85.50% (171/200) | 94.00% (188/200) | +8.50 [4.00, 13.00] |

Correct responses rose from **1,393 to 1,968 out of 3,200 per model**. Of the 575 additional correct responses, 514 came from the 167 problems both models solved at least once. On one algebra problem, Base solved 12 of 16 attempts using either factoring or the quadratic formula. RL solved all 16 using the quadratic formula. This example motivated a closer look at how often models reuse a solution method. [Analysis and sensitivity checks](ANALYSIS.md) · [Per-problem results](results/final/per_question.jsonl)

## Experiment 2 · Probe56 follow-up

We evaluated the original Base and checkpoint-384 on 56 newly designed problems, with 16 paired attempts per model and problem. The **28 familiar problems** cover modular arithmetic, sampling without replacement, quadratic roots and triangle areas in coordinates. The **28 transfer problems** cover definite integrals, spanning trees, binary error-control codes and state-dependent Markov chains. Each family contributes seven problems. “Transfer” means the target operation was absent from the 512 RL training prompts under our screening criteria. Exposure during pretraining is unknown. [Question banks and screening rules](code/math_probe56/data/) · [Evaluation protocol](code/math_probe56/README.md)

We evaluated the same **1,792 responses** in two ways. The **v4 score** counts a correct submitted number under the original stopping and extraction rules. The **derivation audit** counts a response if it contains a complete, valid solution to the original problem, even when later text retracts it or the response times out. A matching number with an error in a decisive step receives no audit credit.

| Problems and scoring rule | Successful responses · Base | Successful responses · RL | Problems solved at least once · Base | Problems solved at least once · RL |
|---|---:|---:|---:|---:|
| Familiar · v4 | 17/448 | 47/448 | 7/28 | 13/28 |
| Familiar · valid derivation | 12/448 | 60/448 | 5/28 | 14/28 |
| Transfer · v4 | 4/448 | 16/448 | 4/28 | 5/28 |
| Transfer · valid derivation | 8/448 | 24/448 | 5/28 | 6/28 |
| **All 56 · v4** | **21/896 (2.34%)** | **63/896 (7.03%)** | **11/56** | **18/56** |
| **All 56 · valid derivation** | **20/896 (2.23%)** | **84/896 (9.38%)** | **10/56** | **20/56** |

- **Why the scores differ.** On F13, two Base responses ignored the condition in a probability question. The unconditional and conditional counts happened to give the same fraction. On F03, an RL response derived the correct sum of 5,230 at 214.74 seconds, restarted the problem and timed out. Across the probe, the audit excluded 10 Base and 8 RL numerical hits with flawed reasoning. It recovered 9 Base and 29 RL valid solutions that v4 had missed. [Per-response audit](results/probe56_review/proof_audit/response_reviews.jsonl) · [Case analysis](results/probe56_review/anomalies/findings_zh.md)
- **Which methods changed.** Across the 28 familiar problems, the average probability that two identifiable attempts used different methods fell from 29.13% to 18.18%. This includes unsuccessful attempts. Only three problems had enough correct, valid, classifiable responses from both models to compare diversity among successful solutions. [Method labels and analysis](results/probe56_review/findings_zh.md)
- **Where transfer appeared.** Of the 24 valid RL transfer responses, 23 solved definite integrals and one solved a Markov-chain problem. All eight valid Base transfer responses solved integrals. Neither model produced a confirmed solution to a spanning-tree or coding problem. These results describe one training seed, four transfer families and a fixed time budget. The probe groups were not difficulty-matched, and the gold-aware AI audit has no independent human double review. [Per-problem audit](results/probe56_review/proof_audit/per_question.csv)

## Data, code and reproduction

| Resource | Files |
|---|---|
| 200-problem experiment | [Training code](code/math_l4_v1/) · [Selected adapter](models/rl_checkpoint384/) · [Raw responses](results/raw/) · [Final v4 scores](results/final/) · [Pass@k figure](figures/figure2_pass_at_k_endpoint_fit_log2.png) |
| Probe56 implementation | [Runner](probe56.sh) · [Generation, scoring and tests](code/math_probe56/) · [Familiar bank](code/math_probe56/data/familiar.jsonl) · [Transfer bank](code/math_probe56/data/transfer.jsonl) |
| Probe56 responses and scores | [Familiar Base](probe56/familiar/base/samples.jsonl) · [Familiar RL](probe56/familiar/rl/samples.jsonl) · [Transfer Base](probe56/transfer/base/samples.jsonl) · [Transfer RL](probe56/transfer/rl/samples.jsonl) · [v4 scores](probe56/analysis/scores.jsonl) · [Run logs](probe56/logs/) |
| Probe56 review and downloads | [Derivation audit](results/probe56_review/proof_audit/) · [Route labels](results/probe56_review/familiar_labels.csv) · [Offline archive and server deployment bundle](https://github.com/Xu-Yaoxin/DSAI4207-Project-The-Effects-of-RL-on-Mathematical-Reasoning-Performance-in-a-Small-Language-Model/releases/tag/probe56-v1) |
| Reports and presentations | [Two-experiment report (Chinese)](两轮数学推理实验总报告.md) · [Reference paper](docs/papers/) · [Project proposal](docs/DSAI4207_LLM_Proposal_Overleaf%284%29.pdf) · [Slides](https://www.canva.com/design/DAHbzTUbxt8/view) · [English script](presentation/output/Canva_17_Slides_Script_EN.docx) · [Chinese script](presentation/output/Canva_17_Slides_Script_ZH.docx) |

For the offline reader, download `probe56-offline.zip` from the release, extract it, and open `打开归档.html`. Each problem links its prompt, reference solution and 32 complete model responses to their scores and audit notes. The four raw response directories also contain the per-token traces under `live/`.

From the repository root, verify the saved MATH experiment, validate the Probe56 question bank and sampling plan, and recompute the audit counts from the saved labels. These commands run on CPU.

```bash
python3 -B -S maintenance/verify_project.py
bash probe56.sh plan --gpus 0
python3 results/probe56_review/proof_audit/recalculate.py --run ./probe56 --output ./results/recomputed_probe56_audit
```

For new GPU runs, use Linux x86_64, Python 3.11 and an NVIDIA GPU. Run `bash setup_environment.sh` to install the pinned dependencies and download the fixed Base revision. Run `bash train.sh` for MATH training and evaluation, or `bash probe56.sh run --gpus 0` for Probe56 inference with the published adapter. A new Probe56 run writes to `results/probe56/`. To rescore the original MATH responses, run `bash rescore_math.sh`. [Environment](docs/ENVIRONMENT.md) · [Frozen source archive](archive/README.md)

## 中文说明

本项目是 DSAI4207 的课程研究，比较 Qwen3.5-2B-Base 与同一模型经过可验证奖励强化学习（RLVR）后的数学表现。第一轮用 **200 道 MATH 留出题**衡量模型是否更容易答对。第二轮固定模型，用 **56 道新题**追查解法是否更集中，以及训练中没有直接练过的题型上能否写出完整解答。

### 第一轮 · 训练与 200 题评测

早期 GSM8K 实验中，Base 每题尝试 16 次已能覆盖 95.0% 的题目，因此正式实验改用更难的 MATH Level 4 子集，只保留无需图示、答案可写为精确有理数的题。我们使用 512 道训练题、128 道开发题和 200 道留出测试题。正式训练冻结 Base 权重，用组相对策略优化（GRPO）训练低秩适配器（LoRA），共 3 轮。开发集按预定规则选出 **checkpoint-384**，它在 512 次开发集作答中答对 309 次。[数据与训练代码](code/math_l4_v1/) · [检查点选择记录](archive/math_l4/experiment/outputs/math_l4_v1_fix1/selection.json)

两个模型在相同的提示、采样参数和 300 秒时限下，每题各答 16 次。训练奖励和开发集选点使用 v3 评分器，最终 v4 评分器对已保存的测试回答修正了答案提取。**Pass@1** 用每题全部 16 次采样估计单次成功率。**Pass@16** 衡量每题 16 次内是否至少答对一次。

| 指标 | Base | RL | 增益，百分点（配对 95% 置信区间） |
|---|---:|---:|---:|
| Pass@1 | 43.53% | 61.50% | +17.97 [15.09, 20.91] |
| Pass@4 | 69.63% | 81.93% | +12.29 [8.94, 15.70] |
| Pass@16 | 85.50%（171/200） | 94.00%（188/200） | +8.50 [4.00, 13.00] |

每个模型共生成 3,200 份回答，正确数由 **1,393 增至 1,968**。净增的 575 份中，514 份来自两个模型都曾答对的 167 道题。以一道二次方程应用题为例，Base 的 12 份正确回答用到了因式分解和求根公式，RL 的 16 份回答全部正确，也全都用了求根公式。这一观察引出了第二轮对解题路线的比较。[结果与敏感性分析](ANALYSIS.md) · [逐题统计](results/final/per_question.jsonl)

### 第二轮 · Probe56 解法与迁移测试

第二轮复用原始 Base 和第一轮选出的 checkpoint-384。**28 道熟悉题**覆盖同余、不放回抽样、二次方程的根和坐标三角形面积。**28 道迁移题**覆盖定积分、生成树、二元纠错码和状态依赖的马尔可夫链，每个题族 7 题。“迁移”按本轮 512 道强化学习训练题中是否出现过目标运算界定，预训练阶段是否接触过这些技能仍未知。每题每模型按配对种子生成 16 份回答，共 **1,792 份**。[两组题库与筛查规则](code/math_probe56/data/) · [评测协议](code/math_probe56/README.md)

**v4 数值评分**检查模型能否按原停止和提交规则交出正确数值。**完整推导核查**检查同一份回答是否曾经独立解出原题。已经完成正确推导、后来改错或超时的回答仍算解出。若数值碰巧命中而关键推理有错，推导核查不给分。

| 题组与口径 | Base 成功回答 | RL 成功回答 | Base 至少解出一次的题数 | RL 至少解出一次的题数 |
|---|---:|---:|---:|---:|
| 熟悉题 · v4 | 17/448 | 47/448 | 7/28 | 13/28 |
| 熟悉题 · 完整推导 | 12/448 | 60/448 | 5/28 | 14/28 |
| 迁移题 · v4 | 4/448 | 16/448 | 4/28 | 5/28 |
| 迁移题 · 完整推导 | 8/448 | 24/448 | 5/28 | 6/28 |
| **全部 56 题 · v4** | **21/896（2.34%）** | **63/896（7.03%）** | **11/56** | **18/56** |
| **全部 56 题 · 完整推导** | **20/896（2.23%）** | **84/896（9.38%）** | **10/56** | **20/56** |

- **两种评分为什么不同。** F13 中，Base 有两份回答忽略了条件概率的已知条件，却碰巧得到与正确计数相同的分数。F03 中，RL 在第 214.74 秒正确算出 5,230，随后重新抄题，最后超时。全量核查在 Base 和 RL 的原数值命中里分别发现 10 和 8 份推理有误，同时找回 9 和 29 份完整解出却未获分的回答。[逐答判定记录](results/probe56_review/proof_audit/response_reviews.jsonl) · [异常个案](results/probe56_review/anomalies/findings_zh.md)
- **解法是否更集中。** 在 28 道熟悉题中，同一模型随机抽两份可辨认作答、两份使用不同解法的概率，按题平均由 29.13% 降至 18.18%。这里包括错误和中止的尝试。若只看数值正确、推导成立且路线可辨认的回答，只有 3 题满足两边各有足够样本。[路线标注与分析](results/probe56_review/findings_zh.md)
- **迁移出现在哪里。** RL 的 24 份有效迁移解答中，23 份来自定积分，1 份来自马尔可夫链。Base 的 8 份全部来自定积分。两个模型在生成树和纠错码题中均未留下可确认的完整解答。实验只有一个训练种子，两组探针题的难度也未配平。推导核查由知道标准答案的 AI 完成，尚缺独立人工双评。[逐题审计表](results/probe56_review/proof_audit/per_question.csv)

### 数据、代码与复现

| 材料 | 入口 |
|---|---|
| 200 题实验 | [训练代码](code/math_l4_v1/) · [选定模型](models/rl_checkpoint384/) · [原始回答](results/raw/) · [v4 评分](results/final/) · [Pass@k 结果图](figures/figure2_pass_at_k_endpoint_fit_log2.png) |
| 56 题实验 | [推理入口](probe56.sh) · [源码与测试](code/math_probe56/) · [熟悉题库](code/math_probe56/data/familiar.jsonl) · [迁移题库](code/math_probe56/data/transfer.jsonl) |
| 原始回答与评分 | [熟悉题 Base](probe56/familiar/base/samples.jsonl) · [熟悉题 RL](probe56/familiar/rl/samples.jsonl) · [迁移题 Base](probe56/transfer/base/samples.jsonl) · [迁移题 RL](probe56/transfer/rl/samples.jsonl) · [逐答 v4 评分](probe56/analysis/scores.jsonl) · [运行日志](probe56/logs/) |
| 复核与归档 | [推导核查](results/probe56_review/proof_audit/) · [路线标注](results/probe56_review/familiar_labels.csv) · [完整离线阅读包与服务器部署包](https://github.com/Xu-Yaoxin/DSAI4207-Project-The-Effects-of-RL-on-Mathematical-Reasoning-Performance-in-a-Small-Language-Model/releases/tag/probe56-v1) |
| 报告与展示 | [两轮实验总报告](两轮数学推理实验总报告.md) · [参考论文](docs/papers/) · [项目计划书](docs/DSAI4207_LLM_Proposal_Overleaf%284%29.pdf) · [演示稿](https://www.canva.com/design/DAHbzTUbxt8/view) · [英文讲稿](presentation/output/Canva_17_Slides_Script_EN.docx) · [中文讲稿](presentation/output/Canva_17_Slides_Script_ZH.docx) |

下载并解压 Release 中的 `probe56-offline.zip`，用浏览器打开 `打开归档.html`。每道题可查看题干、参考解、32 份完整回答及各自的评分和核查依据。四组原始回答目录的 `live/` 中还保留了逐 token 轨迹。

在仓库根目录运行下列 CPU 命令，可分别核对第一轮归档、检查 Probe56 题库与采样计划，以及从保存的逐答标签复算推导核查结果。

```bash
python3 -B -S maintenance/verify_project.py
bash probe56.sh plan --gpus 0
python3 results/probe56_review/proof_audit/recalculate.py --run ./probe56 --output ./results/recomputed_probe56_audit
```

重新运行 GPU 实验需要 Linux x86_64、Python 3.11 和 NVIDIA GPU。先执行 `bash setup_environment.sh` 安装锁定版本的依赖并下载 Base。运行 `bash train.sh` 可重做 MATH 训练与评测，运行 `bash probe56.sh run --gpus 0` 可用已发布的适配器重新生成 56 题回答，输出写入 `results/probe56/`。对第一轮已保存回答重新评分可运行 `bash rescore_math.sh`。[环境配置](docs/ENVIRONMENT.md) · [冻结档案](archive/README.md)
