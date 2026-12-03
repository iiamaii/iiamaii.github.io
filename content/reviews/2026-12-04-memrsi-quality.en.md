---
title: '[3/4] MemRSI: Memory Quality and Failures'
description: What the controlled comparisons, storage analysis, and evidence-recovery cases show about the bank.
date: '2026-12-04'
publishedAt: '2026-12-04T07:23:31+09:00'
updatedAt: '2026-12-04T07:31:53+09:00'
topics:
- 에이전트 기억
- 강화학습
- 자기 개선
- 다중모달 학습
visibility: public
lang: en
translationKey: memrsi-quality
paperTitle: 'MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution'
paperPublishedDate: '2026-11-26'
authors:
- Litong Liu
- Tianxin Wei
- Yuanchen Bei
- Sikai Cheng
- Xuying Ning
- Zihao Li
- Zhining Liu
- Jiaru Zou
- Haonan Wang
- Zhenrui Yue
- Dongqi Fu
- Jianhui Sun
- Haixu Ma
- Yao Zhang
- Qifei Wang
- Ruiyi Li
- Serena Li
- Xiangjun Fan
- Bo Peng
- Weiwei Li
- Lizhu Zhang
year: '2026'
paperUrl: https://arxiv.org/abs/2611.36706v1
thumbnail: /assets/memrsi/figure-1.webp
thumbnailAlt: Paper Figure 1 compares fixed training with recursive policy and harness updates.
topicNames:
  에이전트 기억: Agent Memory
  강화학습: Reinforcement Learning
  자기 개선: Self-Improvement
  다중모달 학습: Multimodal Learning
---

MemRSI leads the overall judge scores on the three benchmarks when each benchmark has its own trained memory manager. On Mem-Gallery, its reasoning score rises from 78.5 with the structured memory environment alone to 85.5 with the final policy. **Review interpretation.** The answer breakdown shows a trade-off: keeping more usable evidence helps retrieval and reasoning, but can also make the reader more willing to answer unsupported questions. [Paper §4.2, Tables 1 and 4](https://arxiv.org/pdf/2611.36706v1#page=10)

This part covers §§4.1–4.2 and the relevant evidence in Appendices A–D. The other parts explain [the memory environment](/en/reviews/memrsi-memory/), [the learning objective](/en/reviews/memrsi-learning/), and [the transfer and evolution controls](/en/reviews/memrsi-evolution/).

## 4. Experiments

The paper asks three research questions (RQ): how good the memory is, how well it transfers, and which changes drive recursive improvement. The first question combines an overall comparison with tests of individual components and evidence recovery.

## 4.1. Setup

### Benchmarks and scoring

Mem-Gallery tests memory for long conversations with images. MemEye emphasizes fine visual evidence and change over time. LoCoMo requires reasoning across multiple conversation sessions. The main table trains a manager separately on each benchmark. Part 4 examines a single manager trained on Mem-Gallery.

The frozen Llama-3.3 large language model (LLM) assigns a judge grade from $\{0,0.25,0.5,0.75,1\}$ by comparing the answer with the reference. If question $i$ receives $g_i$ and there are $N$ questions, the score reported on a 100-point scale is

$$
J=100\cdot\frac1N\sum_{i=1}^{N}g_i.
$$

For the grades $(1,0.75,0.5,0)$, the score is 56.25. Rounded accuracy uses a threshold of 0.5 and would be 75% on the same example. The two measures give different weights to partial answers. [Appendices A.2 and E](https://arxiv.org/pdf/2611.36706v1#page=19)

### The controlled comparison

The default system uses a Qwen3.5-9B writer and answer agent, where 9B denotes roughly nine billion parameters. Eleven baselines share the answer agent, prompt, and decoding, and use their own storage and retrieval methods. Nine have no task-specific memory training, including first in, first out (FIFO), retrieval-augmented generation (RAG), and Neural Graph Memory (NGM). Memory-R2 and MemAgent are the two trained alternatives. Two separate references, GPT-5.6 Luna and Claude Sonnet 5, use their own models to write and answer. [Paper §4.1](https://arxiv.org/pdf/2611.36706v1#page=9)

At evaluation, the writer decodes at temperature 0 with reasoning mode off, up to 229,376 input tokens and 32,768 output tokens. The reader has a 32,768-token context, medium reasoning effort, and a 4,096-token output limit. Empty or truncated answers get one retry with reasoning mode off and a 256-token limit. [Appendix A.2](https://arxiv.org/pdf/2611.36706v1#page=19)

## 4.2. Memory Quality (RQ1)

### Where the 8.6-point gain comes from

Table 1 reports scores aggregated over each benchmark's questions, including categories outside the table's breakdown. This excerpt preserves every overall comparison.

| Method | Mem-Gallery | MemEye | LoCoMo |
| --- | ---: | ---: | ---: |
| **Separate model references** | | | |
| GPT-5.6 Luna | 85.2 | 64.6 | 70.0 |
| Claude Sonnet 5 | 85.2 | 57.2 | 73.2 |
| **Memory baselines without training** | | | |
| Full Memory (Text) | 38.7 | 23.7 | 38.9 |
| FIFO | 24.7 | 26.1 | 25.6 |
| RAG | 56.3 | 32.9 | 60.2 |
| Generative Agents | 33.7 | 27.2 | 33.2 |
| MemGPT | 53.0 | 27.2 | 59.8 |
| Full Memory (Multimodal) | 33.5 | 32.4 | 32.3 |
| NGM | 83.3 | 62.6 | 53.3 |
| AUGUSTUS | 67.4 | 55.9 | 51.0 |
| UniversalRAG | 83.3 | 63.4 | 60.0 |
| **Trained memory managers** | | | |
| Memory-R2 | 74.0 | 67.0 | 55.8 |
| MemAgent | 40.3 | 33.6 | 38.6 |
| **MemRSI stages** | | | |
| Env, structured environment | 83.8 | 64.6 | 68.8 |
| Warmup, supervised fine-tuning | 83.2 | 68.1 | 71.3 |
| MemRSI, final trained policy | **88.0** | **70.6** | **74.0** |

*Overall judge scores from Table 1, higher is better. Env uses the designed memory environment with no additional policy training. [Paper Table 1, p. 10](https://arxiv.org/pdf/2611.36706v1#page=10)*

Giving each benchmark equal weight yields

$$
\bar J_{\mathrm{MemRSI}}
=\frac{88.0+70.6+74.0}{3}\approx77.53,
$$

and

$$
\bar J_{\mathrm{UniversalRAG}}
=\frac{83.3+63.4+60.0}{3}=68.90.
$$

The difference is about 8.63 points. UniversalRAG is the single controlled baseline with the highest three-benchmark average. On MemEye alone, Memory-R2 is stronger than UniversalRAG and trails MemRSI by 3.6 points. On LoCoMo, most of the gap over UniversalRAG is already present in Env at 68.8 versus 60.0. On Mem-Gallery, training contributes more, particularly in reasoning at 78.5 to 85.5.

### When sparse memory helps

FIFO scores 3.4 on direct LoCoMo questions and 84.5 on the open and robustness category, which includes questions the dialogue cannot support. On Mem-Gallery it scores 3.7 on reasoning and 70.9 on management. With little evidence to work from, a reader often refuses, and this can be the correct response.

| Mem-Gallery category | Env | Warmup | Final policy |
| --- | ---: | ---: | ---: |
| Factual retrieval | 81.5 | 83.7 | 84.2 |
| Visual-centric search | 78.4 | 84.2 | 90.3 |
| Test-time learning | 90.8 | 88.1 | 90.5 |
| Temporal reasoning | 83.3 | 100.0 | 100.0 |
| Visual-centric reasoning | 80.3 | 70.2 | 82.7 |
| Multi-entity reasoning | 73.6 | 77.7 | 82.4 |
| Knowledge resolution | 84.7 | 69.4 | 83.3 |
| Conflict detection | 100.0 | 100.0 | 100.0 |
| Answer refusal | 90.5 | 84.5 | 86.9 |

*Paper Table 4 reports the category scores without category-level sample sizes in the table. [Table 4, p. 20](https://arxiv.org/pdf/2611.36706v1#page=20)*

Answer refusal fell by 3.6 points and knowledge resolution fell from 84.7 to 83.3. **Review interpretation.** Evidence availability and the reader's threshold for answering both matter. Evaluating answerable and unanswerable questions together exposes a cost that the overall score obscures.

### The contribution of each training stage

An ablation replaces one of the main choices with a simpler alternative. The rows below test the environment, policy learning, and the post-training search. Supervised fine-tuning (SFT) teaches transactions. Group Relative Policy Optimization (GRPO) and its State-Conditioned Group Relative Policy Optimization variant (SC-GRPO) learn from outcomes.

| Comparison | Configuration | Judge score |
| --- | --- | ---: |
| Environment | Free-form memory | 78.20 |
| Environment | Layers, validated operations, and source links | 83.80 |
| Policy learning | SFT | 83.22 |
| Policy learning | Standard GRPO | 81.65 |
| Policy learning | SC-GRPO, $E_0$ | 85.62 |
| Further training | Matched continuation under the initial harness | 84.36 |
| Further training | Retraining with the best evolved harness fixed | 86.33 |
| Further training | Recursive evolution, $E_4$ | **88.03** |

*Mem-Gallery ablations from [Paper Table 2, p. 10](https://arxiv.org/pdf/2611.36706v1#page=10).*

The structured environment adds 5.60 points over free-form notes. SC-GRPO adds 2.40 points over SFT and 3.97 over standard GRPO. Warmup by itself scores 0.58 below Env. The formal usefulness of a write can fall while training teaches its format.

### Write quality and source links

[![Output completeness, duplicate-free transactions, and source rounds linked per record](/assets/memrsi/figure-8.webp)](/assets/memrsi/figure-8.webp)

*Figure 8. Panel (a) pools 359 session transactions. Complete outputs rise from 95.8% to 98.1%, and duplicate-free outputs rise from 92.8% to 94.4%. Panel (b) shows 60%, 24%, and 136% more source rounds per record on Mem-Gallery, MemEye, and LoCoMo. The writer was trained on Mem-Gallery.* [View Figure 8 in the paper (p. 20)](https://arxiv.org/pdf/2611.36706v1#page=20)

The extra source links and better answers occur together. The structure-search failures in part 4 show why the number of links alone makes a poor goal. [Appendix B.1](https://arxiv.org/pdf/2611.36706v1#page=20)

### Evidence age and storage size

[![Judge scores by evidence age and token reduction relative to UniversalRAG](/assets/memrsi/figure-9.webp)](/assets/memrsi/figure-9.webp)

*Figure 9. Panels (a)–(c) show question-group means and standard errors by age of the last supporting clue. Panel (d) reports median per-history token reduction, with counts of smaller banks in parentheses. Panel (e) sets UniversalRAG's score to 100%. The bins group different questions after inference.* [View Figure 9 in the paper (p. 21)](https://arxiv.org/pdf/2611.36706v1#page=21)

For history $h$, the relative token reduction can be written as

$$
d_h=100\left(1-
\frac{\operatorname{Tok}(\mathcal M_h^{\mathrm{MemRSI}})}
{\operatorname{Tok}(\mathcal M_h^{\mathrm{UniversalRAG}})}\right).
$$

The bank is smaller in 12 of 14 histories, with a median reduction of 48.4%. The dataset medians are 63.1% on Mem-Gallery and 51.7% on LoCoMo. The MemEye median is −6.4%, and two of its four banks are smaller. Its relative judge score is still about 110% of UniversalRAG's. The age plot includes a dip for the learned policy in the middle LoCoMo bin. It groups different questions and cannot measure how a fixed answer declines over time. Storage token counts quantify bank size, while training and inference costs require different measurements. [Appendix B.1, p. 21](https://arxiv.org/pdf/2611.36706v1#page=21)

## C. Case Studies

### A screen name recovers the missing evidence

[![A blood glucose dashboard comparison requires recovering two screens from different sessions](/assets/memrsi/figure-12.webp)](/assets/memrsi/figure-12.webp)

*Figure 12. The upper example shows three screens from session 6 and a follow-up five sessions later. The lower rows show the write, the retrieved evidence, and the answer. The initial policy $E_0$ fails on all four permutations of the options. The evolved policy succeeds on all four.* [View Figure 12 in the paper (p. 24)](https://arxiv.org/pdf/2611.36706v1#page=24)

With the same environment, retriever, and reader, $E_0$ describes the relevant screenshot generically. The evolved writer preserves its name, allowing the question and its options to bring back both screens. This MemEye example comes from outside the writer's training source. [Appendix C, pp. 23–24](https://arxiv.org/pdf/2611.36706v1#page=23)

### A visual record preserves the program itself

[![Visual links recover the four plotting programs needed to identify a missing logarithmic plot](/assets/memrsi/figure-13.webp)](/assets/memrsi/figure-13.webp)

*Figure 13. Four program images and only three of their plots were shared. The question shows the unseen logarithmic plot. The initial policy recovers the three plots and zero programs. The evolved policy recovers all four programs.* [View Figure 13 in the paper (p. 25)](https://arxiv.org/pdf/2611.36706v1#page=25)

The initial policy stored the programs as text facts with no associated image. Its reader picked an exponential plot. Attaching the code images as evidence lets the evolved system recover the logarithmic program. [Appendix C, p. 25](https://arxiv.org/pdf/2611.36706v1#page=25)

### A separate record for each photo

[![Per-photo records improve questions about counts, matching descriptions, and identifying birds](/assets/memrsi/figure-14.webp)](/assets/memrsi/figure-14.webp)

*Figure 14. One session contains 17 photos. The figure shows the notes and the resulting answers about photo counts, described images, and species. On the 21 questions, scores at or above 0.5 rise from 15 to 21.* [View Figure 14 in the paper (p. 26)](https://arxiv.org/pdf/2611.36706v1#page=26)

One summary preserves the kinds of flowers and birds but drops details needed to recover and count individual photos. Records for each photo preserve those details. The six failed prompts in the initial policy include variants that show previously unseen photos of a species, so the six prompts cover fewer than six distinct question types. [Appendix C, p. 26](https://arxiv.org/pdf/2611.36706v1#page=26)

## D. Error Analysis

[![Errors below the judge threshold split by missing evidence, visual choices, temporal reasoning, and other causes](/assets/memrsi/figure-15.webp)](/assets/memrsi/figure-15.webp)

*Figure 15. One category is assigned to each answer below 0.5. Error counts fall from 46 to 31 on Mem-Gallery, 353 to 298 on MemEye, and 277 to 227 on LoCoMo. A missing clue in the retrieved provenance means the annotated turn was not recovered. A missing clue annotation means the question has no such label.* [View Figure 15 in the paper (p. 27)](https://arxiv.org/pdf/2611.36706v1#page=27)

The Mem-Gallery decline of 15 errors is about 32.6% relative to Env under this threshold. Warmup increases its errors from 46 to 50 before the final policy lowers them. MemEye still has visual selection and counting errors, and LoCoMo has errors on timing and inference. Both can occur with relevant evidence available. [Appendix D, p. 27](https://arxiv.org/pdf/2611.36706v1#page=27)

## Review interpretation and open questions

**Review interpretation.** The cases show how preserving a name, image, or individual observation can change the evidence recovered later. They do not isolate a particular revision as the sole cause. The overall controlled comparison fixes the answer agent but permits different memory construction and retrieval, so it measures a whole memory system. The paper excludes MemBuilder and Memory-T1 because complete public weights were unavailable. The 426 Mem-Gallery questions come from four held-out dialogues reused for selection. Transfer to MemEye and LoCoMo uses 1,030 and 1,174 questions respectively. The main table does not give variation across training seeds, and the error bars in Figure 9 concern question groups. [Appendix A.4 and Table 5](https://arxiv.org/pdf/2611.36706v1#page=22)

## Sources and reading scope

- This part covers §§4.1–4.2, Tables 1, 2, and 4, and relevant portions of Appendices A–D of [MemRSI v1](https://arxiv.org/abs/2611.36706v1), first public on November 26, 2026 and reviewed on December 3, 2026.
- Body figures are attributed excerpts from Liu et al., MemRSI v1, sized for display as WebP. Links beside the captions open the corresponding pages in the paper.
- The arithmetic uses reported scores. The training and judge runs were not independently reproduced.
