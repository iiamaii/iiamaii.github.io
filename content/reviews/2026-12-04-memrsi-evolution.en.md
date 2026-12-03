---
title: '[4/4] MemRSI: Transfer and Evolution'
description: How the learned writer transfers and what the controls establish about recursive revisions.
date: '2026-12-04'
publishedAt: '2026-12-04T07:23:30+09:00'
updatedAt: '2026-12-04T07:31:52+09:00'
topics:
- 에이전트 기억
- 강화학습
- 자기 개선
- 다중모달 학습
visibility: public
lang: en
translationKey: memrsi-evolution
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

A single MemRSI writer trained on Mem-Gallery improves over the untrained writer in all seven unseen evaluation settings. The revisions after initial policy training add gains on five of the seven, while LongMemEval falls by 2.6 points. **Review interpretation.** The evidence favors adapting feedback to the current writer, with a measurable trade-off between the gains on the source benchmark and those that carry to a new setting. [Paper Tables 3 and 6](https://arxiv.org/pdf/2611.36706v1#page=22)

This part covers §§4.3–4.4, §5, and Appendices B.2–B.3. Earlier parts cover [the memory environment](/en/reviews/memrsi-memory/), [the learning procedure](/en/reviews/memrsi-learning/), and [the main comparisons and failure cases](/en/reviews/memrsi-quality/).

## 4.3. Generalization

The second research question (RQ2) tests a trained writer on new data and tests whether its bank remains useful when a different model reads it.

### Transfer from a single training benchmark

The 9-billion-parameter (9B) manager is trained and selected on Mem-Gallery and then applied without training or checkpoint selection on the targets. Env uses the same memory environment with an untrained writer. UniversalRAG is a retrieval-augmented generation (RAG) comparison, and Neural Graph Memory (NGM) is the other retrieval baseline.

PersonaMem uses normalized exact match (EM) for multiple-choice questions (MCQ). Every other row uses the mean score from the frozen judge, on a 100-point scale.

| Setting | Env | Final policy | UniversalRAG | NGM |
| --- | ---: | ---: | ---: | ---: |
| Mem-Gallery, training source | 83.8 | **88.0** | 83.3 | 83.3 |
| MemEye | 64.6 | **69.7** | 63.4 | 62.6 |
| LoCoMo | 68.8 | **71.9** | 60.0 | 53.3 |
| MemLens | 52.7 | **63.1** | 59.4 | 57.4 |
| LongMemEval | 76.8 | **81.6** | 72.4 | 63.8 |
| LongMemEval-v2 Web | 52.4 | **53.9** | 26.8 | 22.0 |
| LongMemEval-v2 Enterprise | 41.4 | **52.7** | 27.8 | 19.3 |
| PersonaMem | 61.6 | **72.7** | **72.7** | 72.5 |

*Table 3. The two leading PersonaMem entries tie. [Paper Table 3, p. 11](https://arxiv.org/pdf/2611.36706v1#page=11)*

[![Point differences against Env on the training source and seven unseen settings](/assets/memrsi/figure-10.webp)](/assets/memrsi/figure-10.webp)

*Figure 10. Blue marks the source and green marks the unseen settings. Enterprise gains 11.3 judge points, MemLens 10.4 judge points, and PersonaMem 11.1 points of exact match.* [View Figure 10 in the paper (p. 21)](https://arxiv.org/pdf/2611.36706v1#page=21)

MemEye and LoCoMo score 69.7 and 71.9 in transfer, compared with 70.6 and 74.0 with separate training in Table 1. Web and Enterprise histories differ most from everyday conversations. The final policy averages 53.3 across them. The 24.0-point average quoted for the retrieval baselines pools both methods and both settings.

$$
\frac{26.8+27.8+22.0+19.3}{4}=23.975\approx24.0.
$$

UniversalRAG alone averages 27.3. The MemLens experiment uses the pinned agent subset of 195 questions, 2,613 sessions, and 2,494 images. The LongMemEval result uses 500 cleaned questions. [Paper §4.3 and Appendix A.1](https://arxiv.org/pdf/2611.36706v1#page=19)

### Changing the manager and changing the reader

[![Gains from training 4B, 9B, and 27B memory managers on two benchmarks](/assets/memrsi/figure-4.webp)](/assets/memrsi/figure-4.webp)

*Figure 4. Grey bars use the environment with an untrained manager. Blue bars use a manager trained for that benchmark. The 4B, 9B, and 27B gains are 23.9, 4.2, and 1.1 on Mem-Gallery and 20.2, 6.0, and 3.8 on MemEye. The Qwen3.5-9B answer agent is fixed.* [View Figure 4 in the paper (p. 11)](https://arxiv.org/pdf/2611.36706v1#page=11)

The writers are Gemma4-4B, Qwen3.5-9B, and Qwen3.8-27B, with approximately four, nine, and twenty-seven billion parameters respectively. Each model receives its own training. The smallest model has the lowest starting scores and the largest observed gains. [Paper Figure 4](https://arxiv.org/pdf/2611.36706v1#page=11)

[![Four answer models score higher with the evolved manager’s memory bank](/assets/memrsi/figure-5.webp)](/assets/memrsi/figure-5.webp)

*Figure 5. The open dot is the Env bank and the filled dot is the bank written by the evolved 9B manager. On Mem-Gallery the gains are 4.2, 4.8, 6.3, and 3.8 points for Qwen 9B, Qwen 27B, GPT-5.6 Luna, and Claude Sonnet 5.* [View Figure 5 in the paper (p. 11)](https://arxiv.org/pdf/2611.36706v1#page=11)

The second experiment shares the same memory bank across four readers. Improvements with all four show that the bank is useful across these readers. The separate GPT and Claude reference rows in Table 1 also let these models write their own memories. [Paper Figure 5](https://arxiv.org/pdf/2611.36706v1#page=11)

### Isolating the value of source pixels

[![Judge gains from making source images available while keeping memory text and retrieval fixed](/assets/memrsi/figure-11.webp)](/assets/memrsi/figure-11.webp)

*Figure 11. With source pixels available, judge scores rise by 0.7 on Mem-Gallery, 32.6 on MemEye, and 0.2 on LoCoMo. On MemEye, rounded accuracy rises by 33.4 points, token F1 by 22.2, and exact match by 28.1.* [View Figure 11 in the paper (p. 22)](https://arxiv.org/pdf/2611.36706v1#page=22)

Rounded accuracy counts grades at or above 0.5. Token F1 is the harmonic mean of answer-token precision and recall. The intervention changes access to the source pixels and holds memory text, captions, and ranking fixed. MemEye's response to the intervention identifies the importance of fine visual detail under that read protocol. [Appendix B.2, p. 22](https://arxiv.org/pdf/2611.36706v1#page=22)

## 4.4. Recursive Policy–Harness Evolution

The third research question (RQ3) starts with $E_0$, the policy trained using State-Conditioned Group Relative Policy Optimization (SC-GRPO). The harness includes the memory environment $H^{\mathrm{mem}}$, signals $H^{\mathrm{sig}}$, and optimization $H^{\mathrm{opt}}$. In recursive self-improvement (RSI), the manager proposes a change, continues training, and retains the policy and harness together if they improve under a fixed formal evaluation.

[![Evolution trajectories and control runs for 9B and 27B memory managers](/assets/memrsi/figure-6.webp)](/assets/memrsi/figure-6.webp)

*Figure 6. Panels (a) and (c) compare 9B and 27B managers under two readers. Panel (b) shows the 9B controls. Panel (d) compares revision sources for the 27B manager. Red dashed lines are matched continuation runs on the initial harness. The flat tail of the 27B run is the retained $E_2$ policy.* [View Figure 6 in the paper (p. 12)](https://arxiv.org/pdf/2611.36706v1#page=12)

The 9B scores on the retained path are 85.62, 85.92, 86.97, 87.21, and 88.03. The largest step is the 1.05-point gain at $E_2$. A stronger answer model can use more of the improved bank. The final 27B manager's memory reaches 89.8 when a 27B reader answers. [Paper Figure 6 and Table 7](https://arxiv.org/pdf/2611.36706v1#page=12)

### Controls for further training

Matched continuation starts at $E_0$ and performs the same number of updates on the initial harness. In Table 2 it scores 84.36, below $E_0$ at 85.62 and the evolved 88.03. A second control starts from the supervised fine-tuning (SFT) checkpoint and uses the best evolved harness as a fixed recipe. Table 2 reports 86.33, 1.70 points behind the evolved run. Figure 6(b) shows unstable results for the fixed recipe at different update budgets. The paper does not identify which plotted checkpoint supplied the single summary value. [Paper Table 2 and Figure 6(b)](https://arxiv.org/pdf/2611.36706v1#page=12)

The first control matches the updates on the retained path. The actual search also trains and evaluates rejected candidates. Its total cost therefore answers a different question from the control's retained-path comparison. [Appendix A.4](https://arxiv.org/pdf/2611.36706v1#page=19)

### The revisions retained by the 9B manager

[![Four accepted revisions improve feedback while two memory-harness searches lose points](/assets/memrsi/figure-7.webp)](/assets/memrsi/figure-7.webp)

*Figure 7. Panel (a) shows parent-relative gains of 0.30, 1.05, 0.24, and 0.82 points. These revisions change the signal or its use. Panel (b) reports drops of 4.58 and 1.00 points after revisions to memory construction and reward-time retrieval.* [View Figure 7 in the paper (p. 13)](https://arxiv.org/pdf/2611.36706v1#page=13)

1. $E_1$ estimates operation-level effects by replaying with one operation removed.
2. $E_2$ measures the effect on the final bank, where delayed consequences can appear.
3. $E_3$ groups credit around operations that change state.
4. $E_4$ restricts variance control to the operations with measured credit support.

Part 2 derives the immediate and final-bank comparisons and the credit conservation condition. The paper describes the revisions and reports scores, leaving some implementation branches and coefficients unspecified. [Paper §4.4 and Appendix A.4](https://arxiv.org/pdf/2611.36706v1#page=20)

### The search record

Table 7 reports the following attempts. $E_i$ indexes accepted policies. $A_i$ indexes rejected or incomplete attempts. Every difference uses the parent listed in the row.

| Attempt | Parent | Change | Judge score | Parent-relative change |
| --- | --- | --- | ---: | ---: |
| $E_0$ | — | SC-GRPO starting point | 85.62 | — |
| $A_1$ | $E_0$ | Provenance-filtered action deletion with group centering | Unmeasured | Stopped at 2 of 10 updates |
| $E_1$ | $E_0$ | Leave-one-action-out replay and action credit | 85.92 | +0.30 |
| $A_2$ | $E_0$ | Independent fixed 5-turn chunks | 84.15 | −1.47 |
| $A_3$ | $E_1$ | Stateful fixed 5-turn chunks | 84.86 | −1.06 |
| $E_2$ | $E_1$ | Measure action contributions on the final bank | 86.97 | +1.05 |
| $A_4$ | $E_2$ | Select replay counterfactuals by operation type | 85.33 | −1.64 |
| $E_3$ | $E_2$ | Group credit around state-changing operations | 87.21 | +0.24 |
| $A_5$ | $E_3$ | Weight segment credit by action density | 83.57 | −3.64 |
| $A_6$ | $E_3$ | Shrink credit by confidence | 86.74 | −0.47 |
| $E_4$ | $E_3$ | Limit variance control to supported actions | **88.03** | +0.82 |
| $A_7$ | $E_4$ | Route credit by question-level sign and coherence | 85.09 | −2.94 |
| $A_8$ | $E_4$ | Estimate joint action contributions | Unmeasured | Inactive before first update |
| $A_9$ | $E_4$ | Score ordered-prefix deletions | 85.74 | −2.29 |
| $A_{10}$ | $E_4$ | Route credit by trunk and branch of state transitions | 87.21 | −0.82 |

*The 9B budget ended after ten rejections and four acceptances. The two memory-side searches below are reported separately in Figure 7(b). [Paper Table 7, p. 23](https://arxiv.org/pdf/2611.36706v1#page=23)*

The Memory Build variant expands provenance coverage, changes the states seen by the trained writer, and adds redundant records. It loses about 4.6 points. The Memory Read variant changes retrieval for training reward calls and improves those rewards, while the unchanged formal read path records a 1.0-point loss. This is a concrete case in which improving a training measure and improving the bank come apart. [Paper §4.4 and Appendix B.3](https://arxiv.org/pdf/2611.36706v1#page=13)

For the 27B manager, the paper compares using its own proposals, transferring the 9B recipe, and using proposals produced by GPT. Both alternatives improve on $E_0$. The 27B manager's own proposals give the highest endpoint in this comparison. [Paper Figure 6(d)](https://arxiv.org/pdf/2611.36706v1#page=12)

### How much of the gain transfers after the revisions?

| Setting | Env | SC-GRPO | Evolved policy | Gain from evolution |
| --- | ---: | ---: | ---: | ---: |
| Mem-Gallery | 83.8 | 85.6 | 88.0 | +2.4 |
| MemEye | 64.6 | 66.5 | 69.7 | +3.2 |
| MemLens | 52.7 | 62.4 | 63.1 | +0.7 |
| LongMemEval-v2 Web | 52.4 | 50.1 | 53.9 | +3.8 |
| LongMemEval-v2 Enterprise | 41.4 | 51.0 | 52.7 | +1.7 |
| PersonaMem, exact match | 61.6 | 70.5 | 72.7 | +2.2 |
| LoCoMo | 68.8 | **72.0** | 71.9 | −0.1 |
| LongMemEval | 76.8 | **84.2** | 81.6 | −2.6 |

*Table 6. The seven targets are outside proposal and selection. [Paper Table 6, p. 22](https://arxiv.org/pdf/2611.36706v1#page=22)*

The final policy gains over Env on every target and the evolution step adds gains on five. The largest evolution gains occur on MemEye and the Web setting, which retains browser screenshots. The two drops occur on more text-centered conversational settings. The pattern is consistent with the multimodal training source.

| Policy | Mem-Gallery | MemEye | LoCoMo |
| --- | ---: | ---: | ---: |
| SC-GRPO | 85.62 | 66.53 | **71.98** |
| Retained $E_4$ | **88.03** | 69.73 | 71.87 |
| Rejected $A_9$ | 85.74 | 68.59 | 71.59 |
| Rejected $A_{10}$ | 87.21 | **70.70** | 71.12 |

*Table 5. Both rejected candidates start at $E_4$. Selection takes place on Mem-Gallery. [Paper Table 5, p. 22](https://arxiv.org/pdf/2611.36706v1#page=22)*

$A_{10}$ falls short on the selection benchmark and leads $E_4$ by 0.97 points on MemEye. This rank reversal directly illustrates the cost of selecting a single policy with a single source benchmark.

## 5. Conclusion and Limitations

The authors combine source-linked state, training on answer outcomes, and joint policy and harness evolution. Their recursive search focuses on 9B and 27B managers with Mem-Gallery as the main source. The accepted revisions affect feedback and updates. Extending the approach to embodied or multi-agent memory remains future work. [Paper §5, p. 13](https://arxiv.org/pdf/2611.36706v1#page=13)

## Review interpretation and open questions

**Review interpretation.** The matched continuation and fixed-recipe controls support the claim that feedback changes can have value at particular learning stages. Reusing 426 development questions limits what a rising retained path can say about new data. End-to-end search cost also remains open because wall-clock and compute totals for candidate training, reruns, answers, and judge calls are not quantified in comparable terms.

Two experiments would sharpen these conclusions. Selecting revisions on distinct conversational, visual, and enterprise question groups would measure sensitivity to the selection distribution. Allowing writers to adapt after a memory-schema change would test whether the construction variant failed because of the transition or because the added contents directly harmed the bank.

## Sources and reading scope

- This part covers §§4.3–4.4 and §5, Tables 3 and 5–7, Appendices B.2–B.3, and the relevant parts of Appendix A of [MemRSI v1](https://arxiv.org/abs/2611.36706v1), first public on November 26, 2026 and reviewed on December 3, 2026.
- Body figures are attributed excerpts from Liu et al., MemRSI v1, sized for display as WebP. Links beside the captions open the corresponding pages in the paper.
- The training, search, and judge runs were not independently reproduced.
