---
title: '[1/4] MemRSI: Memory and the Training Environment'
description: How source links, memory layers, and validated writes give the manager evidence for improving its training procedure.
date: '2026-12-04'
publishedAt: '2026-12-04T07:23:33+09:00'
updatedAt: '2026-12-04T07:31:55+09:00'
topics:
- 에이전트 기억
- 강화학습
- 자기 개선
- 다중모달 학습
visibility: public
lang: en
translationKey: memrsi-memory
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

MemRSI trains a memory manager and lets it propose changes to the procedure that trains it. With a separately trained 9-billion-parameter (9B) manager for each of three benchmarks and a fixed 9B answer agent, it scores 77.5 on average, 8.6 points above the strongest single controlled baseline. **Review interpretation.** The design that makes the loop possible is a memory environment that lets the manager trace an answer back to the edits and observations that shaped it. [Paper §1 and Table 1](https://arxiv.org/pdf/2611.36706v1#page=10)

This part covers §§1–3.1 and the memory and answering prompts in Appendix E. The remaining parts cover [Learning to improve](/en/reviews/memrsi-learning/), [Memory quality and failures](/en/reviews/memrsi-quality/), and [Transfer and evolution](/en/reviews/memrsi-evolution/).

## 1. Introduction

Imagine asking a personal assistant about a plant you photographed months ago. You supplied a name, corrected it later, and eventually sent a picture of the plant in a different condition. A useful assistant must recover the latest name, remember when it changed, and find the original images if you ask about them.

A transcript preserves the observations and leaves the current state implicit. A running summary makes the present easier to read, but overwriting it can lose the evidence for how the present came about. MemRSI gives a large language model (LLM) the job of editing a persistent Memory Bank. The **policy** is its rule for deciding what to write, revise, or remove. Reinforcement learning (RL) uses the quality of later answers to improve that rule.

The paper calls the surrounding procedure the **harness**. It governs how the model sees and edits memory, what outcomes are measured, and how feedback changes the policy. In recursive self-improvement (RSI), the current manager uses its own failure traces to propose a harness revision. A manager that improves under the revised procedure can then propose the next change. [Paper §1, pp. 2–3](https://arxiv.org/pdf/2611.36706v1#page=2)

[![A fixed harness updates only the policy, while MemRSI can retain a revised policy and harness together](/assets/memrsi/figure-1.webp)](/assets/memrsi/figure-1.webp)

*Figure 1. Read the two training loops from left to right. The fixed harness keeps its memory fields, reward, and rollout unit. The MemRSI loop adds diagnosis, a proposed revision, further learning, and validation before retaining a new pair. The curves illustrate the design.* [View Figure 1 in the paper (p. 1)](https://arxiv.org/pdf/2611.36706v1#page=1)

## 2. Related Work

The authors trace two lines of work. Research on agent memory has moved from preserving long histories toward organizing entries, linking them to evidence, and learning edits from downstream results. Research on self-improving agents ranges from storing reflections to searching over prompts, program designs, and the procedures that update model weights. Population based training searches over learning settings alongside model weights, while Eureka uses a language model to propose reward code and uses subsequent training to assess it. [Paper §2, pp. 3–4](https://arxiv.org/pdf/2611.36706v1#page=3)

| Approach | What changes | Connection to MemRSI |
| --- | --- | --- |
| Summaries, hierarchies, and linked memory | Stored contents and their organization | Design of the memory environment |
| Memory-R1 | The edit policy and, in a separate stage, the answer policy | Precedent for training memory edits from answer outcomes |
| Memory-R2 | Global and local rollout comparisons and a training curriculum | Precedent for holding the starting memory fixed across alternatives |
| Experience and reflection | Notes or instructions supplied to a model | Can change behavior with fixed weights |
| Harness search and reward design | Interaction, feedback, or update rules | The level at which MemRSI proposes revisions |

Memory-R1 already separates the writer from the reader, learns add, update, delete, or no-op decisions with a frozen reader, and also trains an answer policy separately. Memory-R2 is closer to the state comparison: it combines full trajectories with local rerollouts from a shared intermediate state. MemRSI starts with a shared-state comparison and subsequently asks the current writer to revise the learning procedure using traces specific to its remaining errors. [Memory-R1 §3](https://arxiv.org/html/2508.19828v1#S3) · [Memory-R2 §3.3](https://arxiv.org/html/2605.21768v1#S3.SS3)

## 3. Methodology

The paper writes the policy parameters as $\theta$ and the harness as $H$. A candidate training result carries both as $(\theta,H)$. Keeping the pair identifies which rules produced a policy and which rules will govern its next training round.

## 3.1. Stateful Multimodal Memory Environment

### Current state, history, and records

Equation (1) gives the bank after session $t$ three layers.

$$
\mathcal M_t=(\mathcal S_t,\mathcal H_t,\mathcal R_t).
$$

$\mathcal S_t$ holds the currently valid state. $\mathcal H_t$ holds dated events and their order. $\mathcal R_t$ contains individual facts, instructions, and visual observations as separately usable records. The calligraphic $\mathcal H_t$ denotes the history layer, while plain $H$ denotes the harness. [Paper Eq. (1), p. 4](https://arxiv.org/pdf/2611.36706v1#page=4)

Take a user who lived in city A and then moved to city B. The state holds the current city, the history holds the move, and a record links the relevant message to its source. A correction follows a different rule because it replaces a claim that was wrong at the time it was made. Appendix E ties these distinctions to the overview, episode, and atomic memory fields. [Appendix E, pp. 27–28](https://arxiv.org/pdf/2611.36706v1#page=27)

[![Sessions become validated transactions that update the three memory layers and produce rewards](/assets/memrsi/figure-2.webp)](/assets/memrsi/figure-2.webp)

*Figure 2. Follow an observation from the session on the left to the operations and layers in the middle. The right side separates answer quality, visual record quality, and format checks.* [View Figure 2 in the paper (p. 5)](https://arxiv.org/pdf/2611.36706v1#page=5)

### Generating and executing an edit

A session $s_t$ contains dialogue and images. Given that session and the preceding bank $\mathcal M_{t-1}$, the manager samples a transaction $a_t$. A transaction is an ordered sequence of operations. Equation (2) separates the stochastic policy from its deterministic executor.

$$
\begin{aligned}
a_t&\sim\pi_\theta(\cdot\mid s_t,\mathcal M_{t-1}),\\
\mathcal M_t&=\operatorname{Execute}(\mathcal M_{t-1},a_t).
\end{aligned}
$$

ADD, UPDATE, DELETE, and NOOP create, change, remove, or leave entries alone. The executor checks operation types, target layers, and source references before applying an edit. A valid pointer can still accompany a mistaken description, so the environment also preserves the source and measures answer quality. [Paper Eq. (2), p. 5](https://arxiv.org/pdf/2611.36706v1#page=5)

### Evaluating a writer through a frozen reader

After the final session, a frozen retriever and answer agent use the bank to answer $q$. In Eq. (3), $T$ is the number of sessions, $\tau=(a_1,\ldots,a_T)$ is a trajectory of writes, and $P_\theta$ is its probability under the writer. The objective averages over conversations, questions, and the writer's sampled decisions.

$$
\max_\theta\;
\mathbb E_{(s_{1:T},q)\sim p_{\mathrm{data}}}
\mathbb E_{\tau\sim P_\theta(\cdot\mid s_{1:T})}
\left[\operatorname{Score}(q,\mathcal M_T(\tau))\right].
$$

**Supplementary derivation.** With a fixed initial bank and deterministic execution, the chain rule for probabilities gives the trajectory distribution directly.

$$
P_\theta(\tau\mid s_{1:T})
=\prod_{t=1}^{T}
\pi_\theta(a_t\mid s_t,\mathcal M_{t-1}(a_{1:t-1})).
$$

An early edit can change every later conditioning state. This is why the quality of the final answer can be hard to assign to a particular write, a problem known as **credit assignment**. [Paper Eqs. (2)–(3), p. 5](https://arxiv.org/pdf/2611.36706v1#page=5)

### Recovering the evidence behind a summary

A bank entry can point to original dialogue turns and images. The answer prompt gives source material precedence when it conflicts with a summary. The formal read path ranks evidence with a General Multimodal Embedding (GME) model, selects ten retrieval units, and merges their source turns in chronological order without duplicates. Each unit can refer to several turns or images, so the ten-unit limit applies before expansion. Writing and answering use different retrieval embeddings. [Appendices A.2 and E](https://arxiv.org/pdf/2611.36706v1#page=19) · [GME model card](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-2B-Instruct)

The environment retains which records the answer agent saw, the operations that made those records, and earlier versions. A failure can then be followed backward. Was the evidence dropped during writing, overwritten later, missed by retrieval, or misread by the answer agent? Deterministic replay also makes it possible to remove a suspected write and re-execute the remaining operations. [Paper §3.1](https://arxiv.org/pdf/2611.36706v1#page=5)

[![Memory writing and answering above a loop of tracing, diagnosis, revision, training, and validation](/assets/memrsi/figure-3.webp)](/assets/memrsi/figure-3.webp)

*Figure 3. Panel A shows evidence flowing from the sessions to the bank and into an answer. Panel B sends the evidence and outcome back to training. Its revision step can propose changes to memory, learning signals, or optimization settings.* [View Figure 3 in the paper (p. 6)](https://arxiv.org/pdf/2611.36706v1#page=6)

## Review interpretation and open questions

**Review interpretation.** The explicit layers give later questions several routes to evidence. The operation history adds a second benefit: it lets a failed answer suggest a concrete change to training. A replay with one omitted write measures a change conditional on the retained operations, and a different policy could generate different later writes in that altered state. Part 2 works through that distinction.

## Sources and reading scope

- The review covers §§1–3.1 and the relevant portions of Appendices A.2 and E of [MemRSI v1](https://arxiv.org/abs/2611.36706v1), first public on November 26, 2026 and reviewed on December 3, 2026.
- Figures 1–3 are displayed from the [authors’ project page](https://litong-liu.github.io/MemRSI/). Each caption links to the [paper](https://arxiv.org/pdf/2611.36706v1).
- The reported neural training runs were not independently reproduced.
