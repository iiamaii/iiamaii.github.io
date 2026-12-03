---
title: '[2/4] MemRSI: Learning to Improve'
description: How shared-state comparisons, token-level objectives, and operation credit shape the writer and its harness.
date: '2026-12-04'
publishedAt: '2026-12-04T07:23:32+09:00'
updatedAt: '2026-12-04T07:31:54+09:00'
topics:
- 에이전트 기억
- 강화학습
- 자기 개선
- 다중모달 학습
visibility: public
lang: en
translationKey: memrsi-learning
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

MemRSI starts by training a writer to prefer better edits among candidates that begin with the same memory. It then lets the current writer propose changes to how those edits are evaluated and trained. In the 9-billion-parameter (9B) Mem-Gallery run, the score rose from 85.62 to 88.03 across four retained revisions. **Review interpretation.** The progression is best understood as an attempt to put the learning signal on the decision that made the difference, including decisions whose value appears several sessions later. [Paper §3 and Table 7](https://arxiv.org/pdf/2611.36706v1#page=23)

This part covers §§3.2–3.3, Algorithm 1, and the relevant portions of Appendices A and E. The series also covers [the memory environment](/en/reviews/memrsi-memory/), [memory quality and failures](/en/reviews/memrsi-quality/), and [the evolution controls](/en/reviews/memrsi-evolution/).

## 3.2. Memory Policy Learning

### Learning executable writes

The memory manager $\pi_\theta$ receives session $s_t$ and the previous bank $\mathcal M_{t-1}$. It generates a transaction, an ordered group of edits. The answer agent stays frozen. In supervised fine-tuning (SFT), Gemini 3.1 Pro provides examples in the format the environment can execute. The Mem-Gallery run uses 69 audited transactions from six dialogues, holds out a seventh dialogue, and trains for three epochs. Low-Rank Adaptation (LoRA) uses rank 16 and scale 32. [Appendix A.3, p. 19](https://arxiv.org/pdf/2611.36706v1#page=19)

**Supplementary derivation.** Let $x$ denote the session and existing memory and let $a_1^*,\ldots,a_L^*$ be the teacher's transaction tokens. An autoregressive model assigns the transaction a product of conditional probabilities.

$$
\pi_\theta(a^*\mid x)
=\prod_{\ell=1}^{L}
\pi_\theta(a_\ell^*\mid x,a_{<\ell}^*).
$$

Taking a negative logarithm turns the product into a sum. Averaging over demonstrations gives the following loss, with the session and memory tokens used as context and masked from the loss.

$$
\mathcal L_{\mathrm{SFT}}(\theta)
=-\mathbb E_{(x,a^*)}
\sum_{\ell=1}^{L}
\log\pi_\theta(a_\ell^*\mid x,a_{<\ell}^*).
$$

This stage teaches the output format and demonstrated edits. The next stage measures the usefulness of the resulting memory by answering questions.

### Comparing candidates from a shared past

The reinforcement learning (RL) stage applies Group Relative Policy Optimization (GRPO) to sessions. The paper calls this variant State-Conditioned Group Relative Policy Optimization (SC-GRPO). Equation (4) draws $G$ candidates. Every candidate starts with the same session and previous memory and runs on its own copy.

$$
\begin{aligned}
a_t^{(j)}&\sim\pi_\theta(\cdot\mid s_t,\mathcal M_{t-1}),\\
\mathcal M_t^{(j)}
&=\operatorname{Execute}(\mathcal M_{t-1},a_t^{(j)})
\end{aligned}
$$

Suppose one candidate begins with the user's address already stored and another begins without it. Their scores on an address question can differ even when they make the same new edit. Fixing the preceding memory removes that source of variation from a session comparison. The original procedure uses eight rollouts per group sampled at temperature 1. It prepares prefix banks by greedy decoding and refreshes them between epochs. Memory-R2 also uses shared intermediate states for local rerollouts. Full trajectories remain useful when the target is end-to-end reward over an entire conversation. [Paper Eq. (4) and Appendix A.3](https://arxiv.org/pdf/2611.36706v1#page=7) · [Memory-R2 §3.3](https://arxiv.org/html/2605.21768v1#S3.SS3)

### From a candidate bank to a learning signal

The question set $\mathcal Q_t$ contains questions whose last supporting clue appears in session $t$. The manager does not see these questions. The frozen reader answers them after each candidate edit, and Eq. (5) combines the resulting question answering (QA) score, a format penalty, and an optional visual reward.

$$
R_j=R_{\mathrm{QA},j}-R_{\mathrm{fmt},j}
+\lambda_{\mathrm{img}}R_{\mathrm{img},j}
$$

$R_{\mathrm{img},j}$ rewards descriptions that identify the source image among similar ones, with weight $\lambda_{\mathrm{img}}$ when enabled. Appendix A.3 reports a base answer signal that weights token F1 by 0.85 and category-balanced answer quality by 0.15. F1 is the harmonic mean of precision and recall. Format and validity checks cover truncation, duplicate operations, missing end-of-sequence tokens (EOS), overly long output, invalid image references, and missing answer entities. Recovered invalid writes receive zero positive advantage. The paper leaves individual penalty coefficients and the visual weight across settings unspecified. [Paper Eq. (5) and Appendix A.3](https://arxiv.org/pdf/2611.36706v1#page=19)

The training answer model uses at most 256 output tokens with reasoning mode off. Formal evaluation uses a separate frozen protocol and a five-level judge. The immediate bank score on $\mathcal Q_t$ is a surrogate for utility after the final session, when subsequent edits may have changed what survives.

Equation (6) turns candidate rewards into advantages relative to their group.

$$
\bar R=\frac1G\sum_{j=1}^{G}R_j,
\qquad
A_j=\frac{R_j-\bar R}
{\operatorname{std}(R_{1:G})+\epsilon}.
$$

For the illustrative rewards $(0.2,0.4,0.6,0.8)$, the mean is $0.5$ and the population standard deviation is $\sqrt{0.05}$. For a negligible stabilizer $\epsilon$, this gives

$$
(A_1,A_2,A_3,A_4)
\approx(-1.342,-0.447,0.447,1.342).
$$

A candidate can earn a positive raw reward and a negative advantage. Equal rewards yield zero group comparison signal. The standard deviation convention here is for the worked example.

### Connecting advantages to token updates

MemRSI applies $A_j$ to all generated tokens in transaction $j$ under the initial harness. For token $y_{j,\ell}$ with prefix context $h_{j,\ell}$, the probability ratio compares the current policy with the rollout policy $\pi_{\mathrm{old}}$.

$$
\rho_{j,\ell}(\theta)
=\frac{\pi_\theta(y_{j,\ell}\mid h_{j,\ell})}
{\pi_{\mathrm{old}}(y_{j,\ell}\mid h_{j,\ell})}.
$$

For a candidate of length $L_j$, a representative token-level clipped objective with Kullback–Leibler (KL) regularization is

$$
\begin{aligned}
\mathcal J(\theta)
=\mathbb E\Bigg[
\frac1G\sum_{j=1}^{G}\frac1{L_j}
\sum_{\ell=1}^{L_j}
\Big\{&\min\big(
\rho_{j,\ell}A_j,\\
&\operatorname{clip}(\rho_{j,\ell},1-\varepsilon_c,1+\varepsilon_c)A_j
\big)
-\beta\mathcal K_{j,\ell}\Big\}\Bigg]
\end{aligned}
$$

For $A_j>0$, increasing the probability helps until the clipped branch caps the improvement from this term. For $A_j<0$, the corresponding cap applies when lowering the probability below the clip window. The symbol $\varepsilon_c$ denotes the clip width, and $\mathcal K_{j,\ell}$ is the penalty relative to a reference policy. The displayed objective follows the original GRPO form. MemRSI reports $\beta=0.03$ with a reference set at the beginning of each round, and gives no full specification of the weighting used by its implementation. [DeepSeekMath §4.1, Eq. (3)](https://arxiv.org/html/2402.03300v3#S4.SS1) · [MemRSI Appendix A.3](https://arxiv.org/pdf/2611.36706v1#page=19)

<details class="review-background">
<summary><span>Supplementary explanation: How an answer score can train a write policy</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

With a finite action space, positive probabilities, and a reward that has no direct dependence on $\theta$, differentiation at fixed $x$ gives

$$
\begin{aligned}
\nabla_\theta\mathbb E_{a\sim\pi_\theta}[R(a)]
&=\sum_a R(a)\nabla_\theta\pi_\theta(a\mid x)\\
&=\sum_a\pi_\theta(a\mid x)R(a)
\nabla_\theta\log\pi_\theta(a\mid x)\\
&=\mathbb E[R(a)\nabla_\theta\log\pi_\theta(a\mid x)].
\end{aligned}
$$

The log of the autoregressive probability is a sum over tokens, which gives

$$
\nabla_\theta\log\pi_\theta(a\mid x)
=\sum_\ell\nabla_\theta
\log\pi_\theta(a_\ell\mid x,a_{<\ell}).
$$

The update can therefore act on the write probabilities even when the score itself cannot be differentiated. Group standardization and clipping yield a further training surrogate. In particular, the finite group advantage need not be an unbiased estimator of the gradient above. [DeepSeekMath §4.1](https://arxiv.org/html/2402.03300v3#S4.SS1)

</div>
</details>

## 3.3. Recursive Policy–Harness Evolution

### Choosing what to revise

Let $E_0$ denote the policy trained under the initial harness $H_0$. The harness contains three parts.

$$
H=(H^{\mathrm{mem}},H^{\mathrm{sig}},H^{\mathrm{opt}}).
$$

| Component | What a revision can change | Question answered by the component |
| --- | --- | --- |
| $H^{\mathrm{mem}}$ | Memory construction and retrieval | What is stored and how is it recovered? |
| $H^{\mathrm{sig}}$ | Scored outcomes and rewards | What counts as a good outcome? |
| $H^{\mathrm{opt}}$ | Advantage assignment, regularization, and updates | Which decisions receive the feedback? |

In Eq. (7), $\mathcal U_H^{(B)}$ is the training operator for $B$ updates under $H$.

$$
\theta'=\mathcal U_H^{(B)}(\theta)
$$

At round $k$, a report $\mathcal D_k$ relates bad answers to exposed memories, their versions, writes, and original observations. The current manager uses a proposer prompt to generate $r_k$, a revision rather than the reward $R_j$. The operator $\oplus$ applies that revision. [Paper §3.3, pp. 7–8](https://arxiv.org/pdf/2611.36706v1#page=7)

$$
r_k\sim\pi_{\theta_k}(\cdot\mid\mathcal D_k,H_k),
\qquad H'_k=H_k\oplus r_k
$$

The proposer is asked for a bounded change that tests a diagnosis. Before training, the implementation checks that the revision activates on the intended operations and produces finite signals. Appendix A.4 records repairs to trace alignment and numerical or conservation checks that used coding assistance. [Appendix A.4 and Appendix E](https://arxiv.org/pdf/2611.36706v1#page=20)

### Keeping a revision after adaptation

Equation (9) measures the change in formal utility $V$ after training under the revised harness, using a fixed read path.

$$
\Delta V_k(r_k)
=V\!\left(\mathcal U_{H_k\oplus r_k}^{(B)}(\theta_k)\right)
-V(\theta_k)
$$

Writing the resulting policy as $\theta'_k$, Eq. (10) retains it with its harness only on a positive difference.

$$
(\theta_{k+1},H_{k+1})=
\begin{cases}
(\theta'_k,H'_k),&\Delta V_k(r_k)>0,\\
(\theta_k,H_k),&\text{otherwise}
\end{cases}
$$

Algorithm 1 runs diagnosis, proposal, verification, training, and validation in that order. A failed or rejected proposal leaves the parent pair available for the next round. The index $k$ counts attempts, while the subscript in $E_i$ counts accepted changes. A completed 9B attempt uses ten updates and 640 sampled rollouts, eight groups of eight per update. The learning rates were $10^{-5}$ and $2\times10^{-6}$ for the first two retained revisions and $10^{-6}$ for later searches. [Paper Algorithm 1 and Appendix A.4](https://arxiv.org/pdf/2611.36706v1#page=8)

<details class="review-background">
<summary><span>Supplementary explanation: An improving validation curve and unseen data</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

With a fixed deterministic score, retaining only positive differences makes $V(\theta_{k+1})\ge V(\theta_k)$ hold by construction. Let $V_*$ denote utility on the target distribution and $e$ the discrepancy on the development set.

$$
V(\theta)=V_*(\theta)+e(\theta)
$$

The observed gain contains both a population gain and a change in the discrepancy. Repeated selection can favor candidates whose errors happen to be favorable on the same sample. The paper reuses 426 questions from four dialogues held out from policy training as a development signal. The increase on that score and transfer to unseen settings answer separate empirical questions. [Paper Eq. (10) and Appendix A.4](https://arxiv.org/pdf/2611.36706v1#page=19)

</div>
</details>

### What changes when a single write is removed?

**Supplementary derivation.** Use $U$ for an illustrative utility with questions, search, and answering held fixed. For a transaction $a$, let $a_{-i}$ remove operation $i$. The immediate-bank deletion effect is

$$
\Delta_i^{\mathrm{local}}
=U(\operatorname{Execute}(\mathcal M_{t-1},a))
-U(\operatorname{Execute}(\mathcal M_{t-1},a_{-i})).
$$

The second accepted revision $E_2$ instead measures the difference on the final bank. In the same explanatory notation,

$$
\Delta_i^{\mathrm{final}}
=U(\mathcal M_T)-U(\mathcal M_T^{(-i)})
$$

where $\mathcal M_T^{(-i)}$ replays retained operations after omitting $i$. This is useful when a write pays off only after later sessions. Its value is conditional on that replay. Two duplicate entries may each have zero deletion effect because the other survives. Two jointly necessary entries can both receive the full observed loss when removed individually. The paper uses bounded executor replay and does not publish a complete counterfactual implementation. [Appendix A.4 and Paper §4.4](https://arxiv.org/pdf/2611.36706v1#page=20)

### Preserving the sum of the assigned advantages

In Eq. (11), $a_{1:n}$ denotes operations within one transaction and $\operatorname{Seg}_H$ groups them into spans. This differs from the earlier index $t$ over session transactions. The router $C_H$ uses replay effects $\Delta_i$ and the group's transaction advantage $A_g$ to assign span advantages.

$$
\begin{aligned}
\widetilde A_{1:n}
&=C_H\!\left(A_g,\operatorname{Seg}_H(a_{1:n}),\Delta_{1:n}\right),\\
\sum_i\widetilde A_i&=A_g.
\end{aligned}
$$

A span without replay support receives zero credit. The implementation checks activation, finite values, the support mask, and conservation. For illustration, an advantage of $0.6$ can be distributed as $(0.45,0.15,0)$ when two supported spans receive weights in a ratio of $3:1$. This illustrates the sum constraint. The actual router can have other branches and weights. [Appendix A.4, Eq. (11)](https://arxiv.org/pdf/2611.36706v1#page=20)

Let $g_i$ be the gradient of the span's log probability. Different span gradients make conservation of advantage compatible with different learning directions.

$$
\sum_i\widetilde A_i=A_g
\quad\not\Rightarrow\quad
\sum_i\widetilde A_i g_i=A_g\sum_i g_i.
$$

## Review interpretation and open questions

**Review interpretation.** Shared-state rollouts address variation from earlier writes. Deletion replay adds a signal within a transaction, and final-bank replay makes some delayed consequences visible. A stronger test would compare assignments under controlled operation interactions and validate the resulting policies outside the reused development set. The evidence in the paper is empirical, with the corresponding controls and failure cases covered in part 4.

## Sources and reading scope

- This part covers §§3.2–3.3, Algorithm 1, Eqs. (4)–(11), and relevant passages of Appendices A.3–A.4 and E of [MemRSI v1](https://arxiv.org/abs/2611.36706v1), first public on November 26, 2026 and reviewed on December 3, 2026.
- The section on token updates uses [DeepSeekMath §4.1](https://arxiv.org/html/2402.03300v3#S4.SS1) and the discussion of shared states uses [Memory-R2 §3.3](https://arxiv.org/html/2605.21768v1#S3.SS3).
- The cover is paper Figure 1 from the [authors’ project page](https://litong-liu.github.io/MemRSI/). [Original Figure 1](https://arxiv.org/pdf/2611.36706v1#page=1).
- The neural training and harness search were not independently reproduced.
