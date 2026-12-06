---
title: "[2/3] ViewNeXt: Camera Control, Frame by Frame"
description: "A one-camera intervention reveals cross-talk in compressed video and motivates camera registers and far substitution."
date: "2026-12-06"
publishedAt: "2026-12-06T11:04:45+09:00"
updatedAt: "2026-12-06T11:04:45+09:00"
topics: ["생성 모델", "컴퓨터 비전"]
visibility: "public"
lang: "en"
translationKey: "viewnext-frames"
paperTitle: "Diffusion-Based View Synthesis Revisited"
paperPublishedDate: "2026-12-03"
authors: ["Jian Zhang", "Bangya Liu", "Nuo Chen", "Hao Wang", "Sisong Bei", "Xinyu Gong", "Gordon Wetzstein", "Yipeng Wang", "Zhiwen Fan"]
year: 2026
paperUrl: "https://arxiv.org/pdf/2612.06207v1"
thumbnail: "/assets/viewnext/figure-1.webp"
thumbnailAlt: "Paper Figure 1, with input views and generated paths through a street, a kitchen, and a garden"
topicNames: {"생성 모델": "Generative Models", "컴퓨터 비전": "Computer Vision"}
---

If you turn one camera inside a four-frame latent, which output frame turns with it? In ViewNeXt's controlled $256^2$ experiment, the mean own-camera response of the first three frames rises from 0.17 to 1.09 when the authors combine frame-specific tokens with a targeted training intervention. The mean magnitude of spillover falls from 0.13 to 0.03. **Review interpretation.** Changing just one requested camera exposes a failure that can hide in an otherwise smooth video. [Paper Table 5](https://arxiv.org/pdf/2612.06207v1#page=10)

[Part 1](/en/reviews/viewnext-priors/) explains the camera attention. [Part 3](/en/reviews/viewnext-results/) compares the final models and the component-level ablations.

## 3. Method

### 3.2 Trajectory Control in Compressed Latents

The variational autoencoder (VAE) in MiniMax-H3 (H3) packs four successive frames into one temporal position. In the direct extension, each camera gets its own group of eight attention heads. The 32 heads collectively give every token in that position access to all four cameras. The authors train this comparison model for 5,000 steps at $256^2$ with batch size 256. [Paper §3.2](https://arxiv.org/pdf/2612.06207v1#page=6)

**An intervention on one camera.** Keeping the inputs and noise fixed, the authors yaw the camera of frame $a$ by $+3^\circ$ and $-3^\circ$ in separate generations. They measure the horizontal optical flow in output frame $b$. To write out the procedure, let $D(A,B)$ be the median horizontal displacement between images, $I_b^0$ the unperturbed output, and $I_b^{a,+}$ and $I_b^{a,-}$ the two intervened outputs. The projective image warps, or homographies, $H_b^\pm$ are what frame $b$ would undergo if its own camera rotated by the given angles. [Paper §3.2](https://arxiv.org/pdf/2612.06207v1#page=6) · [Dense Inverse Search](https://arxiv.org/abs/1603.03590)

$$
\begin{aligned}
\Delta_{ab}
 &=D(I_b^0,I_b^{a,+})-D(I_b^0,I_b^{a,-}),\\
\Delta_b^{\mathrm{exact}}
 &=D(I_b^0,H_b^+I_b^0)-D(I_b^0,H_b^-I_b^0),\\
\rho_{ab}&=\frac{\Delta_{ab}}{\Delta_b^{\mathrm{exact}}}.
\end{aligned}
$$

For example, a 10-pixel change relative to a 20-pixel exact change gives a response of 0.5. The diagonal $\rho_{aa}$ measures a frame's response to its own camera. Off-diagonal entries capture cross-talk, summarized in the table by their mean absolute magnitude. The ideal matrix has ones on the diagonal and zeros elsewhere. Dense Inverse Search estimates the image displacement. [Paper §3.2 and Table 1](https://arxiv.org/pdf/2612.06207v1#page=7)

<details class="review-background">
<summary><span>Supplementary explanation: why a pure rotation gives a depth-independent warp</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

**Supplementary derivation.** Hold the camera center and intrinsics $K$ fixed. A point at depth $Z$ on the ray through pixel $\tilde u$ has camera coordinates $ZK^{-1}\tilde u$. After a relative rotation $\Delta R$, it reprojects to $ZK\Delta RK^{-1}\tilde u$. Homogeneous coordinates discard the common scale $Z$.

$$
\tilde u'\sim\underbrace{K\Delta R K^{-1}}_{H}\tilde u .
$$

This relationship supplies the reference displacement. Translating the camera introduces a depth-dependent displacement, so the derivation applies to pure rotation. [Paper's rotation probe](https://arxiv.org/pdf/2612.06207v1#page=6) · [Camera models and relative projection](https://arxiv.org/abs/2507.10496)

</div>
</details>

[![Two response matrices showing which output frames move when one camera or real frame is rotated](/assets/viewnext/figure-5.webp)](/assets/viewnext/figure-5.webp)

Figure 5. The image example at the top uses $10^\circ$. The matrices use $\pm3^\circ$. Rows identify the intervention frame and columns the measured output frame. Warping a real frame before encoding and decoding through the VAE gives diagonal responses 0.98–1.02 across five Deep Learning 3D Vision (DL3DV) clips. Changing only the camera condition in the direct extension yields 0.00 for the first frame and 0.81 for the last across ten DL3DV scenes. Turning camera three, for example, moves the second result with response 0.42. [Paper Figure 5](https://arxiv.org/pdf/2612.06207v1#page=6)

Table 1 adds Stable Virtual Camera (SEVA), SANA-WorldModel (SANA-WM), Cosmos 3, Uni3C, RoGe, and the Visual Geometry Grounded Transformer-based VGGT-Diff. Each block of the paper's table uses a different scene set, and “middle” refers to the middle positions for the relevant compression. “All” refers to turning all the cameras together. [Paper Table 1](https://arxiv.org/pdf/2612.06207v1#page=7)

| Model (frames per latent) | First | Middle | Last | All | Cross-talk ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| H3 autoencoder (4) | 1.02 | 1.00 | 1.00 | — | 0.00 |
| Direct extension (4) | 0.00 | 0.26 | 0.81 | 0.80 | 0.13 |
| SEVA (1) | 0.96 | 0.95 | 0.96 | 0.94 | 0.00 |
| SANA-WM (8) | 0.00 | 0.00 | 0.39 | 0.28 | 0.03 |
| Cosmos 3 (4) | 0.03 | 0.04 | 0.03 | 0.29 | 0.02 |
| Uni3C (4) | 0.03 | 0.42 | 0.19 | 0.45 | 0.01 |
| RoGe (4) | 0.96 | 0.97 | 0.97 | 0.96 | 0.00 |
| VGGT-Diff (4) | −0.01 | 0.80 | 0.92 | 0.81 | 0.09 |

SEVA keeps frames separate, and RoGe adds geometry for each frame. The direct extension responds at 0.80 when all four cameras turn. That comparison separates coarse motion from frame-specific control. The authors identify two obstacles: a compressed token has one temporal coordinate, and neighboring views can predict intermediate poses in a smooth training clip. [Paper §3.2 and Table 1](https://arxiv.org/pdf/2612.06207v1#page=7) · [RoGe](https://arxiv.org/abs/2609.02847)

**Give each camera its own temporal address.** The camera registers form a $2\times2$ token grid per frame, for 16 auxiliary tokens per four-frame latent. Token $r_{f,c}$ for frame $f$ and grid cell $c$ starts from the mean patch embedding of that cell. Its three-dimensional rotary position embedding (RoPE) uses the first frame's time $\tau$, consecutive-frame spacing $\Delta\tau$, and cell center $\mu_c$. [Paper Equation (5)](https://arxiv.org/pdf/2612.06207v1#page=7)

$$
p(r_{f,c})=\big(\tau+(f-1)\Delta\tau,\ \mu_c\big).
\tag{5}
$$

The camera branch gives a register the ray through its cell center and the same noise level as the target. The compressed content tokens read the registers through self-attention. The decoder receives the content latents after the registers are dropped. [Paper §3.2 and Figure 4](https://arxiv.org/pdf/2612.06207v1#page=7) · [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

**Make the camera worth reading.** For each four-frame group, far substitution selects a random frame with probability 0.5 and replaces it with a real frame from 4–12 positions away in the same video, including its corresponding camera. The pair remains valid but is harder to infer from the three neighbors. This training intervention applies at both resolutions. [Paper §3.2](https://arxiv.org/pdf/2612.06207v1#page=7)

### 3.3 Unifying Sparse-View and Trajectory Synthesis

The authors alternate sparse-view and trajectory steps under the same [flow-matching objective and noise shift](/en/reviews/viewnext-priors/). Image mode treats each requested view as a single-frame view. Following SEVA, video mode makes sparse anchors along the path and generates the intervals in parallel. Each interval sees its two bounding anchors and the two nearest inputs. On the trajectory benchmarks, image mode starts from anchors as well. [Paper §3.3 and Table 3](https://arxiv.org/pdf/2612.06207v1#page=9) · [SEVA](https://arxiv.org/abs/2503.14489)

Training uses temporal strides of one to five frames. For wider pose gaps at inference, the authors insert cameras until the projected motion of a plane at the scene depth is at most seven pixels per frame at $576^2$. Scoring retains the originally requested frames. [Paper §3.3](https://arxiv.org/pdf/2612.06207v1#page=7)

## Review interpretation and open questions

**Review interpretation.** The autoencoder experiment changes the image before compression. The generation experiment asks the camera input to create the same change. Together they show that compression can retain the tested perturbation and motivate asking how camera information reaches the output. Varying the rotation axis and translational depth and measuring responses across latent boundaries would map how far the result extends.

## Sources and scope

[Diffusion-Based View Synthesis Revisited v1, §§3.2–3.3, pp. 6–7](https://arxiv.org/pdf/2612.06207v1#page=6) · [Table 3](https://arxiv.org/pdf/2612.06207v1#page=9). Figure 5 is rendered from the submitted artwork and encoded as WebP. The response-ratio equation spells out the paper's measurement procedure. Table entries come from the paper.

[The arXiv license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) governs arXiv's distribution rights. The figures are attributed where the review discusses them.
