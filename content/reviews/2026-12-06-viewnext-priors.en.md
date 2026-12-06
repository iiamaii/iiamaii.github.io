---
title: "[1/3] ViewNeXt: Native Priors and Camera Conditioning"
description: "What a frozen video model can recover from a noisy target, and how relative ray attention supplies the missing camera information."
date: "2026-12-06"
publishedAt: "2026-12-06T11:04:45+09:00"
updatedAt: "2026-12-06T11:04:45+09:00"
topics: ["생성 모델", "컴퓨터 비전"]
visibility: "public"
lang: "en"
translationKey: "viewnext-priors"
paperTitle: "Diffusion-Based View Synthesis Revisited"
paperPublishedDate: "2026-12-03"
authors: ["Jian Zhang", "Bangya Liu", "Nuo Chen", "Hao Wang", "Sisong Bei", "Xinyu Gong", "Gordon Wetzstein", "Yipeng Wang", "Zhiwen Fan"]
year: 2026
paperUrl: "https://arxiv.org/pdf/2612.06207v1"
thumbnail: "/assets/viewnext/figure-1.webp"
thumbnailAlt: "Paper Figure 1, with input views and generated paths through a street, a kitchen, and a garden"
topicNames: {"생성 모델": "Generative Models", "컴퓨터 비전": "Computer Vision"}
---

ViewNeXt starts with a test of what a frozen video generator can do with a damaged view. At noise level 0.85, restoring a target with a reference from the same scene yields a median rotation error of 2.5°. Substituting an unrelated reference under the same text prompt raises it to 17.6°. **Review interpretation.** The informative boundary is between recovering a viewpoint that still leaves a trace in the target and selecting a viewpoint when that trace is gone. [Paper §3.1, Figure 3](https://arxiv.org/pdf/2612.06207v1#page=5)

The series continues with [frame-level control](/en/reviews/viewnext-frames/) and [evaluation](/en/reviews/viewnext-results/).

## 1. Introduction

Novel view synthesis (NVS) starts with images of a scene and asks what another camera would see. Visible details need to persist across viewpoints. Surfaces behind the table may never have been observed and must be completed from learned visual regularities. Fidelity to the requested camera and plausibility of the completed scene give two separate ways to judge an output. [Paper §1](https://arxiv.org/pdf/2612.06207v1#page=1)

[![Input views and generated camera paths for a street, a kitchen, and a garden](/assets/viewnext/figure-1.webp)](/assets/viewnext/figure-1.webp)

Figure 1. Orange marks the observed images and blue the sampled generated frames. The examples use one stylized street image, two kitchen photos, and four garden photos. The garden path ventures under the table. The project videos show what happens between the sampled frames. [Paper Figure 1](https://arxiv.org/pdf/2612.06207v1#page=2) · [Project demonstrations](https://phai-lab.github.io/ViewNext/)

The paper retains two representations the pretrained model already uses. Isolated views go into slots that normally hold one frame. Continuous motion uses slots that jointly encode four frames. Adaptation then has two jobs: supply a viewpoint when noise obscures it, and make a camera reach its own frame inside a compressed slot. [Paper §1, pp. 1–2](https://arxiv.org/pdf/2612.06207v1#page=2)

## 2. Related Work

The first line of work concerns how to fill unobserved regions. Regression systems predict one image or scene representation in a forward pass. Generative systems can draw plausible completions from an image or video prior. Stable Virtual Camera (SEVA) handles both sparse and continuous views with one model and retains separate frame representations. Geometry-conditioned systems such as ViewCrafter render a reconstruction at the target pose first, which carries reconstruction omissions or errors into the conditioning. [Paper §2](https://arxiv.org/pdf/2612.06207v1#page=3) · [SEVA](https://arxiv.org/abs/2503.14489)

The second line concerns injecting cameras. Camera extrinsics and ray maps offer more detailed inputs than early coarse motion controls. Projective Positional Encoding (PRoPE) uses relative camera transformations in attention. Unified Camera Positional Encoding (UCPE) combines position-dependent rays with a separate camera attention branch. ViewNeXt retains this parallel design while investigating where along the timeline the input should go. [Paper §2](https://arxiv.org/pdf/2612.06207v1#page=3) · [PRoPE](https://arxiv.org/abs/2507.10496) · [UCPE](https://arxiv.org/abs/2512.07237)

The final line concerns temporal compression. A system can sample poses at the latent rate, merge the cameras for a group of frames, or assign per-frame conditions separate time coordinates. The authors turn one camera at a time and ask which output frames move. [Paper §2](https://arxiv.org/pdf/2612.06207v1#page=3)

## 3. Method

### 3.1 Sparse-View Synthesis with Native Priors

Given $M$ posed references of a static scene and $N$ target cameras, the generator predicts the target images. MiniMax-H3 (H3) is a flow-matching video diffusion transformer. Its variational autoencoder (VAE) represents 17 frames with groups of $1+4+4+4+4$ frames. Slots $0,5,10,\ldots$ each hold a single frame. Rotary position embeddings (RoPE) let attention depend on relative temporal and spatial positions. [Paper §3, p. 4](https://arxiv.org/pdf/2612.06207v1#page=4)

**The frozen-model probe.** Write $z^r$ for a clean reference and $z_0^n$ for the latent of a real target. The authors add standard Gaussian noise $\epsilon^n$ to the targets and start the caption-conditioned sampler $\Phi_\sigma$ at the selected noise level. The placement rule $\pi$ tells it where each view goes. This partial corruption setup borrows from Stochastic Differential Equation Editing (SDEdit). Setting $z^r=\varnothing$ removes the reference. [Paper Equation (1)](https://arxiv.org/pdf/2612.06207v1#page=4) · [SDEdit](https://arxiv.org/abs/2108.01073)

$$
z_\sigma^n=(1-\sigma)z_0^n+\sigma\epsilon^n,\qquad \epsilon^n\sim\mathcal N(0,I).
$$

$$
\hat z_0^{1:N}=\Phi_\sigma\big(z_\sigma^{1:N}\mid z^r,\pi\big).
\tag{1}
$$

The probe gives the sampler a corrupted real target. In deployment it must start from noise and use the requested camera to establish the viewpoint. [Paper §3.1](https://arxiv.org/pdf/2612.06207v1#page=4)

[![Restorations without a reference and with shared time, adjacent slots, or single-frame slots](/assets/viewnext/figure-2.webp)](/assets/viewnext/figure-2.webp)

Figure 2. The order is no reference, shared time zero, slots 0–3, then slots 0, 5, 10, and 15. The images come from Deep Learning 3D Vision (DL3DV) and Multiscale Neural Radiance Field (Mip-NeRF) 360. The numbers come from 24 uncommon Common Objects in 3D (uCO3D) scenes, with three targets per scene at separations of $30^\circ$–$120^\circ$. At $\sigma=0.9$, the mean Learned Perceptual Image Patch Similarity (LPIPS) distances are 0.548, 0.690, 0.533, and 0.450. Lower is closer to the target. The shared-time outputs illustrate how the views can blend into mosaics. [Paper Figure 2](https://arxiv.org/pdf/2612.06207v1#page=4) · [uCO3D](https://github.com/facebookresearch/uco3d)

[![Restored images and curves for rotation error and perceptual error as noise increases](/assets/viewnext/figure-3.webp)](/assets/viewnext/figure-3.webp)

Figure 3. The top is a DL3DV example. The curves aggregate five targets per scene across 64 uCO3D scenes, at separations of $15^\circ$–$120^\circ$. Rotation is estimated using VGGT-Ω from the Visual Geometry Grounded Transformer family. At $\sigma=0.85$, a same-scene reference gives 2.5° and an unrelated reference 17.6°. Even with the same-scene reference, rotation error climbs sharply beyond $\sigma=0.9$. [Paper Figure 3](https://arxiv.org/pdf/2612.06207v1#page=5)

**From the probe to the model.** Reference $m$ uses slot $5(m-1)$ and target $n$ uses slot $5(M+n-1)$. The VAE encodes them separately and the transformer attends across views. References stay at zero noise and targets share $\sigma$, an application of Diffusion Forcing's token-dependent noise idea. The authors freeze the base weights and train Low-Rank Adaptation (LoRA) updates and a camera branch. [Paper §3.1](https://arxiv.org/pdf/2612.06207v1#page=5) · [Diffusion Forcing](https://arxiv.org/abs/2407.01392) · [LoRA](https://arxiv.org/abs/2106.09685)

[![Native single-frame slots and auxiliary tokens entering a parallel camera attention branch](/assets/viewnext/figure-4.webp)](/assets/viewnext/figure-4.webp)

Figure 4. Read left to right for the single-frame placement, auxiliary tokens attached to compressed content, and the parallel attention paths. Across 50 blocks, only tokens with a camera enter the camera branch. [Part 2](/en/reviews/viewnext-frames/) follows the auxiliary tokens through the video model. [Paper Figure 4](https://arxiv.org/pdf/2612.06207v1#page=5)

**Supplementary derivation.** The world-to-camera extrinsics $[R\mid t]$ map $X$ to $RX+t$. Setting that expression to zero and applying $R^\top$ puts the camera center at $C=-R^\top t$. Applying the inverse intrinsics $K^{-1}$ to homogeneous patch center $\tilde u_i$ gives the ray direction in camera coordinates. Rotating back with $R^\top$ expresses it in world coordinates. ViewNeXt uses the first reference as the coordinate reference and normalizes translations by the references' scene depth. [Paper §3.1](https://arxiv.org/pdf/2612.06207v1#page=5) · [UCPE](https://arxiv.org/abs/2512.07237)

$$
C=-R^\top t,\qquad d_i\propto R^\top K^{-1}\tilde u_i.
$$

The world-to-ray transform $T_i\in\mathrm{SE}(3)$ is a rigid rotation and translation whose ray frame has origin $C$ and depth axis along $d_i$. Its repeated block copy $\mathbf T_i=I\otimes T_i$ applies the $4\times4$ homogeneous transform to groups of four channels. With query $q_i$, key $k_j$ and value $w_j$, the camera half of each attention head has the following form. [Paper Equation (2)](https://arxiv.org/pdf/2612.06207v1#page=5)

$$
\ell_{ij}=q_i^\top\mathbf T_i\mathbf T_j^{-1}k_j,\qquad
o_i=\mathbf T_i\sum_j\alpha_{ij}\mathbf T_j^{-1}w_j .
\tag{2}
$$

Read the product from right to left. The key moves out of ray frame $j$ and into ray frame $i$. The values are averaged in common coordinates before the result moves into $i$. The other half of each of the eight heads uses image-plane RoPE, and $\alpha_{ij}$ softmax-normalizes the combined logits. Text tokens stay outside this branch, and the UCPE absolute-orientation input is omitted. [Paper Equation (2), pp. 5–6](https://arxiv.org/pdf/2612.06207v1#page=6)

$$
x\leftarrow x+g_{\mathrm{attn}}\odot
\big[\operatorname{Attn}(\hat h)+W_o\,\mathcal C(\hat h;\{T_i\})\big].
\tag{3}
$$

Here $\hat h$ is the modulated input, $g_{\mathrm{attn}}$ gates the residual elementwise and $\mathcal C$ is the camera attention. Zero-initializing $W_o$ makes its contribution zero at initialization. The original self-attention path receives no ray transforms directly. [Paper Equation (3)](https://arxiv.org/pdf/2612.06207v1#page=6)

**Training target.** Differentiate the line $z_\sigma=z_0+\sigma(\epsilon-z_0)$ to obtain the pairwise flow target $\partial_\sigma z_\sigma=\epsilon-z_0$. The model predicts $v_\theta$ with text, clean references, and camera conditions $y$. The loss covers target latents, and generation runs from higher to lower noise. [Paper Equation (4)](https://arxiv.org/pdf/2612.06207v1#page=6) · [Flow Matching](https://arxiv.org/abs/2210.02747)

$$
\mathcal L=\mathbb E_{z_0,\epsilon,\sigma}
\big\|v_\theta(z_\sigma,\sigma,y)-(\epsilon-z_0)\big\|^2 .
\tag{4}
$$

<details class="review-background">
<summary><span>Supplementary explanation: how often the model sees high noise</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

Draw $\xi$ uniformly on $[0,1]$ and set $\sigma=s\xi/(1+(s-1)\xi)$. **Supplementary derivation.** Solving $\sigma>u$ gives $\xi>u/[s-(s-1)u]$. Take the length of that upper interval to obtain the probability.

$$
\Pr(\sigma>u)=1-\frac{u}{s-(s-1)u}.
$$

At $u=0.9$, this gives 10% with $s=1$, about 35.7% with $s=5$, and 57.1% with $s=12$. The recipe uses 5 at $256^2$ and 12 at $768^2$. The authors motivate the stronger shift by the survival of viewpoint evidence at higher resolution. [Paper §3.1](https://arxiv.org/pdf/2612.06207v1#page=6) · [Noise shifting](https://arxiv.org/abs/2403.03206)

</div>
</details>

## Review interpretation and open questions

**Review interpretation.** The placement probe fixes the backbone, which makes it a direct test of where to put the views. Shared time introduces coordinate collisions, while adjacent slots ask the model to read isolated views where it previously saw four-frame content. These failures suggest a follow-up test on other backbones with different native slot structures.

## Sources and scope

[Diffusion-Based View Synthesis Revisited v1, §§1–3.1, pp. 1–6](https://arxiv.org/pdf/2612.06207v1) · [Author project and demos](https://phai-lab.github.io/ViewNext/). Figures 1–4 are rendered from the authors' submitted artwork and encoded as WebP. Numerical results are reported by the paper.

[The arXiv license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) governs arXiv's distribution rights. The figures are attributed where the review discusses them.
