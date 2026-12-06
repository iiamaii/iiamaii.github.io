---
title: "[3/3] ViewNeXt: Perceptual and Trajectory Results"
description: "Sparse views, trajectories, and ablations show where perceptual quality, pixel fidelity, and camera accuracy agree or diverge."
date: "2026-12-06"
publishedAt: "2026-12-06T11:04:45+09:00"
updatedAt: "2026-12-06T11:04:45+09:00"
topics: ["생성 모델", "컴퓨터 비전"]
visibility: "public"
lang: "en"
translationKey: "viewnext-results"
paperTitle: "Diffusion-Based View Synthesis Revisited"
paperPublishedDate: "2026-12-03"
authors: ["Jian Zhang", "Bangya Liu", "Nuo Chen", "Hao Wang", "Sisong Bei", "Xinyu Gong", "Gordon Wetzstein", "Yipeng Wang", "Zhiwen Fan"]
year: 2026
paperUrl: "https://arxiv.org/pdf/2612.06207v1"
thumbnail: "/assets/viewnext/figure-1.webp"
thumbnailAlt: "Paper Figure 1, with input views and generated paths through a street, a kitchen, and a garden"
topicNames: {"생성 모델": "Generative Models", "컴퓨터 비전": "Computer Vision"}
---

Across two sparse-view datasets and all three input counts, ViewNeXt has the lowest scores on both perceptual distances. The trajectory results reveal a sharper distinction between its modes. On Tanks and Temples trajectories, video mode cuts temporal flow error from the strongest baseline's 13.2 pixels to 7.7 pixels, while image mode has better geometric agreement between neighboring frames on that same split. **Review interpretation.** The system makes a strong case for improving appearance and camera following together. The choice of mode still depends on what matters in the resulting sequence. [Paper Tables 2–3](https://arxiv.org/pdf/2612.06207v1#page=9)

[Part 1](/en/reviews/viewnext-priors/) covers viewpoint recovery and the training objective. [Part 2](/en/reviews/viewnext-frames/) explains how one camera reaches its own frame.

## 4. Experiments

### 4.1 Experimental Setup

Sparse-view training draws from Deep Learning 3D Vision 10K (DL3DV-10K), RealEstate10K, Multi-View ImageNet (MVImgNet), uncommon Common Objects in 3D (uCO3D), ScanNet++, Cubify Anything 1M (CA-1M), and static SpatialVID scenes. Trajectory training uses the same list without MVImgNet and ScanNet++. Evaluation scenes are held out. The sparse samples contain 8 views at $256^2$ and 21 at $768^2$, with 1–7 references. Video samples have 22 or 56 frames, respectively, with 1–4 references. Gemma 4 captions the input images. [Paper §4.1](https://arxiv.org/pdf/2612.06207v1#page=7)

Training uses 15,000 steps at $256^2$ with batch size 256, followed by 2,000 at $768^2$ with batch size 64. The roughly 650 H100-equivalent graphics processing unit (GPU) hours are normalized using peak Brain Floating Point 16-bit (BF16) throughput. The paper cites 2,560 H100 GPU hours for Uni3C, which uses its own training protocol. The ViewNeXt figure measures adaptation cost on top of its pretrained backbone. [Paper §4.1](https://arxiv.org/pdf/2612.06207v1#page=7)

The sparse benchmark uses the Stable Virtual Camera (SEVA) Multiscale Neural Radiance Field (Mip-NeRF) 360 and DL3DV-140 splits under FrameCrafter's procedure. One, three, or six inputs are used to produce one target per call. Trajectory evaluation uses DL3DV-Traj and Tanks and Temples trajectories (T&T-Traj). Controlled comparisons use 121 scenes from eight datasets, four targets per scene, and either one or three inputs. Baselines use official code and weights with the same inputs and camera requests, except for published entries marked †. RoGe, VGGT-Diff, and GEN3C receive the same subdivided paths as video mode, with scoring confined to the requested frames. [Paper §4.1 and Tables 2–3](https://arxiv.org/pdf/2612.06207v1#page=8)

| What is measured | How to read it |
| --- | --- |
| Pixel fidelity | Peak signal-to-noise ratio (PSNR), in decibels (dB). Higher means smaller pixel error. |
| Perceptual similarity | Learned Perceptual Image Patch Similarity (LPIPS) and DreamSim (DSim) distances. Lower is better. |
| Requested cameras | Camera accuracy counts estimates from VGGT-Ω of the Visual Geometry Grounded Transformer family that are within $10^\circ$ in rotation and $30^\circ$ in translation direction. Epipolar accuracy counts views with median correspondence distance to the inputs below two pixels. |
| Neighboring-frame geometry | Thresholded symmetric epipolar distance (TSED) measures the fraction of consecutive frame pairs consistent with their camera geometry. Higher is better. |
| Paths and motion | Absolute pose error (APE) compares rotation in degrees and translation as a percentage of path length after three-dimensional similarity alignment. Temporal optical-flow error (tOF) compares flows between consecutive generated and real frames using Recurrent All-Pairs Field Transforms (RAFT). Lower is better. |

Pixel fidelity is sensitive to precise alignment and color values. LPIPS and DSim compare learned features. The pose alignment removes global differences in coordinate frame and scale before scoring the path. [Paper §4.1](https://arxiv.org/pdf/2612.06207v1#page=8) · [LPIPS](https://arxiv.org/abs/1801.03924) · [DreamSim](https://arxiv.org/abs/2306.09344) · [TSED](https://openaccess.thecvf.com/content/ICCV2023/papers/Yu_Long-Term_Photometric_Consistent_Novel_View_Synthesis_with_Diffusion_Models_ICCV_2023_paper.pdf#page=5) · [RAFT](https://arxiv.org/abs/2003.12039)

### 4.2 Comparison with Existing Methods

The subset of Table 2 below keeps ViewNeXt and the regression baseline LagerNVS. Each entry reads **PSNR / LPIPS / DSim**. ViewNeXt leads both perceptual metrics in all six settings. With one input, the nearest DSim baseline in both datasets is SEVA, at 0.287 versus 0.192 on Mip-NeRF 360 and 0.234 versus 0.173 on DL3DV-140. With three or six inputs, ViewNeXt also has the strongest PSNR among diffusion models, while LagerNVS leads it in pixel fidelity. FrameCrafter and VGGT-Diff require multiple inputs. ViewNeXt leads them on all three metrics in their supported settings. [Paper Table 2](https://arxiv.org/pdf/2612.06207v1#page=8) · [FrameCrafter](https://frame-crafter.github.io/) · [LagerNVS](https://arxiv.org/abs/2603.20176)

| Split | Inputs | LagerNVS | ViewNeXt |
| --- | --- | --- | --- |
| Mip-NeRF 360 | 1 | 14.07 / 0.855 / 0.763 | 12.33 / 0.523 / 0.192 |
| DL3DV-140 | 1 | 12.74 / 0.716 / 0.487 | 13.02 / 0.467 / 0.173 |
| Mip-NeRF 360 | 3 | 18.15 / 0.484 / 0.238 | 16.36 / 0.298 / 0.087 |
| DL3DV-140 | 3 | 18.60 / 0.420 / 0.216 | 17.10 / 0.259 / 0.075 |
| Mip-NeRF 360 | 6 | 19.57 / 0.412 / 0.175 | 18.17 / 0.234 / 0.064 |
| DL3DV-140 | 6 | 20.27 / 0.332 / 0.140 | 19.48 / 0.178 / 0.045 |

[![Magnified flower-bed and indoor examples of sparse-view synthesis with three inputs](/assets/viewnext/figure-6.webp)](/assets/viewnext/figure-6.webp)

Figure 6. Three Mip-NeRF 360 inputs generate a flower-bed view and an indoor view. Indoors, LagerNVS has PSNR 15.7 and LPIPS 0.80, while ViewNeXt has 13.1 and 0.47. Look at the plant and the floor inset to distinguish visible detail from agreement with the reference photograph. [Paper Figure 6](https://arxiv.org/pdf/2612.06207v1#page=9)

The trajectory excerpt keeps both ViewNeXt modes and the baselines that lead a metric or set a comparison used below. Each entry reads **PSNR / LPIPS / DSim / TSED / tOF / rotation APE / translation APE**. [Paper Table 3](https://arxiv.org/pdf/2612.06207v1#page=9)

| Method | DL3DV-Traj | T&T-Traj |
| --- | --- | --- |
| LagerNVS | 17.99 / 0.454 / 0.225 / 0.818 / 4.78 / 3.82 / 1.34 | 15.50 / 0.573 / 0.358 / 0.150 / 17.2 / 19.11 / 3.96 |
| DepthSplat | 15.86 / 0.412 / 0.217 / 0.986 / 2.61 / 2.73 / 0.72 | 12.47 / 0.558 / 0.315 / 0.749 / 17.9 / 27.11 / 3.30 |
| SEVA | 15.41 / 0.346 / 0.137 / 0.988 / 2.62 / 2.14 / 0.79 | 11.70 / 0.528 / 0.270 / 0.670 / 14.1 / 3.62 / 1.23 |
| AnyRecon | 16.43 / 0.316 / 0.119 / 0.926 / 2.95 / 6.27 / 1.18 | 14.52 / 0.424 / 0.157 / 0.399 / 13.2 / 4.03 / 1.11 |
| VGGT-Diff | 16.89 / 0.275 / 0.081 / 0.873 / 3.30 / 5.30 / 1.25 | 13.87 / 0.424 / 0.137 / 0.339 / 15.2 / 2.83 / 1.06 |
| RoGe | 17.94 / 0.281 / 0.087 / 0.918 / 2.66 / 6.36 / 1.35 | 14.39 / 0.411 / 0.152 / 0.364 / 17.8 / 2.91 / 1.30 |
| ViewNeXt image | 16.69 / 0.258 / 0.079 / 0.969 / 2.40 / 2.57 / 0.81 | 13.39 / 0.392 / 0.134 / 0.696 / 9.4 / 2.29 / 0.56 |
| ViewNeXt video | 16.66 / 0.256 / 0.078 / 0.949 / 2.55 / 2.79 / 0.72 | 13.54 / 0.385 / 0.129 / 0.636 / 7.7 / 1.76 / 0.54 |

On DL3DV-Traj, image mode leads tOF at 2.40, followed by video mode at 2.55. SEVA leads rotation APE and TSED. Video mode ties DepthSplat on translation APE at 0.72. On T&T-Traj, video mode leads tOF and both pose-error components. The TSED ordering is DepthSplat 0.749, ViewNeXt image 0.696, SEVA 0.670, and ViewNeXt video 0.636. Compared with the geometry-conditioned video diffusion entries, ViewNeXt video has higher TSED and lower pose errors on both splits. Regression-based LagerNVS is ahead of video mode by about 1.3 and 2.0 dB on PSNR. [Paper Table 3](https://arxiv.org/pdf/2612.06207v1#page=9)

### 4.3 Ablation Studies

**Placement and noise.** Table 4 changes one setting at a time. The runs use 15,000 steps at $256^2$ with batch size 32, followed by 500 steps at $768^2$ with batch size 8. Shared time zero and removing the noise shift have their largest camera-accuracy penalties beyond $90^\circ$ from the nearest input. Removing the shift lowers epipolar accuracy from 41.4% to 22.8%. [Paper Table 4](https://arxiv.org/pdf/2612.06207v1#page=10)

| Setting | PSNR ↑ | LPIPS ↓ | DSim ↓ | Camera % ↑ | Epipolar % ↑ | $>90^\circ$ % ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 15.42 | 0.383 | 0.129 | 91.8 | 41.4 | 69.1 |
| Consecutive | 15.32 | 0.388 | 0.130 | 89.6 | 38.9 | 65.1 |
| Shared time zero | 14.58 | 0.426 | 0.160 | 86.6 | 36.1 | 57.1 |
| No noise shift | 14.85 | 0.413 | 0.136 | 85.6 | 22.8 | 44.3 |

**Registers and far substitution.** The four component settings each run for 5,000 steps at $256^2$ with batch size 256. The response column averages the first three diagonal entries. Registers alone lift TSED from 0.347 to 0.558. Substitution alone raises tOF from 7.56 to 8.99. With both, the response approaches one and the flow error is lowest at 5.91. Substitution alone has narrowly better PSNR and LPIPS. [Paper Table 5](https://arxiv.org/pdf/2612.06207v1#page=10)

| Registers | Substitution | $\rho_{aa}$ | Cross-talk ↓ | PSNR ↑ | LPIPS ↓ | TSED ↑ | tOF ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ✓ | ✓ | 1.09 | 0.03 | 14.87 | 0.457 | 0.601 | 5.91 |
| ✓ | — | 0.69 | 0.05 | 14.79 | 0.461 | 0.558 | 6.21 |
| — | ✓ | 0.51 | 0.06 | 14.93 | 0.455 | 0.364 | 8.99 |
| — | — | 0.17 | 0.13 | 14.89 | 0.460 | 0.347 | 7.56 |

**Unified training and specialists.** At $256^2$ and batch size 256, the step-matched model gets 5,000 total steps, split evenly across tasks. The per-task-matched model gets 5,000 in each task. With the same total steps, unified training improves sparse camera accuracy and trajectory PSNR and tOF, while trajectory TSED drops from 0.625 to 0.601. When each task gets its full 5,000 steps, the unified model leads its two specialists on all reported metrics. The two comparisons match different quantities. The table gives step counts rather than measured compute or elapsed time. [Paper Table 6](https://arxiv.org/pdf/2612.06207v1#page=11)

| Model | Steps (sparse / trajectory) | Sparse PSNR ↑ | Sparse LPIPS ↓ | Sparse camera % ↑ | Trajectory PSNR ↑ | Trajectory TSED ↑ | Trajectory tOF ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sparse only | 5,000 / — | 15.23 | 0.468 | 82.5 | — | — | — |
| Trajectory only | — / 5,000 | — | — | — | 14.67 | 0.625 | 6.08 |
| Total steps matched | 2,500 / 2,500 | 15.34 | 0.460 | 85.5 | 14.87 | 0.601 | 5.91 |
| Per-task steps matched | 5,000 / 5,000 | 15.58 | 0.453 | 86.3 | 15.27 | 0.684 | 5.49 |

## 5. Conclusion

ViewNeXt brings sparse-view and trajectory generation into one model by retaining native placements and giving each compressed frame its own camera address. The authors examine one backbone and one compression factor, with a single run for most ablations. Large frame-to-frame moves require subdivision in video mode. Trajectory PSNR trails LagerNVS and some geometry-conditioned baselines. [Paper §5](https://arxiv.org/pdf/2612.06207v1#page=11)

## Review interpretation and open questions

**Review interpretation.** Table 5 shows that gains in camera control can be much larger than changes in perceptual distance. Table 6 shows how the training comparison changes with the budget that is matched. A follow-up could repeat training at equal measured compute and report the two inference modes separately for distant targets, sharp turns, and small inter-frame motions.

## Sources and scope

[Diffusion-Based View Synthesis Revisited v1, §§4–5, pp. 7–11](https://arxiv.org/pdf/2612.06207v1#page=7) · [Author project](https://phai-lab.github.io/ViewNext/) · [Author code and weights announcement](https://github.com/phai-lab/ViewNext). Figure 6 is rendered from the authors' artwork and encoded as WebP. The metrics are reported by the paper. Training was not independently reproduced.

[The arXiv license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) governs arXiv's distribution rights. The figures are attributed where the review discusses them.
