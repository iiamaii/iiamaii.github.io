---
title: "[3/3] ViewNeXt: 지각 품질과 궤적 평가"
description: "정지 시점과 영상 궤적의 수치를 대조해 픽셀, 지각, 카메라 지표가 서로 다른 결론을 내는 조건을 짚는다."
date: "2026-12-06"
publishedAt: "2026-12-06T11:04:45+09:00"
updatedAt: "2026-12-06T11:04:45+09:00"
topics: ["생성 모델", "컴퓨터 비전"]
visibility: "public"
lang: "ko"
translationKey: "viewnext-results"
paperTitle: "Diffusion-Based View Synthesis Revisited"
paperPublishedDate: "2026-12-03"
authors: ["Jian Zhang", "Bangya Liu", "Nuo Chen", "Hao Wang", "Sisong Bei", "Xinyu Gong", "Gordon Wetzstein", "Yipeng Wang", "Zhiwen Fan"]
year: 2026
paperUrl: "https://arxiv.org/pdf/2612.06207v1"
thumbnail: "/assets/viewnext/figure-1.webp"
thumbnailAlt: "거리·주방·정원의 입력 시점과 생성한 카메라 경로를 비교한 논문 그림 1"
---

ViewNeXt는 두 데이터셋의 단일·3장·6장 입력 비교에서 두 지각 거리 모두 가장 작았다. 다만 궤적에서 어떤 모드가 유리한지는 목적에 따라 바뀐다. Tanks and Temples 궤적에서 영상 모드는 가장 가까운 기준선보다 시간 흐름 오차를 13.2픽셀에서 7.7픽셀로 줄였지만, 그 데이터의 영상 모드와 이미지 모드를 비교하면 인접 프레임의 기하 일치율은 이미지 모드가 높다. **리뷰 해석.** 논문의 성과는 지각 품질과 카메라 추종을 함께 개선한 데 있고, 어떤 모드를 택할지는 영상의 평가 기준에 달려 있다. [원문 표 2–3](https://arxiv.org/pdf/2612.06207v1#page=9)

[1편은 시점 복원과 학습식](/reviews/viewnext-priors/), [2편은 프레임별 카메라 제어](/reviews/viewnext-frames/)를 다룬다.

## 4. 실험 (Experiments)

### 4.1 실험 구성 (Experimental Setup)

정지 시점은 Deep Learning 3D Vision 10K (DL3DV-10K), RealEstate10K, Multi-View ImageNet (MVImgNet), uncommon Common Objects in 3D (uCO3D), ScanNet++, Cubify Anything 1M (CA-1M), 정적 SpatialVID 장면으로 학습한다. 연속 궤적에서는 MVImgNet과 ScanNet++를 제외한다. 평가 장면은 학습에서 뺐다. 정지 시점 표본은 $256^2$에서 8개 시점, $768^2$에서 21개 시점이며, 기준은 1–7장이다. 궤적은 각각 22·56프레임이며 기준은 1–4장이다. Gemma 4로 입력 사진의 설명문을 만들었다. [원문 §4.1](https://arxiv.org/pdf/2612.06207v1#page=7)

전체 학습은 $256^2$에서 15,000단계(배치 256), $768^2$에서 2,000단계(배치 64)다. 비용은 Brain Floating Point 16-bit (BF16) 최대 처리량 기준으로 환산한 약 650 H100 그래픽 처리 장치(graphics processing unit, GPU) 시간이다. 논문이 제시한 Uni3C의 2,560 H100 GPU 시간과는 서로 다른 학습 체계를 비교한다. 이 값은 기반 모델의 사전학습 비용을 포함한 전체 비용이 아니다. [원문 §4.1](https://arxiv.org/pdf/2612.06207v1#page=7)

정지 시점은 Stable Virtual Camera (SEVA)의 Multiscale Neural Radiance Field (Mip-NeRF) 360과 DL3DV-140을 FrameCrafter 방식으로 평가한다. 한 번에 목표 한 장을 요청하고 기준 영상은 1·3·6장이다. 궤적은 SEVA의 DL3DV-Traj와 Tanks and Temples 궤적(T&T-Traj), 절제 실험은 8개 데이터셋의 121개 장면에서 각 장면의 목표 4개와 기준 1장 또는 3장을 사용한다. 직접 비교에서 기준선은 공식 코드·가중치로 같은 입력과 카메라를 받는다. 원 발표 수치를 가져온 행·셀은 표에서 †로 구분된다. 궤적의 RoGe, VGGT-Diff, GEN3C는 영상 모드와 같은 보간 경로를 받고 원래 요청 프레임에서만 채점된다. [원문 §4.1, 표 2–3](https://arxiv.org/pdf/2612.06207v1#page=8)

| 평가 대상 | 지표와 읽는 법 |
| --- | --- |
| 픽셀 일치 | 최대 신호 대 잡음비(peak signal-to-noise ratio, PSNR), 데시벨(dB)로 표시하며 높을수록 좋다. |
| 지각 유사도 | 학습된 지각 이미지 패치 유사도(Learned Perceptual Image Patch Similarity, LPIPS), DreamSim (DSim) 거리. 낮을수록 좋다. |
| 요청 카메라 | 카메라 정확도는 Visual Geometry Grounded Transformer 계열 VGGT-Ω가 추정한 회전과 이동 방향이 각각 $10^\circ$, $30^\circ$ 이내인 비율이다. 에피폴라 정확도(epipolar accuracy)는 입력과의 대응점 거리가 중앙값 2픽셀 미만인 비율이다. |
| 인접 시점의 기하 | 임계값을 적용한 대칭 에피폴라 거리(thresholded symmetric epipolar distance, TSED)는 연속 생성 프레임 쌍의 기하 일치율이다. 높을수록 좋다. |
| 경로와 움직임 | 절대 포즈 오차(absolute pose error, APE)는 3차원 닮음 변환으로 정렬한 뒤 회전(°)과 이동(경로 길이의 %)을 비교한다. 시간 광학 흐름 오차(temporal optical-flow error, tOF)는 Recurrent All-Pairs Field Transforms (RAFT)로 구한 실제·생성 프레임 쌍의 이동 차이다. 낮을수록 좋다. |

픽셀 기반 지표는 같은 위치의 색 차이에 민감하다. LPIPS와 DSim은 학습된 특징을 비교한다. 절대 포즈 오차는 전역 좌표계의 차이를 먼저 정렬하고 재므로, 영상에서 요청 경로의 모양이 얼마나 보존됐는지 읽는 지표다. [원문 §4.1](https://arxiv.org/pdf/2612.06207v1#page=8) · [LPIPS](https://arxiv.org/abs/1801.03924) · [DreamSim](https://arxiv.org/abs/2306.09344) · [TSED](https://openaccess.thecvf.com/content/ICCV2023/papers/Yu_Long-Term_Photometric_Consistent_Novel_View_Synthesis_with_Diffusion_Models_ICCV_2023_paper.pdf#page=5) · [RAFT](https://arxiv.org/abs/2003.12039)

### 4.2 기존 방법과의 비교 (Comparison with Existing Methods)

정지 시점 표 2에서 ViewNeXt와 회귀 기준선 LagerNVS를 뽑았다. 각 셀은 **PSNR / LPIPS / DSim**이다. ViewNeXt의 두 지각 거리는 비교된 모든 방법 중 여섯 조건에서 가장 작다. 1장 입력의 가장 가까운 DSim 비교는 두 데이터 모두 SEVA이며, Mip-NeRF 360에서는 0.287→0.192, DL3DV-140에서는 0.234→0.173이다. 3·6장 입력에서는 확산 계열 중 PSNR이 가장 높지만 LagerNVS가 모든 다중 입력 조건에서 더 높다. FrameCrafter와 VGGT-Diff는 1장 입력을 지원하지 않으며, 가능한 셀에서 세 지표 모두 ViewNeXt가 앞선다. [원문 표 2](https://arxiv.org/pdf/2612.06207v1#page=8) · [FrameCrafter](https://frame-crafter.github.io/) · [LagerNVS](https://arxiv.org/abs/2603.20176)

| 데이터 | 입력 수 | LagerNVS | ViewNeXt |
| --- | --- | --- | --- |
| Mip-NeRF 360 | 1 | 14.07 / 0.855 / 0.763 | 12.33 / 0.523 / 0.192 |
| DL3DV-140 | 1 | 12.74 / 0.716 / 0.487 | 13.02 / 0.467 / 0.173 |
| Mip-NeRF 360 | 3 | 18.15 / 0.484 / 0.238 | 16.36 / 0.298 / 0.087 |
| DL3DV-140 | 3 | 18.60 / 0.420 / 0.216 | 17.10 / 0.259 / 0.075 |
| Mip-NeRF 360 | 6 | 19.57 / 0.412 / 0.175 | 18.17 / 0.234 / 0.064 |
| DL3DV-140 | 6 | 20.27 / 0.332 / 0.140 | 19.48 / 0.178 / 0.045 |

[![입력 세 장에서 만든 꽃밭과 실내 장면의 확대 비교](/assets/viewnext/figure-6.webp)](/assets/viewnext/figure-6.webp)

그림 6. 세 장을 입력한 Mip-NeRF 360의 꽃밭과 실내 사례다. 실내에서 LagerNVS의 PSNR은 15.7, ViewNeXt는 13.1이지만 LPIPS는 각각 0.80, 0.47이다. 확대 창에서 식물 주변과 바닥의 세부가 얼마나 또렷한지, 실제 프레임과 배치가 얼마나 비슷한지 따로 볼 수 있다. [원문 그림 6](https://arxiv.org/pdf/2612.06207v1#page=9)

궤적 결과인 표 3의 발췌다. ViewNeXt 두 모드와 지표별 선두 또는 비교 기준을 결정하는 행을 남겼다. 값의 순서는 **PSNR / LPIPS / DSim / TSED / tOF / 회전 APE / 이동 APE**다. [원문 표 3](https://arxiv.org/pdf/2612.06207v1#page=9)

| 방법 | DL3DV-Traj | T&T-Traj |
| --- | --- | --- |
| LagerNVS | 17.99 / 0.454 / 0.225 / 0.818 / 4.78 / 3.82 / 1.34 | 15.50 / 0.573 / 0.358 / 0.150 / 17.2 / 19.11 / 3.96 |
| DepthSplat | 15.86 / 0.412 / 0.217 / 0.986 / 2.61 / 2.73 / 0.72 | 12.47 / 0.558 / 0.315 / 0.749 / 17.9 / 27.11 / 3.30 |
| SEVA | 15.41 / 0.346 / 0.137 / 0.988 / 2.62 / 2.14 / 0.79 | 11.70 / 0.528 / 0.270 / 0.670 / 14.1 / 3.62 / 1.23 |
| AnyRecon | 16.43 / 0.316 / 0.119 / 0.926 / 2.95 / 6.27 / 1.18 | 14.52 / 0.424 / 0.157 / 0.399 / 13.2 / 4.03 / 1.11 |
| VGGT-Diff | 16.89 / 0.275 / 0.081 / 0.873 / 3.30 / 5.30 / 1.25 | 13.87 / 0.424 / 0.137 / 0.339 / 15.2 / 2.83 / 1.06 |
| RoGe | 17.94 / 0.281 / 0.087 / 0.918 / 2.66 / 6.36 / 1.35 | 14.39 / 0.411 / 0.152 / 0.364 / 17.8 / 2.91 / 1.30 |
| ViewNeXt 이미지 | 16.69 / 0.258 / 0.079 / 0.969 / 2.40 / 2.57 / 0.81 | 13.39 / 0.392 / 0.134 / 0.696 / 9.4 / 2.29 / 0.56 |
| ViewNeXt 영상 | 16.66 / 0.256 / 0.078 / 0.949 / 2.55 / 2.79 / 0.72 | 13.54 / 0.385 / 0.129 / 0.636 / 7.7 / 1.76 / 0.54 |

DL3DV-Traj에서 이미지 모드는 tOF 2.40으로 가장 낮고 영상 모드는 2.55다. 이 데이터에서 회전 APE와 TSED는 SEVA가 앞서며 이동 APE는 영상 모드와 DepthSplat이 0.72로 같다. T&T-Traj에서는 영상 모드가 tOF와 회전·이동 APE에서 앞선다. TSED는 DepthSplat 0.749, ViewNeXt 이미지 0.696, SEVA 0.670, ViewNeXt 영상 0.636 순이다. 영상 모드는 기하에 조건을 건 영상 확산 기준선과의 비교에서는 양쪽 데이터에서 TSED가 높고 포즈 오차가 낮다. 회귀 기반 LagerNVS는 영상 모드보다 PSNR이 약 1.3·2.0dB 높다. [원문 표 3](https://arxiv.org/pdf/2612.06207v1#page=9)

### 4.3 구성 요소를 뺀 실험 (Ablation Studies)

**시점 배치와 노이즈.** 표 4는 각 변형에서 한 설정만 바꾼다. $256^2$·배치 32로 15,000단계, $768^2$·배치 8로 500단계다. 최근접 입력과 $90^\circ$ 넘게 떨어진 목표에서는 공유 시간 0과 노이즈 이동 제거 모두 카메라 정확도를 크게 떨어뜨린다. 이동 제거에 따른 에피폴라 정확도 감소는 41.4%→22.8%다. [원문 표 4](https://arxiv.org/pdf/2612.06207v1#page=10)

| 설정 | PSNR ↑ | LPIPS ↓ | DSim ↓ | 카메라 % ↑ | 에피폴라 % ↑ | $>90^\circ$ % ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| 전체 구성 | 15.42 | 0.383 | 0.129 | 91.8 | 41.4 | 69.1 |
| 연속 슬롯 | 15.32 | 0.388 | 0.130 | 89.6 | 38.9 | 65.1 |
| 시간 0 공유 | 14.58 | 0.426 | 0.160 | 86.6 | 36.1 | 57.1 |
| 노이즈 이동 제거 | 14.85 | 0.413 | 0.136 | 85.6 | 22.8 | 44.3 |

**카메라 레지스터와 떨어진 프레임 대체.** 4개 조합은 $256^2$·배치 256으로 5,000단계씩 학습했다. 응답 열은 첫 세 프레임의 자기 응답 평균이다. 레지스터만 넣어도 TSED가 0.347에서 0.558로 오른다. 대체만 쓰면 tOF가 7.56에서 8.99로 커진다. 두 요소를 함께 쓸 때 카메라 응답은 1에 가까워지고 tOF는 5.91로 가장 낮다. PSNR과 LPIPS는 대체만 쓴 모델이 근소하게 앞선다. [원문 표 5](https://arxiv.org/pdf/2612.06207v1#page=10)

| 레지스터 | 대체 | $\rho_{aa}$ | 누출 ↓ | PSNR ↑ | LPIPS ↓ | TSED ↑ | tOF ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ✓ | ✓ | 1.09 | 0.03 | 14.87 | 0.457 | 0.601 | 5.91 |
| ✓ | — | 0.69 | 0.05 | 14.79 | 0.461 | 0.558 | 6.21 |
| — | ✓ | 0.51 | 0.06 | 14.93 | 0.455 | 0.364 | 8.99 |
| — | — | 0.17 | 0.13 | 14.89 | 0.460 | 0.347 | 7.56 |

**통합 모델과 과제별 모델.** 표 6에서 모든 모델은 $256^2$, 배치 256으로 학습한다. ‘전체 단계 일치’는 단일 전문가와 합계 5,000단계가 같고, ‘과제별 단계 일치’는 각 과제에 5,000단계씩 총 10,000단계다. 첫 비교에서 통합 모델은 정지 시점의 카메라 정확도와 궤적의 PSNR·tOF를 개선하지만, 궤적 TSED는 0.625에서 0.601로 낮다. 두 번째 기준에서는 과제별 전문가보다 표의 모든 지표에서 앞선다. 단계 수를 맞춘 비교와 과제별 노출을 맞춘 비교는 질문이 다르며 표는 실제 연산량이나 시간을 제시하지 않는다. [원문 표 6](https://arxiv.org/pdf/2612.06207v1#page=11)

| 모델 | 단계 (정지 / 궤적) | 정지 PSNR ↑ | 정지 LPIPS ↓ | 정지 카메라 % ↑ | 궤적 PSNR ↑ | 궤적 TSED ↑ | 궤적 tOF ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 정지 시점 | 5,000 / — | 15.23 | 0.468 | 82.5 | — | — | — |
| 궤적 | — / 5,000 | — | — | — | 14.67 | 0.625 | 6.08 |
| 전체 단계 일치 | 2,500 / 2,500 | 15.34 | 0.460 | 85.5 | 14.87 | 0.601 | 5.91 |
| 과제별 단계 일치 | 5,000 / 5,000 | 15.58 | 0.453 | 86.3 | 15.27 | 0.684 | 5.49 |

## 5. 결론 (Conclusion)

한 모델에서 원래 쓰던 시점 배치를 택하고, 압축 묶음에는 프레임별 카메라 주소를 추가하는 방식으로 정지 시점과 영상 궤적을 합쳤다. 저자들이 밝힌 적용 범위는 한 기반 모델과 한 압축률이다. 대부분의 절제는 단일 학습 실행이고, 큰 프레임 간 카메라 움직임은 영상 모드에서 보간이 필요하다. 궤적의 픽셀 지표는 LagerNVS 및 일부 기하 기반 기준선보다 낮다. [원문 §5](https://arxiv.org/pdf/2612.06207v1#page=11)

## 리뷰 해석과 남은 질문

**리뷰 해석.** 표 5는 제어 품질 변화가 지각 점수 변화보다 클 수 있음을 보여 준다. 표 6의 전체 단계 일치 결과와 함께 보면, 개선을 한 구성 요소나 단일 점수로 설명하기 어렵다. 같은 연산 예산에서 학습을 여러 번 반복하고, 카메라가 멀어지는 장면·갑자기 꺾이는 경로를 따로 분리해 이미지와 영상 모드의 장단점을 비교하면 다음 검증의 질문이 더 명확해진다.

## 출처와 읽은 범위

[Diffusion-Based View Synthesis Revisited v1, §4–§5, pp. 7–11](https://arxiv.org/pdf/2612.06207v1#page=7) · [저자 프로젝트](https://phai-lab.github.io/ViewNext/) · [저자 코드·가중치 공개 안내](https://github.com/phai-lab/ViewNext). 그림 6은 저자 도판을 WebP로 변환했다. 결과는 논문 보고값이며 독립 학습 재현은 수행하지 않았다.

[arXiv 배포 라이선스](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)는 arXiv의 배포 권한을 정한다. 그림은 이 리뷰의 해당 분석에서 출처를 밝혀 인용했다.
