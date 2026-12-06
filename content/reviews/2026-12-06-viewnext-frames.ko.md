---
title: "[2/3] ViewNeXt: 한 프레임씩 카메라 제어"
description: "네 프레임을 함께 압축하는 비디오에서 개별 카메라를 시험하고, 레지스터와 프레임 교체가 작동하는 이유를 살펴본다."
date: "2026-12-06"
publishedAt: "2026-12-06T11:04:45+09:00"
updatedAt: "2026-12-06T11:04:45+09:00"
topics: ["생성 모델", "컴퓨터 비전"]
visibility: "public"
lang: "ko"
translationKey: "viewnext-frames"
paperTitle: "Diffusion-Based View Synthesis Revisited"
paperPublishedDate: "2026-12-03"
authors: ["Jian Zhang", "Bangya Liu", "Nuo Chen", "Hao Wang", "Sisong Bei", "Xinyu Gong", "Gordon Wetzstein", "Yipeng Wang", "Zhiwen Fan"]
year: 2026
paperUrl: "https://arxiv.org/pdf/2612.06207v1"
thumbnail: "/assets/viewnext/figure-1.webp"
thumbnailAlt: "거리·주방·정원의 입력 시점과 생성한 카메라 경로를 비교한 논문 그림 1"
---

ViewNeXt는 함께 압축된 네 프레임에 각각 카메라를 전달하기 위해 프레임별 보조 토큰과 학습 데이터 개입을 결합한다. $256^2$ 해상도의 통제 실험에서 첫 세 프레임의 자기 카메라 회전 응답 평균은 단순 확장의 0.17에서 두 요소를 함께 쓴 1.09로 바뀌었고, 다른 프레임으로 새는 응답은 0.13에서 0.03으로 줄었다. **리뷰 해석.** 변화가 필요한 프레임만 지정해 출력에서 확인한다는 점에서, 전체 궤적이 매끄럽게 보이는지만 평가할 때 놓치기 쉬운 실패를 잡아낸다. [원문 표 5](https://arxiv.org/pdf/2612.06207v1#page=10)

[1편의 카메라 어텐션](/reviews/viewnext-priors/)에 이어 프레임별 진단과 학습을 설명한다. 모델 간 비교와 절제 실험은 [3편](/reviews/viewnext-results/)에 있다.

## 3. 방법 (Method)

### 3.2 압축 잠재 특징에서의 궤적 제어 (Trajectory Control in Compressed Latents)

긴 영상에서 MiniMax-H3 (H3)의 변분 오토인코더(variational autoencoder, VAE)는 연속 네 프레임을 하나의 시간 위치에 담는다. 직접 확장(direct extension)은 카메라 어텐션의 여덟 헤드를 프레임마다 복제해 총 32개를 둔다. 이때 압축 위치의 모든 토큰이 네 카메라를 전달받는다. 논문의 대조 모델은 이를 $256^2$, 배치 크기 256으로 5천 단계 학습했다. [원문 §3.2](https://arxiv.org/pdf/2612.06207v1#page=6)

**회전 응답을 재는 방법.** 같은 입력·잡음에서 잠재 특징 내부의 $a$번째 프레임 카메라만 수직축 기준으로 각각 $+3^\circ$, $-3^\circ$ 돌린다. 출력 $b$번째 프레임이 얼마나 움직이는지 광학 흐름(optical flow)으로 측정한다. 리뷰의 보조 기호로, $D(A,B)$는 두 이미지 사이 수평 흐름의 픽셀 중앙값, $I_b^0$는 변형 전 생성, $I_b^{a,+}$와 $I_b^{a,-}$는 두 개입의 결과다. $H_b^\pm$는 $b$의 카메라 자체를 각각 돌릴 때의 사영 변환(homography)이다. 원문의 절차를 식으로 풀면 다음과 같다. [원문 §3.2](https://arxiv.org/pdf/2612.06207v1#page=6) · [Dense Inverse Search](https://arxiv.org/abs/1603.03590)

$$
\begin{aligned}
\Delta_{ab}
 &=D(I_b^0,I_b^{a,+})-D(I_b^0,I_b^{a,-}),\\
\Delta_b^{\mathrm{exact}}
 &=D(I_b^0,H_b^+I_b^0)-D(I_b^0,H_b^-I_b^0),\\
\rho_{ab}&=\frac{\Delta_{ab}}{\Delta_b^{\mathrm{exact}}}.
\end{aligned}
$$

가령 기준 이동 차이가 20픽셀이고 실제 차이가 10픽셀이면 응답은 0.5다. 대각선 $\rho_{aa}$는 프레임이 자기 카메라를 따르는 정도, 대각선 밖 $\rho_{ab}$는 다른 프레임으로 새는 응답(cross-talk)이다. 이상적인 응답 행렬은 대각선이 1이고 나머지가 0이다. 표의 누출 지표는 대각선 밖 원소의 절댓값 평균이다. 응답을 얻을 때는 Dense Inverse Search로 수평 흐름을 추정한다. [원문 §3.2, 표 1](https://arxiv.org/pdf/2612.06207v1#page=7)

<details class="review-background">
<summary><span>보충 설명: 순수 회전에서 픽셀 변환이 깊이와 무관한 이유</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

**리뷰 보충 유도.** 카메라 중심과 내부 파라미터 $K$가 고정된 상태에서 회전만 $\Delta R$만큼 바뀐다고 하자. 픽셀 $\tilde u$의 광선 위에 있는 점의 카메라 좌표는 $ZK^{-1}\tilde u$다. 회전한 좌표는 $Z\Delta R K^{-1}\tilde u$, 재투영은 $ZK\Delta R K^{-1}\tilde u$다. 동차 좌표에서는 공통 스칼라 깊이 $Z$가 사라진다.

$$
\tilde u'\sim\underbrace{K\Delta R K^{-1}}_{H}\tilde u .
$$

그림의 기준 이동은 이 픽셀 대응으로 만든다. 카메라 중심이 움직이면 점의 깊이에 따라 이동이 달라지므로 이 유도는 순수 회전에 적용한다. [원문 회전 대조](https://arxiv.org/pdf/2612.06207v1#page=6) · [카메라 모델과 상대 투영](https://arxiv.org/abs/2507.10496)

</div>
</details>

[![카메라를 조작한 프레임과 영향을 받은 출력 프레임을 비교한 두 응답 행렬](/assets/viewnext/figure-5.webp)](/assets/viewnext/figure-5.webp)

그림 5. 위의 정성 예시는 $10^\circ$, 아래의 행렬은 $\pm3^\circ$ 개입이다. 행이 돌린 프레임, 열이 움직임을 측정한 출력이다. 실제 입력 프레임을 변형하고 VAE로 압축·복원하면 대각선은 0.98–1.02다(Deep Learning 3D Vision, DL3DV 클립 5개). 반면 직접 확장에서 카메라 조건만 바꾸면 첫 프레임의 자기 응답은 0.00, 마지막 프레임은 0.81이다(DL3DV 장면 10개). 예를 들어 세 번째 카메라의 변화는 두 번째 출력에도 0.42만큼 나타난다. [원문 그림 5](https://arxiv.org/pdf/2612.06207v1#page=6)

표 1은 기존 모델의 응답도 같은 방식으로 조사한다. Stable Virtual Camera (SEVA), SANA-WorldModel (SANA-WM), Cosmos 3, Uni3C, RoGe, Visual Geometry Grounded Transformer 기반 VGGT-Diff에서 잠재 특징의 첫·중간·마지막 프레임과 동시 회전을 비교한다. 표의 값은 원문과 같다. 잠재 특징당 프레임 수에 따라 중간 위치의 뜻은 달라지고, 비교 블록마다 장면 집합도 다르다. [원문 표 1](https://arxiv.org/pdf/2612.06207v1#page=7)

| 모델 (프레임/잠재) | 첫 | 중간 | 끝 | 동시 | 누출 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| H3 오토인코더 (4) | 1.02 | 1.00 | 1.00 | — | 0.00 |
| 직접 확장 (4) | 0.00 | 0.26 | 0.81 | 0.80 | 0.13 |
| SEVA (1) | 0.96 | 0.95 | 0.96 | 0.94 | 0.00 |
| SANA-WM (8) | 0.00 | 0.00 | 0.39 | 0.28 | 0.03 |
| Cosmos 3 (4) | 0.03 | 0.04 | 0.03 | 0.29 | 0.02 |
| Uni3C (4) | 0.03 | 0.42 | 0.19 | 0.45 | 0.01 |
| RoGe (4) | 0.96 | 0.97 | 0.97 | 0.96 | 0.00 |
| VGGT-Diff (4) | −0.01 | 0.80 | 0.92 | 0.81 | 0.09 |

SEVA는 프레임을 압축하지 않고, RoGe는 프레임별 기하를 조건으로 쓴다. 직접 확장에서 네 카메라를 함께 돌릴 때의 0.80은 전체 회전에 반응하는 능력과 개인 프레임을 지정하는 능력이 다를 수 있음을 보여 준다. 저자들은 압축 토큰에 개별 시간 좌표가 없고, 부드러운 경로에서는 주변 프레임을 보고 중간 카메라를 추정할 수 있다는 두 원인을 제시한다. [원문 §3.2, 표 1](https://arxiv.org/pdf/2612.06207v1#page=7) · [RoGe](https://arxiv.org/abs/2609.02847)

**프레임마다 시간 좌표를 부여한다.** 카메라 레지스터(camera registers)는 네 프레임 각각에 $2\times2$ 격자의 보조 토큰을 넣어 압축 잠재 특징당 총 16개를 만든다. $f$번째 프레임의 셀 $c$에 놓인 $r_{f,c}$는 그 셀의 평균 패치 임베딩으로 초기화한다. 3차원 회전 위치 임베딩(rotary position embedding, RoPE) 좌표는 첫 프레임 시간 $\tau$, 프레임 간격 $\Delta\tau$, 셀 중심 $\mu_c$로 정한다. [원문 식 (5)](https://arxiv.org/pdf/2612.06207v1#page=7)

$$
p(r_{f,c})=\big(\tau+(f-1)\Delta\tau,\ \mu_c\big).
\tag{5}
$$

레지스터는 해당 프레임 카메라가 셀 중심을 지나는 광선을 카메라 어텐션에 입력하고 목표와 같은 노이즈를 쓴다. 압축 토큰은 카메라를 직접 받지 않고 자기 어텐션으로 레지스터를 읽는다. 영상으로 디코딩하기 전 보조 토큰은 버린다. [원문 §3.2, 그림 4](https://arxiv.org/pdf/2612.06207v1#page=7) · [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

**카메라를 참고해야 하는 학습 예를 만든다.** 떨어진 프레임으로 대체하기(far substitution)는 각 네 프레임 묶음에서 확률 0.5로 임의의 한 프레임을 골라, 같은 영상에서 4–12프레임 떨어진 실제 프레임과 그 카메라로 함께 바꾼다. 이미지와 포즈의 짝은 유지하면서 나머지 세 프레임에서 해당 시점을 짐작하기 어렵게 만든다. 두 학습 해상도에 적용한다. [원문 §3.2](https://arxiv.org/pdf/2612.06207v1#page=7)

### 3.3 떨어진 시점과 궤적의 통합 (Unifying Sparse-View and Trajectory Synthesis)

두 과제는 한 카메라 분기와 같은 가중치를 사용한다. 저자들은 떨어진 시점과 궤적의 학습 단계를 번갈아 수행하며, [1편의 플로 매칭(flow matching) 손실](/reviews/viewnext-priors/)과 높은 노이즈를 강조하는 표본 추출을 두 과제에 적용한다. 이미지 모드는 요청 시점을 각각 단일 프레임으로 만든다. 영상 모드는 SEVA를 따라 먼저 경로의 기준점 영상(anchor view)을 만들고, 그 사이 구간을 병렬로 합성한다. 각 구간은 양쪽 기준점과 가장 가까운 입력 사진 두 장을 참고한다. 궤적 벤치마크에서는 이미지 모드도 같은 기준점을 먼저 생성했다. [원문 §3.3 및 표 3](https://arxiv.org/pdf/2612.06207v1#page=9) · [SEVA](https://arxiv.org/abs/2503.14489)

학습 영상은 원본에서 1–5프레임 간격으로 뽑는다. 요청 카메라 사이 변화가 너무 크면 장면 깊이에 놓은 평면의 이동이 $576^2$에서 프레임당 7픽셀 이하가 되도록 중간 카메라를 넣는다. 평가에서는 처음 요청한 프레임만 사용한다. [원문 §3.3](https://arxiv.org/pdf/2612.06207v1#page=7)

## 리뷰 해석과 남은 질문

**리뷰 해석.** VAE 대조군은 실제 영상의 프레임을 먼저 바꿔 압축하고, 생성 대조군은 카메라 입력으로 그 변화가 나타나는지 본다. 이 차이는 검사한 회전을 압축기가 보존할 수 있음을 보여 주고, 어디에 조건을 전달할지 살필 근거를 준다. 다음에는 회전축과 이동 깊이를 바꾸고, 압축 묶음을 건너는 응답까지 함께 재면 제어가 작동하는 범위를 더 좁혀 볼 수 있다.

## 출처와 읽은 범위

[Diffusion-Based View Synthesis Revisited v1, §3.2–§3.3, pp. 6–7](https://arxiv.org/pdf/2612.06207v1#page=6) · [표 3](https://arxiv.org/pdf/2612.06207v1#page=9). 그림 5는 저자 도판을 WebP로 변환했다. 응답식은 원문의 측정 절차를 풀어 쓴 것이며 표의 결과는 원문 보고값이다.

[arXiv 배포 라이선스](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)는 arXiv의 배포 권한을 정한다. 그림은 이 리뷰의 해당 분석에서 출처를 밝혀 인용했다.
