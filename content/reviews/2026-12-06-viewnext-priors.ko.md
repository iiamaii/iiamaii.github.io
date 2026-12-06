---
title: "[1/3] ViewNeXt: 시점 복원과 카메라 조건"
description: "동결 비디오 모델의 시점 복원을 진단하고, 광선 어텐션과 플로 매칭으로 카메라 조건을 학습하는 과정을 설명한다."
date: "2026-12-06"
publishedAt: "2026-12-06T11:04:45+09:00"
updatedAt: "2026-12-06T11:04:45+09:00"
topics: ["생성 모델", "컴퓨터 비전"]
visibility: "public"
lang: "ko"
translationKey: "viewnext-priors"
paperTitle: "Diffusion-Based View Synthesis Revisited"
paperPublishedDate: "2026-12-03"
authors: ["Jian Zhang", "Bangya Liu", "Nuo Chen", "Hao Wang", "Sisong Bei", "Xinyu Gong", "Gordon Wetzstein", "Yipeng Wang", "Zhiwen Fan"]
year: 2026
paperUrl: "https://arxiv.org/pdf/2612.06207v1"
thumbnail: "/assets/viewnext/figure-1.webp"
thumbnailAlt: "거리·주방·정원의 입력 시점과 생성한 카메라 경로를 비교한 논문 그림 1"
---

ViewNeXt는 카메라 정보가 붙은 사진 몇 장에서 새로운 시점의 이미지와 연속 영상을 만든다. 동결한 기반 모델에 카메라 좌표를 주지 않아도, 노이즈 수준 0.85에서 같은 장면의 사진을 참고하면 복원된 시점의 회전 오차 중앙값이 2.5°였다. 같은 설명문에 무관한 사진을 붙이면 17.6°였다. **리뷰 해석.** 이 실험에서 찾아낸 능력은 이미 시점 단서가 있는 목표를 복원하는 능력이다. 이 범위를 짚었기 때문에 새 학습을 어디에 집중할지 결정할 수 있었다. [원문 §3.1, 그림 3](https://arxiv.org/pdf/2612.06207v1#page=5)

이 글은 시점 복원과 카메라 조건을 다룬다. 이어서 [프레임별 제어](/reviews/viewnext-frames/)와 [평가 결과](/reviews/viewnext-results/)를 읽을 수 있다.

## 1. 들어가며 (Introduction)

새로운 시점 합성(novel view synthesis, NVS)은 이미 본 장면을 카메라를 옮긴 자리에서 다시 그리는 문제다. 입력에 보이는 물체는 새 시점에서도 색과 모양을 유지해야 한다. 테이블 뒤처럼 가려진 곳에는 입력과 어울리는 내용을 채워야 한다. 지정한 카메라에 맞는지와 결과가 그럴듯한지는 서로 다른 판단이다. [원문 §1](https://arxiv.org/pdf/2612.06207v1#page=1)

[![거리·주방·정원에서 관측 사진을 바탕으로 만든 카메라 경로의 예](/assets/viewnext/figure-1.webp)](/assets/viewnext/figure-1.webp)

그림 1. 주황은 입력, 파랑은 경로에서 뽑은 생성 프레임이다. 위에서부터 거리 그림 1장, 로봇 주방 사진 2장, 정원 사진 4장을 사용한다. 정원에서는 테이블 아래까지 카메라를 옮긴다. 움직임의 연속성은 저자 데모에서 볼 수 있다. [원문 그림 1](https://arxiv.org/pdf/2612.06207v1#page=2) · [저자 프로젝트](https://phai-lab.github.io/ViewNext/)

저자들은 사전학습에서 쓰던 잠재 표현(latent representation)을 보존한다. 떨어진 시점은 한 프레임씩 담는 자리에 배치하고, 이어지는 영상은 네 프레임을 함께 담는 표현을 쓴다. 새로 학습할 일은 강한 노이즈에서 어떤 카메라로 그릴지 정하고, 압축 영상 안에서 카메라 하나를 제 프레임에 전달하는 것이다. [원문 §1, pp. 1–2](https://arxiv.org/pdf/2612.06207v1#page=2)

## 2. 관련 연구 (Related Work)

논문은 세 계보를 잇는다. 첫째, 회귀 기반 방법은 이미지나 장면 표현을 한 번의 순전파로 예측한다. 생성 기반 방법은 관측으로 결정되지 않는 부분을 학습된 장면의 사전지식으로 채운다. Stable Virtual Camera (SEVA)는 시간 압축 없이 한 모델로 떨어진 시점과 연속 궤적을 처리한다. ViewCrafter 계열은 먼저 장면을 재구성하고, 목표 카메라에서 그린 결과를 비디오 모델에 준다. 재구성의 오차가 조건에 남을 수 있다. [원문 §2](https://arxiv.org/pdf/2612.06207v1#page=3) · [SEVA](https://arxiv.org/abs/2503.14489)

둘째, 영상 카메라 제어는 움직임을 유도하는 초기 방식에서 외부 파라미터(extrinsics)나 광선 지도를 입력하는 방식으로 발전했다. 투영 위치 부호화(Projective Positional Encoding, PRoPE)는 카메라 내부·외부 파라미터를 어텐션의 상대 변환으로 다룬다. 통합 카메라 위치 부호화(Unified Camera Positional Encoding, UCPE)는 픽셀별 광선과 별도 카메라 어텐션을 결합한다. ViewNeXt는 이 병렬 분기를 유지하면서 어느 시간 위치로 신호를 보낼지 검토한다. [원문 §2](https://arxiv.org/pdf/2612.06207v1#page=3) · [PRoPE](https://arxiv.org/abs/2507.10496) · [UCPE](https://arxiv.org/abs/2512.07237)

셋째, 시간 압축(temporal compression)에서는 여러 프레임의 카메라를 한 잠재 위치에 모아야 한다. 기존 방식은 잠재 특징의 빈도에 맞춰 포즈를 일부 고르거나, 여러 카메라를 한 위치에 합치거나, 프레임별 조건에 따로 시간 좌표를 준다. 저자들이 던지는 질문은 **카메라 하나만 돌렸을 때 출력의 어느 프레임이 돌아가는가**다. [원문 §2](https://arxiv.org/pdf/2612.06207v1#page=3)

## 3. 방법 (Method)

### 3.1 떨어진 시점의 합성 (Sparse-View Synthesis with Native Priors)

정적 장면의 기준 사진 $M$장과 그 카메라, 목표 카메라 $N$개가 주어진다. 기반 모델 MiniMax-H3 (H3)는 플로 매칭(flow matching)으로 학습한 비디오 확산 트랜스포머다. 변분 오토인코더(variational autoencoder, VAE)는 시간축 17프레임을 $1+4+4+4+4$로 묶는다. 잠재 슬롯 $0,5,10,\ldots$는 한 프레임만 담는 자리다. 회전 위치 임베딩(rotary position embedding, RoPE)은 토큰 간 시간·공간 위치의 차이가 어텐션에 반영되도록 한다. [원문 §3, p. 4](https://arxiv.org/pdf/2612.06207v1#page=4)

**동결 모델의 복원 진단.** 기준 사진의 깨끗한 잠재 특징을 $z^r$, 실제 목표 사진의 것을 $z_0^n$이라 하자. 표준 가우스 잡음 $\epsilon^n$을 섞고, 섞은 지점 $\sigma$에서 복원을 시작한다. $\Phi_\sigma$는 장면 설명문을 받은 복원기이며 $\pi$는 사진을 어느 시간 위치에 놓을지 정한다. 확률미분방정식 편집(Stochastic Differential Equation Editing, SDEdit)의 부분 노이즈 후 복원을 따른다. [원문 식 (1)](https://arxiv.org/pdf/2612.06207v1#page=4) · [SDEdit](https://arxiv.org/abs/2108.01073)

$$
z_\sigma^n=(1-\sigma)z_0^n+\sigma\epsilon^n,\qquad \epsilon^n\sim\mathcal N(0,I).
$$

$$
\hat z_0^{1:N}=\Phi_\sigma\big(z_\sigma^{1:N}\mid z^r,\pi\big).
\tag{1}
$$

$z^r=\varnothing$이면 기준 사진을 뺀다. 이 진단은 실제 목표 사진을 오염시킨 뒤 복원한다. 실제 합성에서 목표 카메라와 순수 잡음만 주는 경우와 출발점이 다르다. [원문 §3.1](https://arxiv.org/pdf/2612.06207v1#page=4)

[![같은 시간 위치, 연속 슬롯, 단일 프레임 슬롯을 비롯한 네 배치의 복원 비교](/assets/viewnext/figure-2.webp)](/assets/viewnext/figure-2.webp)

그림 2. 기준 없음, 전부 시간 0, 슬롯 0–3, 슬롯 0·5·10·15 순이다. 시각 예시는 Deep Learning 3D Vision (DL3DV)과 다중 스케일 신경 복사장(Multiscale Neural Radiance Field, Mip-NeRF) 360, 수치는 uncommon Common Objects in 3D (uCO3D) 24개 장면에서 얻었다. 기준과 $30^\circ$–$120^\circ$ 차이 나는 목표는 장면당 3개였다. $\sigma=0.9$에서 학습된 지각 이미지 패치 유사도(Learned Perceptual Image Patch Similarity, LPIPS)는 각각 0.548, 0.690, 0.533, 0.450이다. 거리를 뜻하므로 작을수록 목표 사진과 비슷하다. 전부 시간 0이면 예시에서 조각들이 모자이크처럼 섞인다. [원문 그림 2](https://arxiv.org/pdf/2612.06207v1#page=4) · [uCO3D](https://github.com/facebookresearch/uco3d)

[![노이즈에 따라 복원 결과와 회전 오차 및 지각 오차가 달라지는 비교](/assets/viewnext/figure-3.webp)](/assets/viewnext/figure-3.webp)

그림 3. 위는 DL3DV 예, 아래는 uCO3D 64개 장면에서 목표 5개씩의 집계다. 기준과 $15^\circ$–$120^\circ$ 차이 나는 목표를 하나씩 복원하고 Visual Geometry Grounded Transformer 계열의 VGGT-Ω로 회전 오차를 추정했다. $\sigma=0.85$에서 같은 장면 2.5°, 무관한 기준 17.6°이며, 같은 장면에서도 $\sigma>0.9$에서 오차가 가파르게 오른다. [원문 그림 3](https://arxiv.org/pdf/2612.06207v1#page=5)

**카메라를 넣는 위치.** $m$번째 기준은 슬롯 $5(m-1)$, $n$번째 목표는 슬롯 $5(M+n-1)$이다. VAE는 각 사진을 따로 인코딩하고 트랜스포머는 함께 처리한다. 기준은 노이즈 0, 목표는 공통 $\sigma$를 쓰며, 토큰마다 노이즈를 달리할 수 있는 Diffusion Forcing을 응용한 것이다. 기반 가중치를 동결하고 저랭크 적응(Low-Rank Adaptation, LoRA)과 카메라 분기를 학습한다. [원문 §3.1](https://arxiv.org/pdf/2612.06207v1#page=5) · [Diffusion Forcing](https://arxiv.org/abs/2407.01392) · [LoRA](https://arxiv.org/abs/2106.09685)

[![단일 프레임 자리와 보조 토큰이 병렬 카메라 어텐션에 연결되는 구조](/assets/viewnext/figure-4.webp)](/assets/viewnext/figure-4.webp)

그림 4. 왼쪽은 떨어진 시점이 차지하는 자리, 가운데는 압축 잠재 특징에 보조 토큰을 붙이는 방식, 오른쪽은 기존 자기 어텐션과 나란히 놓인 카메라 어텐션이다. 50개 블록의 카메라 분기는 카메라를 가진 토큰을 처리한다. 보조 토큰의 작동은 [2편](/reviews/viewnext-frames/)에서 다룬다. [원문 그림 4](https://arxiv.org/pdf/2612.06207v1#page=5)

**리뷰 보충 유도.** 카메라 내부 파라미터 행렬은 $K$이고, $[R\mid t]$는 월드 점 $X$를 카메라 좌표 $RX+t$로 보낸다. 중심 $C$에서는 이 좌표가 0이므로 $RC+t=0$에 $R^\top$을 곱한다. 픽셀 중심의 동차 좌표 $\tilde u_i$에 $K^{-1}$을 적용하면 카메라 좌표의 광선 방향, 다시 $R^\top$을 곱하면 월드 방향 $d_i$를 얻는다. ViewNeXt는 첫 기준 카메라를 좌표 기준으로 삼고 기준 사진의 장면 깊이로 이동량을 정규화한다. [원문 §3.1](https://arxiv.org/pdf/2612.06207v1#page=5) · [UCPE](https://arxiv.org/abs/2512.07237)

$$
C=-R^\top t,\qquad d_i\propto R^\top K^{-1}\tilde u_i.
$$

광선 $i$의 월드→광선 변환을 $T_i\in\mathrm{SE}(3)$, 즉 3차원 회전과 이동을 묶는 강체 변환이라 하자. $\mathbf T_i=I\otimes T_i$는 그 $4\times4$ 동차 변환을 특징 채널 네 개씩에 적용한다. 카메라 채널의 질의 $q_i$, 키 $k_j$, 값 $w_j$는 다음처럼 결합된다. [원문 식 (2)](https://arxiv.org/pdf/2612.06207v1#page=5)

$$
\ell_{ij}=q_i^\top\mathbf T_i\mathbf T_j^{-1}k_j,\qquad
o_i=\mathbf T_i\sum_j\alpha_{ij}\mathbf T_j^{-1}w_j .
\tag{2}
$$

오른쪽부터 읽으면 $\mathbf T_j^{-1}$은 $j$의 좌표를 공통 좌표로 되돌리고 $\mathbf T_i$는 그것을 $i$의 광선 좌표로 가져온다. 값도 공통 좌표에서 가중 평균한 뒤 $i$ 좌표로 돌린다. 여덟 헤드 각각의 나머지 절반은 이미지 평면의 RoPE를 사용한다. $\alpha_{ij}$는 두 절반의 점수를 합한 소프트맥스 가중치다. 텍스트는 카메라 분기에서 제외하고 UCPE의 절대 방향 입력은 생략한다. [원문 식 (2), pp. 5–6](https://arxiv.org/pdf/2612.06207v1#page=6)

$$
x\leftarrow x+g_{\mathrm{attn}}\odot
\big[\operatorname{Attn}(\hat h)+W_o\,\mathcal C(\hat h;\{T_i\})\big].
\tag{3}
$$

$\hat h$는 변조된 블록 입력, $g_{\mathrm{attn}}$은 게이트, $\odot$은 원소별 곱이다. 카메라 어텐션 $\mathcal C$의 출력 투영 $W_o$가 0으로 초기화되므로, 학습을 시작할 때 카메라 분기의 출력은 0이다. 기존 경로 $\operatorname{Attn}$은 광선 변환을 직접 입력받지 않는다. [원문 식 (3)](https://arxiv.org/pdf/2612.06207v1#page=6)

**학습 목표.** 깨끗한 목표 $z_0$에서 잡음 $\epsilon$으로 잇는 선분 $z_\sigma=z_0+\sigma(\epsilon-z_0)$을 미분하면 $\partial_\sigma z_\sigma=\epsilon-z_0$다. 예측 속도 $v_\theta$를 그 차이에 맞춘다. 조건 $y$에는 텍스트, 깨끗한 기준, 카메라가 들어가며 손실은 목표에만 계산한다. 생성은 큰 $\sigma$에서 작은 $\sigma$로 진행한다. [원문 식 (4)](https://arxiv.org/pdf/2612.06207v1#page=6) · [Flow Matching](https://arxiv.org/abs/2210.02747)

$$
\mathcal L=\mathbb E_{z_0,\epsilon,\sigma}
\big\|v_\theta(z_\sigma,\sigma,y)-(\epsilon-z_0)\big\|^2 .
\tag{4}
$$

<details class="review-background">
<summary><span>보충 설명: 노이즈 이동과 학습 표본</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

원문은 균등하게 뽑은 $\xi\in[0,1]$을 $\sigma=s\xi/(1+(s-1)\xi)$로 옮긴다. **리뷰 보충 유도.** $\sigma>u$를 풀면 $\xi>u/[s-(s-1)u]$다. 균등분포에서는 오른쪽 구간 길이가 확률이다.

$$
\Pr(\sigma>u)=1-\frac{u}{s-(s-1)u}.
$$

$u=0.9$라면 $s=1$에서 10%, $s=5$에서 약 35.7%, $s=12$에서 약 57.1%다. 논문은 $256^2$에서 5, $768^2$에서 12를 쓴다. 높은 해상도에서는 시점 단서가 더 강한 노이즈까지 남는다는 것이 저자의 선택 근거다. [원문 §3.1](https://arxiv.org/pdf/2612.06207v1#page=6) · [노이즈 이동 원전](https://arxiv.org/abs/2403.03206)

</div>
</details>

## 리뷰 해석과 남은 질문

**리뷰 해석.** 배치 비교는 같은 동결 모델에서 시간 위치의 효과를 보여 준다. 시간 0에서는 위치 좌표가 겹치고 연속 슬롯은 사전학습에서 네 프레임을 담던 자리다. 두 조건은 서로 다른 방식으로 사전학습의 배치에서 벗어난다. 다른 압축 구조에서도 각 모델이 원래 쓰던 단일 프레임 위치를 찾아 같은 이득이 반복되는지 확인하면 이 설계 원칙의 적용 범위를 가늠할 수 있다.

## 출처와 읽은 범위

[Diffusion-Based View Synthesis Revisited v1, §1–§3.1, pp. 1–6](https://arxiv.org/pdf/2612.06207v1) · [저자 프로젝트와 데모](https://phai-lab.github.io/ViewNext/). 그림 1–4는 저자 제출 도판을 WebP로 변환했다. 수치는 논문 보고값이다.

[arXiv 배포 라이선스](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)는 arXiv의 배포 권한을 정한다. 그림은 이 리뷰의 해당 분석에서 출처를 밝혀 인용했다.
