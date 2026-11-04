---
title: '[1/5] Platonic: 표현 일치의 조건'
description: 같은 양성 쌍이 독립적으로 학습한 표현을 일치시키는 이유를 스펙트럼 해와 정리의 가정부터 설명한다.
date: '2026-11-04'
publishedAt: '2026-11-04T20:22:02+09:00'
updatedAt: '2026-11-04T20:22:02+09:00'
topics:
- self-supervised learning
- representation learning
- joint embedding predictive architectures
- multimodal learning
visibility: public
lang: ko
translationKey: platonic-jepa-conditions
paperTitle: Proving and Improving the Platonic Representation Hypothesis with JEPAs
year: 2026
paperUrl: https://arxiv.org/abs/2610.39302v1
paperPublishedDate: '2026-10-29'
authors:
- Randall Balestriero
- Yann LeCun
thumbnail: /assets/platonic-jepa/figure-1.svg
thumbnailAlt: 같은 장면의 독립 관측으로 학습한 표현의 회전 정렬과 표본 효율을 설명하는 논문 그림 1
---

이 논문은 서로 다른 데이터 종류로 따로 학습한 모델도, 같은 세계 상태들을 같은 방식으로 연결하면 하나의 직교 변환(orthogonal transformation)으로 일치하는 표현을 얻는다는 충분조건을 제시한다. 백색화(whitening) 제약과 고유값 간격(eigengap) 아래에서는 그 조건을 실제 최적해까지 연결한다. **리뷰 해석.** 가장 설득력 있는 기여는 표현의 수렴이라는 관찰을, 어떤 관측 쌍으로 학습할지에 관한 설계 문제로 바꾼 데 있다.

이 편은 원문 §1–2.2와 부록 A.1–A.3을 다룬다. 이어지는 글은 [[2/5] Platonic: 좋은 관측 쌍의 원리](/reviews/platonic-jepa-views/), [[3/5] Platonic: 다음 토큰과 통제 실험](/reviews/platonic-jepa-experiments/), [[4/5] Platonic: 규모와 표본 효율](/reviews/platonic-jepa-scaling/), [[5/5] Platonic: 정렬에서 응용으로](/reviews/platonic-jepa-applications/) 순서다.

## 1. 서론 (Introduction)

플라톤적 표현 가설(Platonic Representation Hypothesis, PRH)은 이미지와 언어처럼 서로 다른 데이터 종류, 즉 모달리티(modality)로 학습한 모델들이 규모가 커질수록 비슷한 세계의 구조를 표현한다는 가설이다. 예를 들어 이미지 모델에서 가까운 두 장면이 언어 모델의 설명 공간에서도 가까워지는 현상을 말한다. [Huh 등, 2024의 §2와 §3.1](https://proceedings.mlr.press/v235/huh24a.html)은 이를 모델 간 이웃 관계의 유사성으로 관측했다.

이 논문은 공동 임베딩 예측 구조(Joint-Embedding Predictive Architecture, JEPA)를 분석한다. 두 입력을 표현 벡터로 바꾸어 서로 가깝게 만들되, 모든 입력이 같은 벡터가 되는 표현 붕괴(representation collapse)를 막는 구조다. 분석 대상에서는 두 표현 사이의 예측기를 항등 함수로 둔다. 행동을 조건으로 미래 표현을 예측하는 일반적인 월드 모델까지 같은 정리가 적용되는 것은 아니다.

논문의 질문은 다음과 같다. 이미지 인코더와 텍스트 인코더가 서로의 입력을 보지 않아도, 무엇을 같은 것으로 취급하며 학습하면 결과를 맞출 수 있는가? 저자의 답은 **양성 쌍(positive pair)이 연결하는 세계 상태의 관계**다. 양성 쌍은 학습 중 서로 일치하도록 요구하는 두 관측을 뜻한다.

[![같은 장면의 관측 쌍으로 학습한 표현과 표본 효율을 보여 주는 논문 그림 1](/assets/platonic-jepa/figure-1.svg)](/assets/platonic-jepa/figure-1.svg)

*그림 1. 왼쪽은 같은 세계를 이미지와 문장으로 관측하고 각 모델을 별도로 학습하는 구조다. 오른쪽은 학습 중 처리한 표본 수와 표현 정렬의 관계다. 이 편에서는 왼쪽의 이론을 설명하며, 오른쪽의 42배 비교는 [[4/5] Platonic: 규모와 표본 효율](/reviews/platonic-jepa-scaling/)에서 조건과 함께 분석한다. 그림을 누르면 큰 이미지로 볼 수 있다.*

## 2. 공통 양성 쌍이 표현의 일치를 만드는 이유 (Shared Positives Provably Make Representations Platonic)

### 2.1. 플라톤적 표현 정리 (The Platonic Representation Theorem)

#### 세계·관측·목표식

유한한 세계 상태의 집합을 $\mathcal Z$, 상태의 확률을 $p(z)>0$라 하자. 데이터 종류 $m$은 상태를 $x=g_m(z)$로 관측한다. 이때 $g_m$은 서로 다른 상태를 구별하는 단사 함수(injective function)다. 관측에서 원래 상태를 되찾을 수 있다는 가정이다.

양성 쌍의 두 상태 $(z,z')$는 대칭 결합분포(symmetric joint distribution) $\pi_m$에서 뽑는다. 두 주변분포(marginal distribution)는 모두 $p$다. 따라서 한쪽 입력만 자주 나오는 식으로 학습 분포가 달라지지 않는다. 인코더 $f:\mathcal X_m\to\mathbb R^k$의 목적식은 원문 식 (1)이다.

$$
\mathcal L_m(f)
=\mathbb E_{(z,z')\sim\pi_m}
\ell\big(f(g_m(z)),f(g_m(z'))\big)+\Omega(f).
$$

$\ell$은 예측·일치 손실이며, $\Omega$는 붕괴 방지 항이다. $\Omega$는 표현값의 분포에만 의존한다. 두 항 모두 직교 변환에 불변이다. 직교 행렬의 집합은

$$
\mathrm O(k)=\{\boldsymbol Q\in\mathbb R^{k\times k}:
\boldsymbol Q^\top\boldsymbol Q=\boldsymbol I_k\}
$$

이며, 논문이 부르는 회전(rotation)은 반사도 포함하는 이 집합 전체다. 예를 들어 모든 벡터의 좌우를 함께 뒤집어도 쌍 사이의 거리와 내적은 유지된다.

#### 보조정리 1: 관측은 좌표만 바꾼다

세계 위의 표현을 $h=f\circ g_m$으로 두면

$$
\mathcal L_m(f)=\mathcal L_{\pi_m}(h),
\qquad
\mathcal L_\pi(h)
=\mathbb E_\pi\ell(h(z),h(z'))+\Omega(h).
$$

왜 같은 최적화 문제가 되는지 순서대로 보자.

1. $g_m$이 단사이므로 실제 관측 집합 $g_m(\mathcal Z)$에서 역함수 $g_m^{-1}$가 존재한다.
2. 임의의 $h$에는 $f=h\circ g_m^{-1}$가 대응한다. 반대로 임의의 $f$에는 $h=f\circ g_m$이 대응한다.
3. 양성 쌍의 표현값은 두 표현에서 완전히 같다. $f(g_m(z))=h(z)$이기 때문이다.
4. 단일 표현의 분포도 같다. 따라서 분포에만 의존하는 $\Omega$까지 같다.

이 논증은 관측의 형태가 픽셀인지 토큰인지에 의존하지 않는다. 다만 분석에서는 관측 집합 위의 모든 함수를 허용한다. 제한된 신경망 구조의 표현력과 학습 도달성은 별개의 문제다. [원문 §2.1, 부록 A.2 보조정리 1](https://arxiv.org/html/2610.39302v1#A1.SS2)

#### 정리 1: 최적해가 하나의 직교 궤도(orthogonal orbit)라면 표현이 일치한다

$M\ge2$개 데이터 종류가 같은 $\pi$를 사용하고, 세계 위 목표식의 최적해들이 어떤 $h^\star$의 직교 변환들로만 이루어져 있다고 하자. 그러면 모든 데이터 종류의 모든 최적 인코더에 대해

$$
f_m^\star\circ g_m=\boldsymbol Q_mh^\star,
\qquad \boldsymbol Q_m\in\mathrm O(k)
$$

가 성립한다. 이것이 원문 식 (2)다. 두 데이터 종류 사이에서는

$$
f_m^\star(g_m(z))
=\boldsymbol Q_m\boldsymbol Q_{m'}^\top
f_{m'}^\star(g_{m'}(z))
$$

가 모든 상태 $z$에서 성립한다. 표본마다 다른 변환을 쓰는 것이 아니라 **하나의 행렬**로 전체 표현을 맞춘다.

증명은 보조정리 1을 적용하면 끝난다. 각 $f_m^\star\circ g_m$은 같은 목표식의 최적해이고, 가정에 따라 모두 같은 직교 궤도에 속한다. 따라서 남는 핵심은 “그러한 유일성은 언제 실제로 성립하는가?”다. 이를 명제 1이 설명한다. [원문 정리 1](https://arxiv.org/html/2610.39302v1#S2.SS1)

#### 명제 1: 백색화한 제곱오차의 해는 스펙트럼 임베딩(spectral embedding)이다

일치 손실을 $\ell(a,b)=\|a-b\|^2$로 두고, 붕괴 방지 항을 다음의 강한 제약으로 둔다.

$$
\mathbb E_ph=0,
\qquad
\mathbb E_phh^\top=\boldsymbol I_k.
$$

중심화(centering)는 평균을 0으로, 백색화(whitening)는 공분산을 단위행렬로 만드는 것이다. 이 제약은 모든 상태를 동일한 벡터로 보내는 해를 배제한다.

양성 쌍의 확률행렬과 정규화한 행렬을 정의하자.

$$
\boldsymbol\Pi_{zz'}=\pi(z,z'),\qquad
\boldsymbol D=\operatorname{diag}(p),\qquad
\boldsymbol K_\pi=\boldsymbol D^{-1/2}\boldsymbol\Pi\boldsymbol D^{-1/2}.
$$

$\boldsymbol K_\pi$는 대칭이다. 고유값과 단위 고유벡터를 $1=\mu_0\ge\mu_1\ge\cdots$, $\boldsymbol v_0,\boldsymbol v_1,\ldots$라 쓰면 $\boldsymbol v_0=\boldsymbol D^{1/2}\mathbf1$을 택할 수 있다. 평균 0 조건은 이 상수 방향을 제외한다. 연결되지 않은 양성 그래프에서는 고유값 1이 여러 개일 수도 있다.

최적해를 유도하려면 조건부 평균 연산자

$$
(T_\pi a)(z)=\sum_{z'}\frac{\pi(z,z')}{p(z)}a(z')
$$

를 사용한다. 이는 $z$와 양성 쌍인 상태들의 함수값을 평균낸 것이다. 가중 내적을 $\langle a,b\rangle_p=\sum_zp(z)a(z)b(z)$로 정의하면, 대칭성으로 $T_\pi$는 자기수반(self-adjoint)이다. 즉 $\langle a,T_\pi b\rangle_p=\langle T_\pi a,b\rangle_p$이다.

**리뷰 보충 유도: 제곱거리에서 고유값 최적화까지.** 표현의 성분을 $h_j$라 하면

$$
\begin{aligned}
\mathbb E_\pi\|h(z)-h(z')\|^2
&=\mathbb E_p\|h(z)\|^2+\mathbb E_p\|h(z')\|^2
 -2\mathbb E_\pi h(z)^\top h(z')\\
&=2k-2\sum_{j=1}^k\langle h_j,T_\pi h_j\rangle_p.
\end{aligned}
$$

첫째 줄에서 두 주변분포가 같다는 조건을 사용했다. 둘째 줄에서 백색화로 각 성분의 분산이 1이라는 사실을 사용했다. 따라서 손실 최소화는 마지막 합을 최대화하는 것과 같다.

<details class="review-background">
<summary><span>보충 설명: Ky Fan 최대 원리가 왜 상위 고유방향을 선택하는가</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

자기수반 연산자의 직교 고유함수를 $\phi_i$라 하고 $h_j=\sum_{i\ge1}c_{ji}\phi_i$로 전개하자. 각 $h_j$가 서로 직교하는 단위 함수이면

$$
\sum_{j=1}^k\langle h_j,T_\pi h_j\rangle_p
=\sum_{i\ge1}\mu_i a_i,
\qquad a_i=\sum_{j=1}^kc_{ji}^2.
$$

직교성 때문에 $0\le a_i\le1$, $\sum_i a_i=k$이다. 총량 $k$를 각 고유값에 최대 1씩 배분하는 문제이므로, 큰 고유값 $k$개에 배분할 때 합이 최대다. 이것이 여기서 필요한 Ky Fan 최대 원리(Ky Fan maximum principle)다.

$$
\sum_{j=1}^k\langle h_j,T_\pi h_j\rangle_p
\le\sum_{i=1}^k\mu_i.
$$

$\mu_k>\mu_{k+1}$이면 선택되는 부분공간은 유일하다. 그 공간 안의 기저는 달라도 되므로 최적 함수 자체는 직교 변환만큼 자유롭다. 이 전개는 [원문 부록 A.2](https://arxiv.org/html/2610.39302v1#A1.SS2)가 사용하는 최대 원리의 유한차원 계산이다.

</div>
</details>

따라서 명제 1의 결론은

$$
\min\mathcal L_\pi=2\sum_{i=1}^k(1-\mu_i),
\qquad
h^\star=\boldsymbol Q\boldsymbol\Phi_\pi,
$$

$$
\boldsymbol\Phi_\pi(z)
=\frac{(v_1(z),\ldots,v_k(z))^\top}{\sqrt{p(z)}}.
$$

여기서 $1\le k<|\mathcal Z|$이고, 유일성을 위해 경계의 고유값 간격(eigengap) $\mu_k>\mu_{k+1}$이 필요하다. $k=|\mathcal Z|-1$이면 원문은 다음 고유값을 $-\infty$로 정의한다. 내부 고유값이 같더라도 선택된 전체 부분공간이 바뀌지 않으면 괜찮다. 선택할 방향과 버릴 방향의 경계가 겹치는 것이 문제다.

LeJEPA는 표현 분포 전체를 등방 가우스 분포(isotropic Gaussian distribution)에 가깝게 만드는 방식을 쓴다. 명제 1은 평균·공분산의 제약에 관한 결과다. 유한한 세계의 이산 분포가 연속 가우스 분포와 정확히 같을 수 없다는 점까지 고려하면, 이 명제를 실제 LeJEPA의 최적해 유일성 증명으로 그대로 대체할 수는 없다. [원문 명제 1과 §7의 한계](https://arxiv.org/html/2610.39302v1#S2.SS1)

### 2.2. 양성 쌍이 다를 때 (When Positives Differ)

#### 정리 2: 커널 차이가 정렬 오차의 상한을 준다

현실에서는 이미지와 텍스트의 양성 쌍이 완전히 같지 않다. 두 분포 $\pi_1,\pi_2$의 주변분포 $p$는 같다고 하자. 두 스펙트럼 임베딩 사이의 최선의 정렬 오차를 다음과 같이 측정한다.

$$
\min_{\boldsymbol Q\in\mathrm O(k)}
\left(\mathbb E_p
\|\boldsymbol\Phi_1(z)-\boldsymbol Q\boldsymbol\Phi_2(z)\|^2\right)^{1/2}.
$$

이는 제곱오차에 평균을 내고 제곱근을 취한 값이다. $\boldsymbol K_{\pi_2}$의 간격을 $\delta=\mu_k-\mu_{k+1}>0$라 하면 정리 2, 원문 식 (3)은

$$
\begin{aligned}
&\min_{\boldsymbol Q\in\mathrm O(k)}
\left(\mathbb E_p
\|\boldsymbol\Phi_1-\boldsymbol Q\boldsymbol\Phi_2\|^2\right)^{1/2}\\
&\quad\le\frac{2\sqrt2}{\delta}
\min\left(
\sqrt{k}\|\boldsymbol K_{\pi_1}-\boldsymbol K_{\pi_2}\|_2,
\|\boldsymbol K_{\pi_1}-\boldsymbol K_{\pi_2}\|_F
\right).
\end{aligned}
$$

$\|\cdot\|_2$는 행렬이 벡터를 늘리는 최대 비율인 연산자 노름(operator norm), $\|\cdot\|_F$는 원소 제곱합의 제곱근인 프로베니우스 노름(Frobenius norm)이다. 커널이 같으면 상한은 0이다. 같은 차이라도 고유값 간격이 작으면 부분공간이 쉽게 변해 상한이 커진다.

**리뷰 보충 유도: 가중 함수 오차를 행렬 오차로 바꾸기.** 고유벡터를 열로 쌓은 행렬을 $\boldsymbol V_m$이라 하자. 상태 $z$의 행은 $\sqrt{p(z)}\boldsymbol\Phi_m(z)^\top$이다. 따라서

$$
\mathbb E_p\|\boldsymbol\Phi_1-\boldsymbol Q\boldsymbol\Phi_2\|^2
=\|\boldsymbol V_1-\boldsymbol V_2\boldsymbol Q^\top\|_F^2.
$$

두 커널은 $\boldsymbol D^{1/2}\mathbf1$이라는 공통 고유벡터를 갖는다. 이 방향을 제외한 직교 여공간에서 상위 $k$개 방향에 [Yu–Wang–Samworth의 Davis–Kahan 변형, 정리 2, pp.3–4](https://arxiv.org/pdf/1405.0680#page=3)를 적용하면 위 상한을 얻는다. 원전의 상수 $2^{3/2}=2\sqrt2$와 분모의 고유값 간격을 그대로 사용한다. 첫 커널의 경계 고유값은 겹쳐도 된다. 필요한 간격은 기준으로 삼는 두 번째 커널에 있다.

<details class="review-background">
<summary><span>보충 설명: Davis–Kahan 정리와 부분공간의 각도</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

고유벡터는 부호가 바뀌어도 같은 방향이며, 고유값이 반복되면 기저 전체가 회전할 수 있다. 따라서 벡터 원소를 바로 비교하기보다, 두 기저가 만드는 부분공간의 주각(principal angle)을 비교한다. 두 직교 기저 행렬 사이 내적의 특잇값이 $\cos\theta_i$이다.

Yu 등의 결과는 기준 행렬의 선택된 고유값 묶음이 바깥과 $\delta$만큼 떨어져 있으면

$$
\|\sin\Theta\|_F
\le\frac{2}{\delta}
\min(\sqrt{k}\|E\|_2,\|E\|_F)
$$

라고 한다. 여기서 $E$는 두 행렬의 차이다. 최선의 기저 회전을 고르면

$$
\min_{\boldsymbol Q}\|\boldsymbol V_1-\boldsymbol V_2\boldsymbol Q\|_F^2
=2\sum_i(1-\cos\theta_i)
\le2\sum_i\sin^2\theta_i.
$$

마지막 부등식은 $0\le\cos\theta_i\le1$에서 $1-c\le1-c^2$이기 때문이다. 제곱근을 취하면 $\sqrt2$가 추가되어 논문의 $2\sqrt2/\delta$가 된다. 원전 정리의 가정과 상수는 [Yu 등, 정리 2](https://arxiv.org/pdf/1405.0680#page=3)에서 확인할 수 있다.

</div>
</details>

원문 그림 2는 공통 주변분포를 갖는 무작위 유한 세계 300개에서 이 상한을 확인한다. 상태 수는 8–39, 표현 차원은 1–5이며, 절반은 고유값 간격이 작은 군집 구조다. 모든 경우에 실제 오차가 상한 아래였고, 오차/상한의 최대 비율은 약 0.18이었다. 이는 해당 구성의 수치 확인이며, 신경망 훈련을 통한 정리의 재현 실험과는 구별된다. [원문 그림 2, 부록 A.6](https://arxiv.org/html/2610.39302v1#S2.F2)

[![무작위 유한 세계에서 이론적 상한과 실제 정렬 오차를 비교한 산점도](/assets/platonic-jepa/figure-2.svg)](/assets/platonic-jepa/figure-2.svg)

*그림 2. 가로축은 정리 2의 상한, 세로축은 최선의 회전 후 실제 오차이며 둘 다 로그 눈금이다. 점선은 오차와 상한이 같은 위치다. 파란 점은 무작위 세계, 주황 점은 간격이 작은 군집 세계를 나타낸다. 점들이 모두 점선 아래에 있어 상한을 만족함을 읽을 수 있다.*

#### 명제 2: 회전을 알아내려면 어떤 쌍이 필요한가

정리 1은 일치하는 회전의 존재를 보인다. 그 회전이 무엇인지까지 알려 주지는 않는다. 백색화한 표현 $u$에 임의의 직교 행렬 $\boldsymbol R$을 곱해도

$$
\mathbb E\boldsymbol Ru=0,\qquad
\mathbb E(\boldsymbol Ru)(\boldsymbol Ru)^\top
=\boldsymbol R\boldsymbol I_k\boldsymbol R^\top=\boldsymbol I_k
$$

이다. 따라서 짝 없는 두 데이터 집합의 평균·공분산만으로는 회전을 식별할 수 없다.

반면 정확한 짝의 표현을 열로 쌓아 $\boldsymbol X\in\mathbb R^{k\times n}$, $\boldsymbol Y=\boldsymbol Q\boldsymbol X$라 하자. $n\ge k$이고 $\boldsymbol X$의 $k$개 행이 선형 독립(linearly independent)이면

$$
\min_{\boldsymbol R\in\mathrm O(k)}
\|\boldsymbol Y-\boldsymbol R\boldsymbol X\|_F^2
$$

의 유일한 해는 $\boldsymbol Q$다. 오차 0인 다른 해가 있다면 $(\boldsymbol R-\boldsymbol Q)\boldsymbol X=0$이다. $\boldsymbol X$가 전체 공간을 생성하므로 $\boldsymbol R-\boldsymbol Q=0$이다. 단순히 쌍이 $k$개라는 사실보다, 그 벡터들이 $k$차원 공간을 빠짐없이 생성한다는 조건이 중요하다.

**리뷰 보충 유도: 실제 직교 Procrustes 해.** 위 오차를 전개하면

$$
\|\boldsymbol Y-\boldsymbol R\boldsymbol X\|_F^2
=\|\boldsymbol Y\|_F^2+\|\boldsymbol X\|_F^2
-2\operatorname{tr}(\boldsymbol R\boldsymbol X\boldsymbol Y^\top).
$$

$\boldsymbol Y\boldsymbol X^\top=\boldsymbol U\boldsymbol S\boldsymbol V^\top$로 특잇값 분해(singular value decomposition, SVD)하면 $\boldsymbol R=\boldsymbol U\boldsymbol V^\top$가 해다. 이 과정이 직교 Procrustes 문제(orthogonal Procrustes problem)다. 잡음이 있으면 더 많은 짝으로 잔차를 평균낼 수 있다. [원문 명제 2와 부록 A.3](https://arxiv.org/html/2610.39302v1#A1.SS3)

고차 통계와 점들의 비대칭적인 배치는 평균·공분산보다 많은 정보를 준다. 그래서 짝 없이 기하를 맞추는 후속 응용이 가능하다. 정확히 등방적인 연속 분포와 달리, 유한한 점들의 분포는 일반적으로 모든 회전에 불변이지 않다. 이 연결은 [[5/5] Platonic: 정렬에서 응용으로](/reviews/platonic-jepa-applications/)에서 다룬다.

## 리뷰 해석과 남은 질문

**리뷰 해석.** 정리 1의 논증은 간결하지만 유일성을 가정하는 단계와 이를 확보하는 단계를 분리해야 의미가 선명해진다. 좌표 변환 보조정리는 서로 다른 관측 문제를 하나의 세계 위 문제로 옮기고, 명제 1의 고유값 간격은 그 문제의 최적 부분공간을 고정한다. 두 요소를 함께 볼 때 학습 쌍의 설계가 표현의 기하를 결정한다는 결론이 나온다.

**리뷰 해석.** 아직 남는 것은 정보가 일부 사라지는 관측과 제한된 신경망의 학습이다. 두 상태가 같은 관측으로 합쳐지면 역함수가 없어 보조정리 1의 전제가 깨진다. 정리 2는 공통 상태 공간에서의 양성 커널 차이를 다루므로, 이러한 정보 손실을 일반적으로 해결한 정리는 아니다. 저자도 §6–7에서 이 범위를 구분한다.

**리뷰 해석.** 실제 실험의 서로 다른 표현 차원을 연결하는 행 직교 사각 행렬은 같은 차원의 $\mathrm O(k)$와도 구별해야 한다. 이론은 통제된 충분조건과 오차의 원인을 제공하고, 실험은 그 조건에서 유도한 설계가 얼마나 유용한지를 평가한다.

## 출처와 읽은 범위

- 원문: Randall Balestriero, Yann LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*. 최초 공개 2026-10-29, v1, 검토일 2026-11-04. [공식 원문](https://arxiv.org/abs/2610.39302v1)
- 범위: §1–2.2, 부록 A.1–A.3·A.6, §6–7의 관련 가정과 한계. 나머지는 시리즈의 해당 편에서 설명한다.
- 추가 출처: [Huh 등, 2024, §2와 §3.1](https://proceedings.mlr.press/v235/huh24a.html), [Yu 등, 정리 2](https://arxiv.org/pdf/1405.0680#page=3).
- 그림: 원문 v1 그림 1·2. [크리에이티브 커먼즈 저작자표시 4.0(Creative Commons Attribution 4.0, CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). 저자 원본 그림을 확장 가능 벡터 그래픽(Scalable Vector Graphics, SVG)로 변환하고 글자를 윤곽선으로 보존했다.
- 확인하지 않은 것: 대규모 신경망 학습 재현과 기계적 증명 인증.
