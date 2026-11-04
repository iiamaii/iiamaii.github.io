---
title: '[2/5] Platonic: 좋은 관측 쌍의 원리'
description: 장면과 무관한 변이가 표현 차원을 차지하는 원리와 데이터·관측 쌍이 정렬을 결정하는 정리를 유도한다.
date: '2026-11-04'
publishedAt: '2026-11-04T20:22:01+09:00'
updatedAt: '2026-11-04T20:22:01+09:00'
topics:
- self-supervised learning
- representation learning
- joint embedding predictive architectures
- multimodal learning
visibility: public
lang: ko
translationKey: platonic-jepa-views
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

공동 임베딩 예측 구조(Joint-Embedding Predictive Architecture, JEPA)에서 같은 장면을 설명하는 서로 다른 문장을 양성 쌍(positive pair)으로 삼으면, 한 문장의 표현 방식보다 장면 자체를 보존하도록 학습할 수 있다. 이 논문은 장면과 무관한 변이에 표현 차원을 쓰면 회전으로도 제거할 수 없는 정렬 오차가 생긴다는 하한을 제시한다. **리뷰 해석.** 이 결과는 관측 쌍의 품질을 “얼마나 강하게 변형했는가”보다 “무엇을 공유하게 했는가”로 판단하게 만든다.

이 편은 원문 §2.3과 부록 A.4의 정리 3·4 및 명제 3을 설명한다. 필요한 스펙트럼 해와 정렬 상한은 [[1/5] Platonic: 표현 일치의 조건](/reviews/platonic-jepa-conditions/), 실제 검증은 [[3/5] Platonic: 다음 토큰과 통제 실험](/reviews/platonic-jepa-experiments/)으로 연결된다.

## 2.3. 좋은 관측 쌍과 나쁜 관측 쌍 (Good-View and Bad-View JEPAs)

JEPA는 양성 쌍(positive pair)의 표현을 일치시키면서 표현 붕괴를 막는다. 이 절은 좋은 관측 쌍(good views)과 나쁜 관측 쌍(bad views)의 차이를 모형화한다. 여기서 좋고 나쁨은 **서로 다른 데이터 종류의 표현을 맞추는 목적**에 관한 이름이다.

### 상태와 관측 고유의 변이를 분리하기

세계 상태 $z\in\mathcal Z$에 확률 $p(z)$가 있고, 데이터 종류 $m$의 관측은

$$
x=g_m(z,\nu),\qquad \nu\sim q_m
$$

로 주어진다. $\nu$는 장면 외의 관측 고유 변이(nuisance)다. 문장의 어휘·말투, 사진의 시점·조명이 예다. 모형에서는 $z$와 $\nu$가 독립이며, $g_m$은 $(z,\nu)$에 대해 단사다. 한 상태에 여러 관측이 생기지만, 각 관측에서 상태와 변이를 구별할 수는 있다고 가정한다.

좋은 관측 쌍은 관련 상태 $(z,z')\sim\pi$를 뽑은 후 변이 $\nu,\nu'$를 독립적으로 다시 뽑는다. 나쁜 관측 쌍은 **한 관측**을 두 번 변형하므로 그 관측의 말투나 시점을 함께 보존하기 쉽다. 예를 들어 같은 장면의 서로 다른 사람이 쓴 두 설명과, 한 설명의 앞뒤 구간은 공유하는 정보가 다르다. [원문 §2.3](https://arxiv.org/html/2610.39302v1#S2.SS3)

[![좋은 관측·약한 변형·강한 변형·다음 토큰 예측이 연결하는 문장 관계](/assets/platonic-jepa/figure-3.svg)](/assets/platonic-jepa/figure-3.svg)

*그림 3. 초록 선은 장면 안의 연결, 빨간 선은 장면 사이로 새는 연결이다. 약한 변형은 같은 장면 안에서도 연결을 드물게 만들 수 있고, 강한 변형은 서로 다른 장면까지 섞을 수 있다. 연결을 무조건 많이 만드는 것과 올바른 상태 관계를 만드는 것은 다르다. 그림을 누르면 큰 이미지로 볼 수 있다.*

### 정리 3: 변이를 담은 표현에는 정렬 오차가 남는다

인코더 $f$는 관측 분포에서 평균 0, 공분산 $\boldsymbol I_k$로 백색화(whitening)되어 있다고 하자. 상태를 알 때 예측할 수 있는 표현은 $\mathbb E[f(x)\mid z]$다. 그 공분산과 장면 설명 비율(scene-explained fraction)을 정의한다.

$$
\boldsymbol C_f=\operatorname{Cov}(\mathbb E[f(x)\mid z]),
\qquad
\rho(f)=\frac{\operatorname{tr}\boldsymbol C_f^{1/2}}{k}.
$$

$\rho$는 단순한 설명 분산 비율 $\operatorname{tr}(\boldsymbol C_f)/k$과 다르다. 각 고유값의 **제곱근**을 평균내며, $0\le\rho\le1$이다.

정리 3, 원문 식 (4)는 같은 상태의 두 관측이 상태를 조건으로 독립일 때

$$
\min_{\boldsymbol Q\in\mathrm O(k)}
\mathbb E\|\boldsymbol Qf_1(x_1)-f_2(x_2)\|^2
\ge2k\big(1-\min_m\rho(f_m)\big)
$$

라고 한다. $\mathrm O(k)$는 $k$차원 직교 행렬의 집합이며 반사도 포함한다. 한쪽이 장면을 충분히 담더라도 다른 쪽이 고유 변이에 차원을 쓰면 전체 정렬이 제한된다. 또 $\rho(f)=1$인 것은 $f(x)$가 거의 확실하게 $z$만의 함수인 것과 동치다. [원문 정리 3, 부록 A.4](https://arxiv.org/html/2610.39302v1#A1.SS4)

#### 증명 1단계: 최선의 회전과 교차 공분산

$\boldsymbol\Sigma=\mathbb E[f_1(x_1)f_2(x_2)^\top]$라 두면

$$
\begin{aligned}
\mathbb E\|\boldsymbol Qf_1-f_2\|^2
&=2k-2\operatorname{tr}(\boldsymbol Q\boldsymbol\Sigma),\\
\min_{\boldsymbol Q}\mathbb E\|\boldsymbol Qf_1-f_2\|^2
&=2k-2\|\boldsymbol\Sigma\|_*.
\end{aligned}
$$

$\|\boldsymbol\Sigma\|_*$는 특잇값을 모두 더한 핵 노름(nuclear norm)이다. 직교 Procrustes 최적화가 교차 공분산의 특잇값 합을 최대한 회수한다는 뜻이다.

#### 증명 2단계: 서로 독립인 변이는 교차 공분산에 기여하지 않는다

$u(z)=\mathbb E[f_1\mid z]$, $w(z)=\mathbb E[f_2\mid z]$라 쓰자. 조건부 독립으로

$$
\boldsymbol\Sigma
=\mathbb E_z\left[
\mathbb E[f_1\mid z]\mathbb E[f_2\mid z]^\top\right]
=\mathbb E_z[u(z)w(z)^\top].
$$

두 관측에서 우연히 달라지는 어휘나 시점 자체는 이 평균에서 상쇄된다. 전체 공분산의 법칙(law of total covariance)은

$$
\boldsymbol I_k
=\boldsymbol C_f+\mathbb E_z\operatorname{Cov}(f(x)\mid z)
$$

를 준다. 그러므로 $0\preceq\boldsymbol C_f\preceq\boldsymbol I_k$이다. $A\preceq B$는 $B-A$가 모든 방향에서 음이 아닌 이차형식을 갖는다는 뜻이다.

#### 증명 3단계: 공유 가능한 크기에 상한을 씌운다

원문은 의사역행렬(pseudoinverse)을 이용해 상태 평균들을 백색화한다. $\boldsymbol C_i=\boldsymbol C_{f_i}$라 쓰면

$$
\widetilde u=(\boldsymbol C_1^{1/2})^+u,
\quad
\widetilde w=(\boldsymbol C_2^{1/2})^+w,
\quad
\boldsymbol R=\mathbb E[\widetilde u\widetilde w^\top]
$$

로 둘 수 있다. 분산 0인 방향에서는 $u,w$도 0이므로, 역행렬이 없는 경우에도

$$
\boldsymbol\Sigma
=\boldsymbol C_1^{1/2}\boldsymbol R\boldsymbol C_2^{1/2}
$$

가 성립한다. 코시–슈바르츠 부등식(Cauchy–Schwarz inequality)으로 단위 벡터 $a,b$에 대해

$$
|a^\top\boldsymbol Rb|
\le\sqrt{\mathbb E(a^\top\widetilde u)^2}
   \sqrt{\mathbb E(b^\top\widetilde w)^2}\le1
$$

이므로 $\|\boldsymbol R\|_{\mathrm{op}}\le1$이다. 여기서 $\|\cdot\|_{\mathrm{op}}$는 연산자 노름이다.

특잇값에 대한 곱 노름 부등식을 적용하면

$$
\begin{aligned}
\|\boldsymbol\Sigma\|_*
&\le\|\boldsymbol C_1^{1/2}\|_*
\|\boldsymbol R\|_{\mathrm{op}}
\|\boldsymbol C_2^{1/2}\|_{\mathrm{op}}\\
&\le\operatorname{tr}\boldsymbol C_1^{1/2}=k\rho(f_1).
\end{aligned}
$$

역할을 바꾸면 $k\rho(f_2)$도 상한이다. 이를 $2k-2\|\boldsymbol\Sigma\|_*$에 대입하면 정리 3을 얻는다. 이 곱 부등식은 Schatten 노름의 Hölder 부등식(Schatten Hölder inequality) 중 핵 노름 하나와 연산자 노름 둘을 사용하는 경우다.

#### 증명 4단계: 비율 1의 의미

$\boldsymbol C_f$의 고유값은 0과 1 사이이므로, 제곱근의 합이 $k$이려면 모든 고유값이 1이어야 한다. 전체 공분산 분해에서 조건부 공분산의 평균이 0이 되고, 같은 상태 안에서 표현이 더 이상 변하지 않는다. 따라서 표현은 상태만의 함수다.

**설명용 예제.** $k=4$일 때 상태 방향 3개와 장면 밖 변이 방향 1개를 단위 분산으로 담으면 $\boldsymbol C_f$의 고유값은 $(1,1,1,0)$이다. $\rho=3/4$이고 최선의 제곱 정렬 오차도 적어도 $2$다. 상태 정보가 일부 남아 있다는 사실과 모든 표현 방향을 정렬할 수 있다는 사실은 구별된다.

### 명제 3: 좋은 관측은 왜 변이를 버리는가

제곱거리 손실과 백색화 제약의 최적해는 양성 쌍 연산자의 상위 비상수 고유함수를 선택한다. 좋은 관측에서는 상태 관계 $\pi$와 독립 변이 분포가 분리된다.

$$
\pi_{\mathrm{good}}((z,\nu),(z',\nu'))
=\pi(z,z')q_m(\nu)q_m(\nu').
$$

그 조건부 평균 연산자는

$$
T_{\mathrm{good}}=T_\pi\otimes J_m
$$

이다. $J_m$은 변이를 평균내어 상수로 보내는 연산자다. $T_\pi$의 상태 고유함수 $\phi_i(z)$는 고유값 $\mu_i$를 유지하고, 변이의 평균 0 방향은 고유값 0을 얻는다. 따라서

$$
\mu_k>\max(\mu_{k+1},0)
$$

이면 선택되는 $k$개 방향은 모두 상태 방향이다. 최적해는 $\boldsymbol Q\boldsymbol\Phi_\pi(z)$이고 $\rho=1$이다. 같은 $\pi$를 사용하는 여러 데이터 종류의 표현도 각자 하나의 직교 행렬로 일치한다.

여기서 추가된 $\mu_k>0$이 중요하다. 상태의 고유값이 음수이면 고유값 0인 변이 방향이 그보다 먼저 선택될 수 있다. [원문 명제 3의 정식 진술](https://arxiv.org/html/2610.39302v1#A1.SS4)

### 나쁜 관측은 언제 변이를 선택하는가

원문은 상태와 변이를 독립적으로 변형하는 경우를 분석한다. 상태의 변형 행렬을 $\boldsymbol A$, 변이의 변형 행렬을 $\boldsymbol B_m$으로 두고, 둘은 각각 분포 $p,q_m$을 보존한다고 가정한다. 한 관측에서 두 변형을 독립적으로 생성하면

$$
T_{\mathrm{bad}}
=(\boldsymbol A^*\boldsymbol A)
\otimes(\boldsymbol B_m^*\boldsymbol B_m).
$$

$^*$는 가중 내적에서의 수반(adjoint)이다. 예를 들어 $\boldsymbol A^*=\boldsymbol D_p^{-1}\boldsymbol A^\top\boldsymbol D_p$다. 두 변형이 같은 원관측을 공유하는 결합행렬 $\boldsymbol A^\top\boldsymbol D_p\boldsymbol A$를 주변확률로 나누면 이 연산자가 나온다.

두 요인의 고유값을 $1=\alpha_0\ge\alpha_1\ge\cdots\ge0$, $1=\beta_0\ge\beta_1\ge\cdots\ge0$라 하면 전체 고유값과 고유함수는

$$
\alpha_i\beta_j,
\qquad \psi_i(z)\chi_j(\nu)
$$

이다. $j=0$이면 순수 상태 방향이고, $j\ge1$이면 조건부 평균이 0인 변이 관련 방향이다.

상위 $k$개 비상수 고유값 뒤에 간격이 있고, 그 안에서 $j\ge1$인 방향이 $r$개 선택되었다고 하자. 이때

$$
\rho(f)=1-\frac rk,
\qquad
\min_{\boldsymbol Q}\mathbb E\|\boldsymbol Qf-f_{\mathrm{other}}\|^2\ge2r.
$$

순수 상태 방향의 $k$번째 고유값은 $\alpha_k$, 변이 관련 방향의 최대 고유값은 $\alpha_0\beta_1=\beta_1$이다. 따라서 간격 가정 아래에서

$$
r\ge1\quad\Longleftrightarrow\quad\beta_1>\alpha_k.
$$

강한 변이가 무조건 나쁜 것이 아니다. 변형 후 두 관측에 남는 말투·시점의 상관이, 보존해야 할 상태 방향의 상관보다 높으면 그 변이가 표현 차원을 차지한다는 결과다. 변이를 완전히 보존하면 고유값이 반복되어 간격 가정이 깨질 수도 있다. 원문은 이 극단에서 상태보다 변이만 선택되는 별도 경우도 설명한다.

### 정리 4: 데이터와 관측 쌍이 유도하는 세계 커널

실제 변형은 상태와 변이에 깔끔하게 분리되지 않는다. 같은 장면의 여러 설명을 잘랐을 때 같은 단어가 남는지는 데이터의 내용과 밀도에 달려 있다. 정리 4는 이를 더 일반적인 관측 쌍 분포로 표현한다.

관측의 분포를 $\omega_m(x)>0$, 관측이 가리키는 상태를 $s_m(x)$라 하자. 대칭 양성 쌍 분포 $W_m(x,x')$의 두 주변분포는 $\omega_m$이다. 유도된 세계 커널(induced world kernel)은

$$
\pi_{W_m}(z,z')
=\sum_{x:s_m(x)=z}\sum_{x':s_m(x')=z'}W_m(x,x')
$$

이다. 어떤 상태에서 어떤 상태로 실제 학습 쌍이 연결되는지 합한 것이다.

조건부 평균 $Ph=\mathbb E[h(x)\mid s_m(x)]$는 관측 함수를 상태만의 함수로 투영한다. 나머지 $(I-P)h$는 같은 상태 안에서 평균이 0인 변이다. 이 두 공간에 대해 연산자를 블록으로 쓰면

$$
T_{W_m}=
\begin{pmatrix}
PT_{W_m}P&PT_{W_m}(I-P)\\
(I-P)T_{W_m}P&(I-P)T_{W_m}(I-P)
\end{pmatrix}.
$$

왼쪽 위는 세계 커널, 오른쪽 아래는 변이의 보존, 나머지 두 블록은 상태와 변이의 혼합이다.

정확한 상한을 위해 다음 양을 정의한다. 힐베르트–슈미트 노름(Hilbert–Schmidt norm, HS norm)은 이 유한차원 가중 공간을 직교 좌표로 옮기면 행렬의 프로베니우스 노름이다.

$$
\begin{aligned}
\eta_m&=\lambda_{\max}\big((I-P)T_{W_m}(I-P)\big|_{\operatorname{range}(I-P)}\big),\\
\varepsilon_m&=\|(I-P)T_{W_m}P\|_{\mathrm{op}},\\
\varepsilon_m^{\mathrm{HS}}&=\|(I-P)T_{W_m}P\|_{\mathrm{HS}}.
\end{aligned}
$$

$\eta_m$은 변이가 유지되는 최대 정도, $\varepsilon_m$과 $\varepsilon_m^{\mathrm{HS}}$는 상태와 변이가 섞이는 크기다.

세계 커널의 비상수 고유값을 $\mu_i$라 하고

$$
\delta_m=\mu_k-\max(\mu_{k+1},\eta_m)>0
$$

라고 하자. 정리 4의 정식 결론은 관측에서 학습한 스펙트럼 표현이 세계 커널의 스펙트럼 표현에 가깝다는 것이다.

$$
\begin{aligned}
&\min_{\boldsymbol O\in\mathrm O(k)}
\|f_m-\boldsymbol O\boldsymbol\Phi^{(m)}\circ s_m\|_{L^2(\omega_m)}
\le\tau_m,\\
&\tau_m=\frac{2\sqrt2}{\delta_m}
\min\big(\sqrt{k}\varepsilon_m,\sqrt2\varepsilon_m^{\mathrm{HS}}\big),\\
&\operatorname{tr}\boldsymbol C_{f_m}\ge k-\tau_m^2.
\end{aligned}
$$

$L^2(\omega_m)$ 노름은 관측 분포에서 평균낸 벡터 제곱길이의 제곱근이다. 상태마다 관측 하나뿐이라 변이 공간이 없으면 원문은 $\eta_m=-\infty$로 둔다. [원문 부록 A.4, 정리 4](https://arxiv.org/html/2610.39302v1#A1.SS4)

#### 증명: 블록 분리 → 섭동 → 정렬

**첫 단계.** 상태 함수 $a\circ s_m$를 연산자 양쪽에 넣으면

$$
\langle a\circ s_m,T_{W_m}(a'\circ s_m)\rangle_{\omega_m}
=\langle a,T_{\pi_{W_m}}a'\rangle_p.
$$

관측 쌍을 같은 상태 쌍별로 합하면 세계 커널 정의가 되기 때문이다. 따라서 왼쪽 위 블록은 세계 커널 연산자와 동일한 고유값을 갖는다.

**둘째 단계.** 비대각 블록을 제거한 연산자를 $T_0$, 제거한 부분을 $F$라 쓰면

$$
\begin{aligned}
T_0&=PT_WP+(I-P)T_W(I-P),\\
F&=(I-P)T_WP+PT_W(I-P),\\
T_W&=T_0+F.
\end{aligned}
$$

$\delta_m>0$이면 $T_0$의 상위 $k$개 비상수 방향은 상태 공간에 있다. 두 비대각 블록이 서로 수반이므로

$$
\|F\|_{\mathrm{op}}=\varepsilon_m,
\qquad
\|F\|_{\mathrm{HS}}=\sqrt2\varepsilon_m^{\mathrm{HS}}.
$$

상태 공간과 변이 공간을 섞는 부분을 작은 섭동(perturbation)으로 보고, [고유공간 섭동 상한](/reviews/platonic-jepa-conditions/)을 적용하면 $\tau_m$을 얻는다. 기준 연산자는 $T_0$, 바뀐 연산자는 $T_W$다.

**셋째 단계.** 목표 표현 $\boldsymbol\Phi^{(m)}\circ s_m$에는 변이가 없으므로

$$
\|(I-P)f_m\|_{L^2}\le\tau_m,
\quad
\|Pf_m\|_{L^2}^2
=k-\|(I-P)f_m\|_{L^2}^2\ge k-\tau_m^2.
$$

이것이 상태가 설명하는 분산의 하한이다.

**넷째 단계.** 두 세계 커널의 최선의 정렬 거리를 $d$라 하고, 두 실제 인코더 사이의 최선의 거리와 비교한다. 각 인코더를 세계 표현과 잔차로 분리한 뒤 삼각부등식을 양방향으로 쓰면 원문 식 (5)를 얻는다.

$$
\left|
\min_{\boldsymbol Q\in\mathrm O(k)}
\left(\mathbb E\|f_1(x_1)-\boldsymbol Qf_2(x_2)\|^2\right)^{1/2}
-d\right|\le\tau_1+\tau_2.
$$

원문 정식 진술에서 이 부분은 같은 상태를 공유하고 올바른 조건부 주변분포를 갖는 어떤 결합에도 성립한다. 정리 3의 하한과 달리 두 변이 사이의 조건부 독립은 필요하지 않다. $d$ 자체는 두 유도 세계 커널의 차이에 대한 정리 2로 제어한다.

### 데이터가 많아져도 잘못된 연결은 남는다

좋은 관측은 $\pi_W=\pi$, 상태·변이 혼합 $\varepsilon=0$을 설계로 만든다. 반면 한 관측의 변형만 사용하는 경우에는 서로 다른 관측의 변형 결과가 얼마나 겹치는지가 중요해진다. 데이터가 드물면 같은 상태 안에서도 연결이 끊기고, 데이터가 많아지면 겹침이 연쇄적으로 이어질 수 있다. 너무 강한 변형은 다른 상태까지 연결한다.

[![표본 수와 변형 범위에 따른 합성 세계의 정렬](/assets/platonic-jepa/figure-4.svg)](/assets/platonic-jepa/figure-4.svg)

*그림 4. 가로축은 상태당 표본 수 $N$, 세로축은 변형이 연결하는 범위 $\Delta$이며 둘 다 로그 눈금이다. 흰 실선은 정렬 0.9, 점선은 한 상수를 맞춘 $\Delta\propto\log N/N$이다. 맨 위 띠의 좋은 관측은 이 합성 구성에서 항상 정확히 정렬된다.*

합성 세계는 5개 클래스에 각 6개 상태를 두며, 상태당 표본의 간격과 변형 범위를 바꾼다. 약한 변형은 표본 수가 늘면 연결을 회복한다. 너무 강한 변형은 클래스 사이를 섞어 약 0.95에서 제한되고, 클래스가 붙어 있는 혼합 데이터에서는 나쁜 관측의 정렬이 약 0.89로 제한된다. 원문 그림 12는 같은 현상을 표본 수에 따른 곡선으로 보여 준다. $\log N/N$은 이 선 위 표본의 최대 빈틈에 대응하는 척도이며, 일반 텍스트 학습의 보편적인 표본 복잡도 정리로 제시된 것은 아니다. [원문 그림 4·12](https://arxiv.org/html/2610.39302v1#S2.F4)

[![상태당 관측 수를 늘릴 때 분리된 데이터와 혼합 데이터의 정렬 차이](/assets/platonic-jepa/figure-12.svg)](/assets/platonic-jepa/figure-12.svg)

*그림 12. 가로축은 상태당 관측 수의 로그 눈금, 세로축은 두 스펙트럼 해의 평균 정준상관(mean canonical correlation)이며 1이면 직교 변환까지 일치한다. 왼쪽은 클래스가 떨어져 있는 데이터, 오른쪽은 클래스가 겹치는 데이터다. 선은 5회 표집의 평균, 띠는 범위다.*

그림 4가 변형 범위와 표본 수를 함께 움직였다면, 그림 12는 세 변형 범위 $\Delta=0.005,0.08,1$을 고정해 표본 수의 영향을 보여 준다. 왼쪽의 약한 변형은 드문 관측에서 연결을 잃지만 표본이 늘면 정렬을 회복한다. 강한 변형은 처음부터 다른 클래스를 섞어 표본을 늘려도 손실이 남는다. 오른쪽에서는 같은 변형이 클래스 경계를 넘기 쉬워 나쁜 관측의 정렬 한계가 더 낮다. 좋은 관측의 파란 선은 두 데이터 구성 모두에서 1을 유지한다. [원문 그림 12](https://arxiv.org/html/2610.39302v1#A3.F12)

## 리뷰 해석과 남은 질문

**리뷰 해석.** 정리 3은 이미 얻은 표현이 변이를 얼마나 담았는지에서 출발하는 하한이고, 명제 3은 어떤 관측 쌍이 그 변이를 선택하게 하는지 설명한다. 정리 4는 둘의 중간을 메운다. 실제 관측 쌍이 만드는 세계 커널과 상태·변이의 혼합을 분리해, 데이터의 종류와 양이 왜 함께 중요한지 밝힌다.

**리뷰 해석.** 좋은 관측이라는 명칭에는 상태를 적절히 정의하고 같은 상태의 관측을 모을 수 있다는 전제가 들어간다. 동영상의 서로 다른 프레임에 실제 사건 변화가 있거나, 두 설명이 서로 다른 대상을 생략하면 독립적인 변이 재표집 모형에서 벗어날 수 있다. 상태 정의와 관측 그룹의 정확도가 후속 연구의 중요한 검증 대상이다.

**리뷰 해석.** 카메라 시점처럼 정렬에서는 변이인 정보가 행동 예측에는 필요할 수 있다. 따라서 모든 표현에서 변이를 지우기보다, 공통 의미를 담는 부분과 관측 고유 정보를 담는 부분을 구분하는 설계가 이 이론에서 이어지는 연구 질문이다.

## 출처와 읽은 범위

- 원문: Randall Balestriero, Yann LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*. 최초 공개 2026-10-29, v1, 검토일 2026-11-04. [공식 원문](https://arxiv.org/abs/2610.39302v1)
- 범위: §2.3, 부록 A.4·A.6, 부록 C의 합성 세계 실험. 앞선 스펙트럼 정리는 [[1/5] Platonic: 표현 일치의 조건](/reviews/platonic-jepa-conditions/)에서 설명한다.
- 그림: 대표 그림 1, 본문 그림 3·4·12, 원문 v1, [크리에이티브 커먼즈 저작자표시 4.0(Creative Commons Attribution 4.0, CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). 그림 3은 원문 p.6의 그림 영역을 발췌하고 나머지는 저자 그림 원본을 확장 가능 벡터 그래픽(Scalable Vector Graphics, SVG)로 변환했다. 원래 글자·선·축을 보존했다.
- 확인하지 않은 것: 대규모 학습 재현, 자연 데이터에서의 상태·변이 분해에 대한 직접적인 인과 검증.
