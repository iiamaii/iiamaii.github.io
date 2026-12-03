---
title: '[2/4] MemRSI: 학습과 자기 개선'
description: 공유 상태 후보 비교부터 보상·토큰 업데이트·수정안 채택·연산별 기여 배분까지 수식과 예제로 연결한다.
date: '2026-12-04'
publishedAt: '2026-12-04T07:23:32+09:00'
updatedAt: '2026-12-04T07:31:54+09:00'
topics:
- 에이전트 기억
- 강화학습
- 자기 개선
- 다중모달 학습
visibility: public
lang: ko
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
thumbnailAlt: 고정 학습과 정책·하니스의 재귀적 갱신을 비교한 논문 그림 1
---

MemRSI의 학습은 같은 과거 기억에서 여러 쓰기 후보를 비교한 뒤, 현재 정책의 실패에 맞춰 보상과 업데이트 절차를 다시 설계하는 두 단계로 이루어진다. Mem-Gallery의 9B 관리자 실험에서 고정 절차 학습의 85.62점은 네 번의 채택된 수정을 거쳐 88.03점이 됐다. **리뷰 해석.** 핵심은 점수의 증가만이 아니라, 어느 기억 연산이 미래 답변에 기여했는지 더 세밀하게 가르치는 방향으로 수정이 진행됐다는 데 있다. [원문 §3.2–3.3, 표 7](https://arxiv.org/pdf/2611.36706v1#page=23)

이 편은 원문 §3.2–3.3, 알고리즘 1, 부록 A.3–A.4와 E의 수정 제안 프롬프트를 다룬다. 기억 환경은 [[1/4] MemRSI: 기억과 학습 환경](/reviews/memrsi-memory/), 성능과 실패는 [[3/4] MemRSI: 기억 품질과 실패](/reviews/memrsi-quality/), 수정의 실제 비교는 [[4/4] MemRSI: 전이와 진화의 검증](/reviews/memrsi-evolution/)에 연결된다.

## 3.2. 기억 정책 학습 (Memory Policy Learning)

관리자(memory manager)는 세션과 기존 기억을 보고 기억 연산의 묶음인 트랜잭션(transaction)을 생성한다. 정책은 $\pi_\theta$, 세션은 $s_t$, 이전 기억은 $\mathcal M_{t-1}$로 쓴다. 답변 에이전트(answer agent)는 동결하고 기억을 만드는 관리자만 학습한다.

### 먼저 실행 가능한 행동을 가르친다

지도 미세조정(supervised fine-tuning, SFT)은 교사의 올바른 트랜잭션을 따라 하게 한다. Gemini 3.1 Pro가 환경의 연산·층·출처 형식에 맞는 시범을 만들며, Mem-Gallery에서는 여섯 대화의 검수된 트랜잭션 69개로 세 에포크를 학습하고 일곱 번째 대화는 따로 둔다. 저랭크 적응(Low-Rank Adaptation, LoRA)의 랭크는 16, 스케일은 32다. [부록 A.3, p.19](https://arxiv.org/pdf/2611.36706v1#page=19)

**리뷰 보충 유도.** 교사 트랜잭션의 토큰을 $a_1^*,\ldots,a_L^*$, 세션·기억으로 이루어진 입력을 $x$라 하자. 자기회귀 생성 확률을 토큰별로 분해하면

$$
\pi_\theta(a^*\mid x)
=\prod_{\ell=1}^{L}
\pi_\theta(a_\ell^*\mid x,a_{<\ell}^*).
$$

이 확률을 높이는 것은 다음 음의 로그우도를 줄이는 것과 같다.

$$
\mathcal L_{\mathrm{SFT}}(\theta)
=-\mathbb E_{(x,a^*)}
\sum_{\ell=1}^{L}
\log\pi_\theta(a_\ell^*\mid x,a_{<\ell}^*).
$$

원문은 트랜잭션 토큰만 손실에 넣고 세션과 기억 프롬프트는 제외한다고 설명한다. 위 식은 그 설명을 풀어 쓴 것이며 원문에 별도 번호가 있는 식은 아니다. SFT가 가르치는 것은 주로 실행 형식과 시범 행동이다. 나중 질문에 가장 유용한 기억을 쓰는지는 별도의 결과 중심 학습이 필요하다.

### 같은 과거에서 후보들을 비교한다

강화학습(reinforcement learning, RL) 단계는 그룹 상대 정책 최적화(Group Relative Policy Optimization, GRPO)를 세션 단위로 적용한다. 논문의 변형은 상태 조건부 그룹 상대 정책 최적화(State-Conditioned GRPO, SC-GRPO)다. 원문 식 (4)는 후보 $j=1,\ldots,G$에 대해

$$
\begin{aligned}
a_t^{(j)}&\sim\pi_\theta(\cdot\mid s_t,\mathcal M_{t-1}),\\
\mathcal M_t^{(j)}
&=\operatorname{Execute}(\mathcal M_{t-1},a_t^{(j)})
\end{aligned}
$$

로 쓴다. 각 후보는 같은 과거를 공유하지만 **기억의 사본은 따로** 받는다. 한 후보의 편집이 다른 후보의 입력을 바꾸면 현재 결정만 비교할 수 없기 때문이다. 실제 학습에서는 세션마다 온도 1로 후보 8개를 만들며, 앞선 세션의 기억은 탐욕적 생성으로 구성하고 에포크 사이에 새로 만든다. [원문 식 (4), 부록 A.3](https://arxiv.org/pdf/2611.36706v1#page=7)

**설명용 예제.** 어떤 후보는 이전 세션에서 사용자의 주소를 이미 저장했고 다른 후보는 저장하지 않았다면, 이번 세션 뒤의 주소 질문 점수 차이는 이번 편집만의 효과가 아니다. SC-GRPO는 같은 이전 기억을 복제해 이번 쓰기의 차이에 비교를 집중한다.

이 아이디어는 [Memory-R2 §3.3](https://arxiv.org/html/2605.21768v1#S3.SS3)의 공유 중간 상태 재시도와 연결된다. 다만 전체 대화를 처음부터 샘플링하는 것 자체가 일반적인 정책 학습에서 금지되는 것은 아니다. **리뷰 해석.** 여기서의 장점은 세션별 결정의 기여를 비교할 때 앞선 편집 차이가 끼어드는 문제를 줄이는 데 있다. 이를 모든 장기 정책 경사 추정량이 잘못됐다는 보편 명제로 확대하면 안 된다.

### 학습 보상과 정식 평가 점수는 다르다

세션 $t$의 평가 질문 집합을 $\mathcal Q_t$라 한다. 질문은 **마지막 지지 단서가 등장한 세션**에 배정하고 관리자에게 보여 주지 않는다. 후보 기억을 고정 검색기와 답변자로 읽은 결과를 보상으로 쓴다. 원문 식 (5)는

$$
R_j=R_{\mathrm{QA},j}-R_{\mathrm{fmt},j}
+\lambda_{\mathrm{img}}R_{\mathrm{img},j}
$$

이다. 질문 답변(question answering, QA) 품질인 $R_{\mathrm{QA}}$를 높이고, 잘못된 형식에 대한 비용 $R_{\mathrm{fmt}}$를 뺀다. $R_{\mathrm{img}}$는 선택적인 시각 기록 보상으로, 비슷한 이미지 사이에서 원본을 식별할 만큼 설명이 충실한지 본다. $\lambda_{\mathrm{img}}$가 그 비중이다. 원문은 이 항을 선택 사항으로 정의하므로 모든 실험에서 같은 값으로 적용됐다고 가정하지 않는다. [원문 식 (5), p.7](https://arxiv.org/pdf/2611.36706v1#page=7)

부록 A.3의 기본 결과 보상은 답변의 토큰 F1에 0.85, 범주 균형 답변 품질에 0.15의 가중치를 준다. F1은 정밀도(precision)와 재현율(recall)의 조화평균이다. 여기에 출력 잘림, 중복 연산, 종료 토큰(end-of-sequence token, EOS) 누락, 과도한 길이, 잘못된 이미지 참조, 필요한 답변 개체 누락 등을 벌점으로 반영한다. 복구된 무효 쓰기는 유효성 검사로 양의 이점을 받지 못하게 한다. 각 벌점 계수와 시각 항의 전 실험 설정을 완전히 재구성할 상세 수치까지는 제시되지 않는다. [부록 A.3](https://arxiv.org/pdf/2611.36706v1#page=19)

정식 평가의 주 지표는 별도 동결 판정 모델의 5단계 점수다. 학습 보상의 F1과 같은 지표가 아니다. 학습 중 답변은 추론 모드를 끄고 최대 256토큰으로 생성하지만, 정식 평가는 고정된 더 긴 답변 절차를 쓴다. 이 차이가 있어 내부 보상 상승만으로 최종 기억 품질 개선을 판정하지 않는다.

또한 $\mathcal M_t$를 $\mathcal Q_t$로 평가하는 것은 최종 기억 $\mathcal M_T$의 효용에 대한 세션별 대리 목적(surrogate objective)이다. 지금 유용한 항목이 나중 수정 때문에 사라질 수 있다는 문제가 남는다.

### 보상을 이점으로 바꾸는 과정

원문 식 (6)은 같은 그룹의 평균과 표준편차로 보상을 정규화한다.

$$
\bar R=\frac1G\sum_{j=1}^{G}R_j,
\qquad
A_j=\frac{R_j-\bar R}
{\operatorname{std}(R_{1:G})+\epsilon}.
$$

이점(advantage) $A_j$는 이 후보가 같은 조건의 다른 후보보다 얼마나 좋았는지 나타낸다. $\epsilon>0$은 0으로 나누는 일을 막는 작은 수다. 원래 보상이 양수여도 평균보다 낮으면 음의 이점을 받는다. 모든 후보의 보상이 같으면 이 방식의 비교 신호는 0이다.

**설명용 예제.** 모집단 표준편차를 사용하는 단순 예에서 보상이 $(0.2,0.4,0.6,0.8)$이면 평균은 $0.5$, 표준편차는 $\sqrt{0.05}$다. $\epsilon$을 무시했을 때

$$
(A_1,A_2,A_3,A_4)
\approx(-1.342,-0.447,0.447,1.342).
$$

높은 점수를 낸 뒤쪽 후보를 상대적으로 더 생성하도록 학습한다. 이 예제의 표준편차 규약은 설명을 위한 것이며, 원문은 분모의 표본·모집단 구현 규약까지 명시하지 않는다.

### 토큰 확률을 어떻게 갱신하는가

원문은 $A_j$를 트랜잭션의 모든 토큰에 주고, 클리핑된 GRPO 목적식과 쿨백–라이블러 발산(Kullback–Leibler divergence, KL divergence) 규제를 쓴다고 설명한다. 전체 목적식을 다시 인쇄하지 않으므로, 아래에는 [GRPO 원전 §4.1의 식 (3)](https://arxiv.org/html/2402.03300v3#S4.SS1)에 기반한 **대표적인 토큰 단위 표현**을 보인다.

후보 $j$의 $\ell$번째 토큰을 $y_{j,\ell}$, 그 직전 문맥을 $h_{j,\ell}$, 샘플을 만든 이전 정책을 $\pi_{\mathrm{old}}$라 하자. 확률 비율은

$$
\rho_{j,\ell}(\theta)
=\frac{\pi_\theta(y_{j,\ell}\mid h_{j,\ell})}
{\pi_{\mathrm{old}}(y_{j,\ell}\mid h_{j,\ell})}.
$$

길이 $L_j$인 후보를 같은 비중으로 평균 내는 대표 목적식은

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

이다. $\varepsilon_c$는 클리핑 폭으로 앞선 분모 안정화 수 $\epsilon$과 구분하기 위해 붙인 보조 첨자다. $\mathcal K_{j,\ell}$는 참조 정책과의 KL 규제 항이다. 원문 부록은 $\beta=0.03$이며 참조 정책을 **각 라운드 시작 정책**으로 둔다고 명시한다. 위의 길이 평균·세부 KL 추정 방식은 GRPO를 이해하기 위한 대표형이며, 공개된 MemRSI 구현의 모든 토큰 가중치와 같다고 단정하는 식이 아니다.

$A_j>0$이면 해당 토큰의 확률을 높이는 방향이 유리하다. 다만 비율이 $1+\varepsilon_c$를 넘으면 클리핑된 항이 선택돼 이 부분의 추가 이득이 제한된다. $A_j<0$에서는 확률을 낮추는 방향을 선호하되 비율이 $1-\varepsilon_c$ 아래로 내려갈 때 감소 이득을 제한한다. 이것은 업데이트를 완전히 일정 거리 안에 가두는 수학적 보장이 아니라, 과도한 변화에 대한 대리 목적의 유인을 줄이는 장치다.

<details class="review-background">
<summary><span>보충 설명: 답변 점수로 쓰기 토큰을 학습할 수 있는 이유</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

점수 $R(a)$를 토큰에 대해 직접 미분할 수 없어도 확률적 정책의 기대 보상을 미분할 수 있다. 유한한 행동 공간에서, 보상이 $\theta$에 직접 의존하지 않고 관련 확률이 양수라고 하자. $x$를 고정한 설명용 계산은

$$
\begin{aligned}
\nabla_\theta\mathbb E_{a\sim\pi_\theta}[R(a)]
&=\sum_a R(a)\nabla_\theta\pi_\theta(a\mid x)\\
&=\sum_a\pi_\theta(a\mid x)R(a)
\nabla_\theta\log\pi_\theta(a\mid x)\\
&=\mathbb E[R(a)\nabla_\theta\log\pi_\theta(a\mid x)].
\end{aligned}
$$

토큰 확률의 곱에 로그를 취하면 합이므로

$$
\nabla_\theta\log\pi_\theta(a\mid x)
=\sum_\ell\nabla_\theta
\log\pi_\theta(a_\ell\mid x,a_{<\ell}).
$$

결과가 좋았던 전체 쓰기의 토큰 확률을 올릴 수 있는 이유다. 다만 그 쓰기에 불필요한 연산이 섞여 있어도 같은 점수를 받는 문제가 생긴다. GRPO의 그룹 정규화·클리핑은 이 기본 계산에서 더 나아간 대리 학습 규칙이며, 정규화된 유한 표본 이점이 항상 이 기대 보상 경사의 불편 추정량이라는 뜻은 아니다. [GRPO 원전 §4.1](https://arxiv.org/html/2402.03300v3#S4.SS1)

</div>
</details>

## 3.3. 정책–하니스의 재귀적 진화 (Recursive Policy–Harness Evolution)

### 함께 바뀌는 것은 무엇인가

고정 초기 하니스 $H_0$에서 학습한 정책을 $E_0$라 한다. 이후의 하니스는 세 구성요소로 나눈다.

$$
H=(H^{\mathrm{mem}},H^{\mathrm{sig}},H^{\mathrm{opt}}).
$$

| 구성요소 | 바꿀 수 있는 내용 | 구별할 질문 |
| --- | --- | --- |
| $H^{\mathrm{mem}}$ | 기억 구성과 검색 | 무엇을 어떻게 저장하고 읽는가? |
| $H^{\mathrm{sig}}$ | 평가할 결과와 보상 | 무엇이 좋았다고 측정하는가? |
| $H^{\mathrm{opt}}$ | 이점 배분과 규제·업데이트 | 측정 결과를 어느 결정의 학습에 쓰는가? |

원문 식 (7)은 하니스 $H$에서 $B$번의 최적화 업데이트를 하는 연산을

$$
\theta'=\mathcal U_H^{(B)}(\theta)
$$

로 정의한다. $\mathcal U$는 기억 저장소가 아니라 **학습 연산**이다. 특정 수정을 평가할 때는 그 수정을 적용한 뒤 같은 업데이트 예산만큼 더 배워야 한다. [원문 §3.3, pp.7–8](https://arxiv.org/pdf/2611.36706v1#page=7)

### 진단에서 실행 가능한 후보로

라운드 $k$의 진단 보고서 $\mathcal D_k$는 학습 통계와 함께, 노출된 기억→쓰기 연산→이전 버전→원관측의 연결을 담는다. 현재 관리자가 이 보고서와 현재 하니스를 보고 하나의 수정을 제안한다. 원문 식 (8)은

$$
r_k\sim\pi_{\theta_k}(\cdot\mid\mathcal D_k,H_k),
\qquad H'_k=H_k\oplus r_k
$$

이다. 여기서 $r_k$는 보상 $R_j$와 다른 **수정안**이며 $\oplus$는 수정 적용을 뜻한다. 제안 프롬프트는 여러 아이디어 목록이 아니라 하나의 제한되고 검증 가능한 인과 가설을 요구한다. 현재 관리자 모델이 제안자 역할도 맡되, 기억 쓰기와 수정 제안은 서로 다른 프롬프트와 입력을 사용한다. [부록 E](https://arxiv.org/pdf/2611.36706v1#page=28)

수정안은 의도한 연산에서 실제로 작동하는지, 유한한 학습 신호를 만드는지 검사한다. 실패하면 학습을 시작하지 않는다. 부록 A.4는 코딩 보조를 통한 추적 정렬·수치·보존 검사 수정을 별도로 기록한다고 설명한다. 따라서 모델의 제안과 실행 검증, 구현 보조까지 포함된 실험이며, 모든 코드 수정이 외부 도움 없이 완전자율로 이루어졌다고 표현하지 않는다.

### 학습 후 효용으로 채택한다

검증 점수를 $V$라고 하면 원문 식 (9)은

$$
\Delta V_k(r_k)
=V\!\left(\mathcal U_{H_k\oplus r_k}^{(B)}(\theta_k)\right)
-V(\theta_k)
$$

이다. **수정 직후의 보상**이 아니라 **수정된 절차로 더 학습한 정책의 기억 품질**을 본다. 읽기 경로는 고정한다. 학습 보상을 계산할 때 검색기를 유리하게 바꾼 것만으로는 이 검증을 통과할 수 없어야 하기 때문이다.

추가 학습한 정책을 $\theta'_k$라 할 때 원문 식 (10)은

$$
(\theta_{k+1},H_{k+1})=
\begin{cases}
(\theta'_k,H'_k),&\Delta V_k(r_k)>0,\\
(\theta_k,H_k),&\text{그 밖의 경우}
\end{cases}
$$

로 쓴다. 알고리즘 1의 순서는 진단→하나의 수정 제안→실행 검사→정해진 예산으로 학습→고정 검증→쌍의 채택 또는 보류다. 거절된 후보 때문에 부모 정책이나 하니스를 바꾸지 않는다. $k$는 시도 라운드, $E_i$의 $i$는 **채택된 수정 횟수**이므로 같은 번호 체계가 아니다. [원문 식 (9)–(10), 알고리즘 1, p.8](https://arxiv.org/pdf/2611.36706v1#page=8)

9B 탐색의 완결된 후보 하나는 10업데이트, 샘플 경로 640개를 사용한다. 업데이트마다 8그룹×8후보다. 채택 경로의 첫 두 수정은 각각 학습률 $10^{-5}$와 $2\times10^{-6}$, 이후 탐색은 $10^{-6}$을 사용한다. 따라서 업데이트 예산을 맞췄다는 말이 모든 후보의 모든 하이퍼파라미터를 동일하게 했다는 뜻은 아니다. [부록 A.3–A.4, p.19](https://arxiv.org/pdf/2611.36706v1#page=19)

<details class="review-background">
<summary><span>보충 설명: 검증 점수의 단조 증가가 일반화 보장은 아닌 이유</span><span class="review-background-toggle" aria-hidden="true"></span></summary>
<div class="review-background-body">

같은 결정적 평가 $V$로 양의 차이만 채택하면 기록된 $V(\theta_{k+1})\ge V(\theta_k)$는 채택 규칙으로부터 바로 따른다. 하지만 관심 대상인 새로운 대화 분포의 효용 $V_*$와 개발 점수는 다르다. 설명을 위해

$$
V(\theta)=V_*(\theta)+e(\theta)
$$

로 나누면, 양의 관측 차이는 실제 개선과 평가 오차 차이의 합이다. 같은 개발문을 반복해서 보며 후보를 고를수록 그 표본에 유리한 후보를 선택할 수 있다.

논문도 정책 학습에서 제외한 네 대화의 426질문을 반복 재사용하므로 이 문턱을 개발 신호라고 명시한다. 이 규칙은 새로운 대화에서의 단조 개선, 통계적 유의성, 전역 최적해로의 수렴을 증명하지 않는다. 별도 미관측 데이터의 전이와 추가 학습 통제를 함께 봐야 한다. [원문 식 (10) 아래, 부록 A.4](https://arxiv.org/pdf/2611.36706v1#page=19)

</div>
</details>

### 연산을 하나 빼면 무엇이 달라지는가

실제로 채택된 수정은 기억 구조보다 **성과 기여 배분(credit assignment)**을 세밀하게 만드는 쪽으로 진행된다. 이때 성과 기여란 외부 출처의 저자 크레디트가 아니라, 답변 개선의 학습 신호를 어떤 쓰기 결정에 줄지 뜻한다.

**리뷰 보충 유도.** 한 트랜잭션의 연산 집합을 $a$, 그중 $i$번째 연산을 뺀 것을 $a_{-i}$라 하자. 고정 질문·검색·답변 규칙 아래의 효용을 설명용 함수 $U$로 쓴다. 연산 하나를 제외한 재실행(leave-one-action-out replay)은 다음 차이를 측정한다.

$$
\Delta_i^{\mathrm{local}}
=U(\operatorname{Execute}(\mathcal M_{t-1},a))
-U(\operatorname{Execute}(\mathcal M_{t-1},a_{-i})).
$$

$\Delta_i>0$이면 그 연산을 없앴을 때 효용이 떨어졌다는 뜻이다. 채택된 $E_2$는 즉시 기억에서의 차이를 최종 기억에서의 차이로 바꾼다. 원문의 변화를 같은 보조 기호로 표현하면

$$
\Delta_i^{\mathrm{final}}
=U(\mathcal M_T)-U(\mathcal M_T^{(-i)})
$$

이다. $\mathcal M_T^{(-i)}$는 해당 연산을 제거하고 정해진 후속 실행을 재생한 최종 기억이다. 원문은 제한된 실행기 재생(bounded executor replay)을 쓴다고 설명하며, 위 두 식은 그 차이를 보여 주는 해설용 정의다. 세부 재생 범위나 모든 무효 의존성의 복구 규칙까지 지정한 공식 구현 명세는 아니다. [원문 §4.4, 부록 A.4](https://arxiv.org/pdf/2611.36706v1#page=13)

첫 쓰기의 진가가 몇 세션 뒤 드러나는 경우를 생각하면 최종 기억 평가가 왜 필요한지 알 수 있다. 나중에 비교할 화면의 이름을 지금 정확히 저장하는 행동은 당장 질문이 없으면 낮게 평가되지만, 미래 질문에서는 필요한 화면을 찾게 해 준다.

이 차이는 한 연산의 보편적인 인과 기여를 완전히 분해한 값은 아니다. 두 연산이 같은 내용을 중복 저장하면 하나를 빼도 다른 하나가 남아 각각의 삭제 효과가 0일 수 있다. 두 연산이 함께 있어야 답할 수 있으면 각각을 뺄 때 모두 큰 손실이 나기도 한다. 또한 제거 후의 기억에서 후속 정책을 다시 샘플링하는 것과, 기존 후속 연산을 재생하는 것은 다르다.

### 기여 보존은 경사의 보존과 다르다

부록 A.4의 원문 식 (11)은 연산 또는 연산 구간의 기여를 학습 이점으로 바꾸는 신호 배분기(credit router)를 정의한다.

$$
\begin{aligned}
\widetilde A_{1:n}
&=C_H\!\left(A_g,\operatorname{Seg}_H(a_{1:n}),\Delta_{1:n}\right),\\
\sum_i\widetilde A_i&=A_g.
\end{aligned}
$$

$A_g$는 트랜잭션이 받은 그룹 상대 이점, $\operatorname{Seg}_H$는 연산을 구간으로 묶는 규칙이다. 원문은 이 식에서 $a_{1:n}$을 한 트랜잭션 안의 연산열로 쓰며, 앞의 세션별 $a_t$와 인덱스의 역할이 다르다. $\Delta_i$는 재생으로 측정한 기여다. 근거 있는 재생 결과가 없는 구간은 0을 받으며, 작동 여부·유한 값·지원 마스크·이점 총합 보존을 학습 전에 검사한다. [부록 A.4, 식 (11), p.20](https://arxiv.org/pdf/2611.36706v1#page=20)

**설명용 예제.** 이점이 $A_g=0.6$이고 근거가 있는 두 구간의 양의 기여 비율이 $3:1$이라면 $(0.45,0.15,0)$처럼 나누면 총합은 $0.6$이다. 이것은 보존 조건의 예시일 뿐 원문 배분기의 실제 수식이 아니다. 부호가 섞이거나 지원 구간이 하나도 없을 때의 모든 처리까지 이 예시로 대신할 수 없다.

합을 보존해도 각 구간의 토큰에 주는 학습 방향은 달라진다. 구간별 로그확률 기울기를 $g_i$라 하면

$$
\sum_i\widetilde A_i=A_g
\quad\not\Rightarrow\quad
\sum_i\widetilde A_i g_i=A_g\sum_i g_i.
$$

오히려 다른 구간을 다르게 학습시키는 것이 목적이다. 이 보존 검사는 신호의 임의 증폭을 점검하는 조건이지, 원래 기대 보상의 경사를 정확히 보존하거나 모든 연산의 진정한 기여를 계산했다는 증명이 아니다.

**리뷰 해석.** MemRSI는 새로운 수렴 정리를 제시하는 이론 논문이 아니다. 같은 상태의 후보 비교, 미래 결과를 보는 재생, 검증된 신호 재배분을 조합한 경험적 학습 프레임워크다. 실제로 어떤 수정이 유효했고 어느 통제가 이를 뒷받침하는지는 [4편의 검증](/reviews/memrsi-evolution/#44-정책하니스의-재귀적-진화-recursive-policyharness-evolution-rq3)으로 이어진다.

## 출처와 읽은 범위

- [MemRSI, arXiv:2611.36706v1](https://arxiv.org/abs/2611.36706v1), 최초 공개 2026-11-26, 검토일 2026-12-03. §3.2–3.3·알고리즘 1·부록 A.3–A.4·E의 해당 부분과 수식 (4)–(11)을 다룬다.
- 배경 원전은 [DeepSeekMath §4.1](https://arxiv.org/html/2402.03300v3#S4.SS1), [Memory-R2 §3.3](https://arxiv.org/html/2605.21768v1#S3.SS3)을 참고한다. 원문에 없는 목적식 전개와 수치 예제는 리뷰 보충이다.
- 썸네일은 [저자 프로젝트 페이지](https://litong-liu.github.io/MemRSI/)에서 제공하는 원문 그림 1이다. [논문 1쪽](https://arxiv.org/pdf/2611.36706v1#page=1).
- 신경망 학습 재현이나 형식적 증명 인증은 수행하지 않았다.
