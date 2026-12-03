# 과제 5 · Offline RL과 CQL

고정 데이터로 Q-learning을 하면 기록에 없는 행동의 Q가 높아져도 직접 실행해 오류를 고칠 수 없다. 이 과제는 Pointmass의 TD 손실에 CQL 벌점을 더해 이런 과대평가를 억제한다. 성공적인 행동을 담은 Expert 데이터와 다양한 행동을 담은 Random 데이터를 비교하며, 행동의 품질과 coverage가 학습에 미치는 영향을 살펴본다.

## 1. 환경·데이터·코드의 연결

Pointmass 관측은 위치 $(y,x)$이고 행동은 정지·왼쪽·오른쪽·위·아래의 다섯 가지다. 목표에 도착하면 보상 1과 종료를 받고, 그 전에는 0을 받는다. Random 데이터는 100,000단계, Expert 데이터는 20,000단계다. `run_cql.py`가 환경과 데이터셋을 고르고, `cql_critic.py`의 `CQLCritic.update`가 학습 손실을 계산한다. `dqn_loss`는 이미 TD 손실과 현재 상태의 **모든 행동 Q** `qa_t_values: [B,5]`, 기록 행동의 Q `q_t_values: [B]`를 돌려준다.

## 2. CQL 손실을 코드로 읽기

데이터 $\mathcal D$의 한 전이를 $(s,a,r,s',d)$라 하자. $d=1$은 실제 종료, $\gamma$는 할인율, $\alpha\ge0$는 보수성 강도다. Online Q망의 파라미터를 $\theta$, 목표 계산에 쓰는 target 망의 파라미터를 $\bar\theta$라 하면 이산 행동 CQL의 손실은 다음과 같다. $b$는 가능한 행동을 순회하는 인덱스다.

$$
\begin{aligned}
L(\theta)&=\mathbb E_{\mathcal D}\left[(Q_\theta(s,a)-y)^2\right]
+\alpha\,\mathbb E_{\mathcal D}\left[\log\sum_b e^{Q_\theta(s,b)}-Q_\theta(s,a)\right],\\
y&=r+\gamma(1-d)Q_{\bar\theta}(s',\arg\max_bQ_\theta(s',b)).
\end{aligned}
$$

첫 항은 관측 전이의 Bellman 오차다. 두 번째 항은 같은 상태에서 전체 행동의 Q를 모아 기록 행동의 Q를 뺀다. $\alpha=0$이면 벌점이 사라져 Double-DQN 방식으로 TD 학습을 한다. 아래 코드는 `CQLCritic.update`의 유일한 TODO에 들어간다. 스타터가 입력을 tensor로 변환하고 행동을 `long`으로 바꾼 뒤 호출하므로 그대로 `dqn_loss`에 넘긴다.

```python
dqn_loss, qa_t_values, q_t_values = self.dqn_loss(
    ob_no, ac_na, next_ob_no, reward_n, terminal_n
)
q_t_logsumexp = torch.logsumexp(qa_t_values, dim=1)
cql_loss = (q_t_logsumexp - q_t_values).mean()
loss = dqn_loss + self.cql_alpha * cql_loss
```

`qa_t_values`의 열은 행동이고 행은 서로 다른 전이다. `dim=1`로 열을 모으면 `[B]`가 남아, `[B]`인 기록 행동 값과 행별로 뺄 수 있다. 이 계산에서 나온 변수는 뒤의 로깅에서도 쓴다. `CQL Loss`는 `cql_loss`, `Data q-values`는 `q_t_values`의 평균, `OOD q-values`는 **전체 행동**을 포함한 `q_t_logsumexp`의 평균이다. 스타터는 합산한 `loss`로 optimizer를 갱신하고 학습률 스케줄을 진행한다.

한 상태의 행동 Q가 `[2,0]`이고 기록된 행동의 Q가 2라면 벌점은 $\log(e^2+1)-2=\log(1+e^{-2})\approx0.127$이다. 기록된 행동의 Q가 0이면 $\log(e^2+1)\approx2.127$로 커진다. 같은 식을 $-\log\operatorname{softmax}(Q(s,\cdot))_a$로도 쓸 수 있다. 즉 기록된 행동에 비해 다른 행동을 높게 평가할수록 벌점이 커진다. 이 상대적 조정만으로 각 Q가 참값 이하가 되는 것은 아니다.

### 벌점의 미분이 알려 주는 방향

한 상태에서 각 행동의 출력값을 $q_b=Q_\theta(s,b)$, 기록된 행동을 $a$라 두자. CQL 항 $\ell=\log\sum_b e^{q_b}-q_a$를 $q_b$로 미분하면

$$
\frac{\partial\ell}{\partial q_b}
=\frac{e^{q_b}}{\sum_c e^{q_c}}-\mathbf1\{b=a\}
=\operatorname{softmax}(q)_b-\mathbf1\{b=a\}
$$

다. $\mathbf1\{b=a\}$는 기록 행동이면 1, 아니면 0이다. 경사 하강에서 기록 행동의 Q는 높아지고, 다른 행동의 Q는 현재 softmax 비중에 비례해 낮아지는 방향을 받는다. 데이터 행동이 여러 종류면 이 효과도 기록 빈도에 따라 평균된다. 따라서 CQL은 **출력값 사이의 상대적 크기**를 조정한다. TD 손실이 보상과 연결된 가치의 크기를 함께 정한다.

<details><summary>벌점이 양수이면 모든 Q값을 낮추는 것 아닐까?</summary><p>모든 행동 Q에 같은 상수 $k$를 더하면 $\log\sum_b e^{q_b+k}-(q_a+k)=\log\sum_b e^{q_b}-q_a$로 벌점이 그대로다. 전체 값을 낮추는 것만으로는 이 항을 줄일 수 없다. 데이터 행동보다 다른 행동을 얼마나 높게 평가했는지가 핵심이다.</p></details>

TD 목표 $y$는 고정하지만 CQL의 `q_t_values`에는 gradient가 필요하다. `detach()`하면 위 식의 $\mathbf1\{b=a\}$ 항이 빠져 기록 행동에도 Q를 낮추는 신호만 간다. 두 표본의 Q가 `[[2, 0], [2, 0]]`이고 기록 행동이 `[0, 1]`이면 두 벌점의 평균은 약 1.127이다. 빼기 직전 두 값이 모두 `[B]`인지도 확인하자. 기록 행동 값에 열 축이 남아 `[B,1]`이면 행마다 한 번 뺄 값이 `[B,B]`로 펼쳐진다.

## 3. Random과 Expert의 역설을 해석하기

Expert 데이터에는 좋은 경로가 많지만 그 밖의 행동은 거의 없을 수 있다. TD target에서 그런 행동의 우연히 높은 Q를 고르면, 실제 결과로 교정되지 않은 오류가 전파된다. Random 데이터는 성공적인 행동의 비중이 낮아도 여러 행동의 결과를 담으므로, 이 실험에서는 $\alpha=0$이 상대적으로 잘 작동할 수 있다. 높은 성과의 시연과 넓은 coverage가 주는 이점이 서로 다른 것이다.

$\alpha$를 키우면 기록에 없는 행동의 높은 Q를 더 강하게 누르지만, 그중 실제로 좋은 행동까지 낮출 수 있다. 벌점이 줄어든 것과 정책이 좋아진 것은 그래서 별도로 평가한다. 평가 반환과 마지막 경로 이미지는 목표에 도달했는지를, 벌점 곡선은 가치 추정이 어떻게 조정되었는지를 보여 준다.

## 4. 필요한 네 실행과 보고 항목

1. **Expert × $\alpha=0,0.1$:** PointmassMedium-v0에서 두 설정을 실행한다. 마지막 단계의 `Eval_AverageReturn`, `Eval_StdReturn`을 표에 쓰고 각 `eval_last_traj.png`와 두 벌점 곡선을 제시한다. $\alpha=0.1$의 평균 반환 약 0.9 이상은 구현 점검 기준이다. $\alpha=0$이 어떤 알고리즘에 해당하는지, 두 설정의 성능과 벌점 차이를 설명한다.
2. **Random × $\alpha=0,0.1$:** 같은 환경에서 두 설정을 실행한다. 두 마지막 경로 이미지와 Random·Expert 네 조건의 평균·표준편차 표를 완성한다. Random에서 $\alpha=0$과 0.1의 성능 차이가 작을 수 있는 이유를 **행동 coverage와 보지 못한 행동의 과대평가**로 설명한다.

실행 결과의 숫자와 경로 그림은 직접 얻은 것을 사용한다. 보고서 PDF와 필요한 코드를 압축해 제출하고 영상·로그는 제외한다. 파일 크기는 **20 MB 미만**이다.
