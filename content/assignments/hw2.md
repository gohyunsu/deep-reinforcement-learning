# 과제 2 · 정책경사와 PPO

이 과제는 REINFORCE에서 시작해 정책경사의 추정과 데이터 활용을 개선한다. Reward-to-go로 과거 보상을 제외하고, 가치 baseline으로 상태의 평균 성과를 뺀다. 이어서 GAE로 advantage를 추정하고 PPO-Clip으로 같은 rollout을 여러 번 학습한다. 각 단계의 효과는 **같은 환경 경험량에서 얻은 평가 반환**으로 비교한다.

## 연결되는 개념

- [로그미분을 이용한 정책경사](../lecture/02-2.html#s09): 환경 전이를 미분하지 않고 기대 반환의 기울기를 구한다.
- [Reward-to-go와 baseline](../lecture/03-1.html#s10): 과거 보상을 빼고 상태 평균 성과를 기준으로 삼는다.
- [GAE](../lecture/03-2.html#s09): 여러 길이의 TD 추정량을 결합한다.
- [PPO의 정책비](../lecture/03-2.html#s16): 이전 정책에서 모은 데이터를 여러 번 사용할 때 갱신을 제한한다.

## 1. 전체 반환과 reward-to-go

정책 파라미터를 $\theta$, 정책이 만든 궤적을 $\tau=(s_0,a_0,r_0,s_1,\ldots,a_{T-1},r_{T-1},s_T)$라 하자. $T$는 행동 횟수, $r_k$는 시점 $k$의 보상, $\gamma\in[0,1]$는 할인율이다. 전체 할인 반환은 $R(\tau)=\sum_{k=0}^{T-1}\gamma^k r_k$, 시점 $t$부터의 reward-to-go는 $G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k$다.

현재 정책으로 수집한 궤적 $N$개에서 $R_i=R(\tau_i)$라 쓰자. 정책경사 추정치 $\widehat g$는 각 행동의 로그확률 기울기 $\nabla_\theta\log\pi_\theta(a_t^i\mid s_t^i)$에 성과를 곱해 평균낸다. 모든 행동에 전체 반환을 붙일지, 그 행동 이후의 반환만 붙일지에 따라 다음 두 식이 나온다.

$$
\widehat g_{\mathrm{full}}
=\frac1N\sum_i\sum_t\nabla_\theta\log\pi_\theta(a_t^i\mid s_t^i)R_i,
\qquad
\widehat g_{\mathrm{rtg}}
=\frac1N\sum_i\sum_t\gamma^t
\nabla_\theta\log\pi_\theta(a_t^i\mid s_t^i)G_t^i.
$$

현재 행동은 과거 보상을 바꿀 수 없으므로 그 보상을 빼도 기대 기울기는 같다. 두 식은 초기 상태 기준 목적 $J(\theta)=\mathbb E[\sum_t\gamma^t r_t]$에 대응하며, $\gamma^tG_t=\sum_{k=t}^{T-1}\gamma^k r_k$가 원래 할인 지수를 보존한다. **과제 구현은 바깥 $\gamma^t$ 없이 $G_t$를 정책 항에 곱한다.** $\gamma=1$이면 두 방식이 같지만, $\gamma<1$이면 시점별 가중치가 달라진다. 아래 코드에서는 과제의 관례로 $G_t$를 계산한다.

세 단계의 보상이 $[2,-1,4]$이고 $\gamma=1$이면 전체 반환은 모든 시점에서 5로 쓰이지만 reward-to-go는 차례로 $[5,3,4]$다. 두 번째 행동에 첫 보상 2를 붙이지 않는 차이가 드러난다. 계산한 배열을 짧은 손계산과 맞춰 본 뒤 긴 rollout에 적용하면 시간 인덱스 오류를 줄일 수 있다.

## 2. CartPole 비교 실험

이산 행동 **CartPole-v0**에서 전체 반환과 reward-to-go, advantage 정규화의 유무를 비교한다. 작은 batch와 큰 batch의 학습 곡선을 **각각** 그리면 표본량이 분산을 얼마나 줄이는지 볼 수 있다. 과제의 두 batch 설정은 1000과 4000 환경 단계이며 각각 100 iteration을 실행한다. 네 가지 설정을 두 batch에 적용하므로 총 **8개 실행**이다.

네 비교쌍은 다음과 같다. 각 쌍의 앞은 batch 1000, 뒤는 batch 4000이다.

1. 전체 궤적 반환·정규화 없음: cartpole / cartpole_lb.
2. Reward-to-go·정규화 없음: cartpole_rtg / cartpole_lb_rtg.
3. 전체 궤적 반환·정규화 있음: cartpole_na / cartpole_lb_na.
4. Reward-to-go·정규화 있음: cartpole_rtg_na / cartpole_lb_rtg_na.

Reward-to-go는 `-rtg`, advantage 정규화는 `-na`로 켠다. 작은 batch 네 곡선과 큰 batch 네 곡선을 각각 한 그래프에 모은다. 가장 좋은 설정에서 평균 반환 약 200에 도달하는지가 구현 점검 기준이다.

정규화는 한 batch의 advantage에서 평균을 빼고 표준편차로 나누는 연산이다. 값의 상대적 순서는 유지하면서 업데이트의 크기를 바꾸지만, 모든 환경에서 항상 이득이라는 보장은 없다. 비교할 때 학습률, 네트워크 구조와 평가 방법은 고정하고, 보고서에는 실제 실행한 명령 옵션을 남긴다.

학습 곡선의 가로축은 **누적 환경 단계 수**로 맞춘다. 1000단계 batch로 20번 갱신하면 2만 단계, 4000단계 batch로 20번 갱신하면 8만 단계의 경험을 쓴다. 갱신 횟수만 같게 비교하면 큰 batch가 더 많은 데이터를 사용했다는 차이가 가려진다.

### CartPole의 네 질문에 답하는 법

1. **정규화가 없을 때 어느 반환 추정이 나았나?** 같은 batch 안에서 전체 반환과 reward-to-go를 직접 비교한다. reward-to-go는 행동 이전 보상이라는 잡음을 없애므로 분산이 작아질 수 있지만, 실제 성능의 우열은 두 그래프가 정한다. 관찰한 도달 속도와 최종 반환을 함께 적는다.
2. **Advantage 정규화가 도움이 되었나?** 같은 batch·같은 반환 추정에서 -na 유무만 비교한다. 정규화는 batch 평균을 빼고 표준편차로 나누어 gradient 규모를 바꾼다. 개선이 없거나 성능이 낮아져도 그 결과를 그대로 보고하고, 작은 batch의 불안정한 통계나 learning rate와의 상호작용을 논의한다.
3. **Batch 크기가 영향을 주었나?** 동일한 반환 추정·정규화 조건에서 1000과 4000을 비교한다. 큰 batch는 표본 gradient 변동을 줄일 수 있지만 업데이트당 상호작용을 네 배 사용한다. 반드시 같은 **환경 단계 수**에서의 반환을 비교한다.
4. **정확한 실행 명령은?** 보고서에는 실행한 8개 명령의 환경명, -n, -b, -rtg, -na, 실험명과 기본값에서 바꾼 다른 flag를 그대로 남긴다. 위 표의 실험명만 적으면 변경한 learning rate나 네트워크 설정을 재현할 수 없다.

## 3. 상태 가치 baseline

파라미터 $\phi$인 가치망 $V_\phi(s_t)$는 상태 $s_t$에서 현재 정책을 계속 따를 때의 기대 미래 반환을 추정한다. 정책 업데이트에는 추정 advantage $A_t=G_t-V_\phi(s_t)$를 사용한다. 그 상태에서 평소보다 좋은 결과가 나온 행동은 양의 advantage, 나쁜 결과가 나온 행동은 음의 advantage를 받는다.

행동에 의존하지 않는 baseline의 기대 기여는

$$
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[\nabla_\theta\log\pi_\theta(a\mid s)V_\phi(s)]
=V_\phi(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)=0
$$

이므로 기대 정책경사는 바뀌지 않는다. 연속 행동에서는 합을 적분으로 바꾸지만 전체 확률이 1이라는 원리는 같다. Baseline이 행동에 의존하지 않고 갱신 동안 고정되어 있으면, 그 값이 부정확해도 등식은 성립한다. 오차가 영향을 주는 것은 표본 기울기의 분산이다. 반면 반환 자체를 critic의 예측으로 바꾸면 기울기에 근사 편향이 생길 수 있다.

상태 $s$의 보통 미래 반환이 12인데 한 행동 뒤 실제 반환이 10이면 advantage는 -2다. 보상이 양수여도 그 상태에서는 평균보다 나빴다는 뜻이다. 가치망이 $V_\phi(s)=20$으로 크게 잘못 예측했다면 advantage는 -10이 되어 actor 갱신도 과장된다. 정책 손실과 가치 손실을 따로 관찰해야 하는 이유다.

## 4. HalfCheetah에서 baseline 평가

HalfCheetah에서는 reward-to-go 정책경사에 가치 baseline을 더했을 때의 변화를 본다. Baseline 손실은 반환 예측의 정확도를, 평가 반환은 정책의 실제 성과를 보여 주므로 두 곡선을 함께 그린다.

기본 비교는 HalfCheetah-v4, 100 iteration, batch 5000, reward-to-go, 할인율 0.95, actor 학습률 0.01을 공통으로 둔다. baseline 버전은 baseline 학습률 0.01과 매 정책 갱신당 baseline gradient step 5를 추가한다. 과제의 구현 점검 목표는 baseline 버전의 평균 반환 300 초과다.

**추가 질문: baseline 학습 step 수 또는 학습률을 낮추면?** 가치망이 같은 rollout을 덜 학습해 baseline 손실이 느리게 감소하거나 높게 남을 수 있다. 그러면 $G_t-V_\phi(s_t)$의 오차가 커져 actor gradient가 더 흔들릴 수 있다. 그러나 지나친 baseline 갱신을 줄여 오히려 좋아지는 경우도 있으므로 두 곡선의 실제 변화와 다른 설정의 고정 여부를 근거로 답한다. baseline 손실만 낮다는 이유로 정책 성능 향상을 단정하지 않는다.

## 5. GAE의 계산

한 단계 TD 잔차를 $\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)$라고 두자. $\lambda\in[0,1]$는 긴 반환의 반영 정도, $T$는 이번 rollout이 끝나는 시점이다. $\widehat A_t$는 시점 $t$의 GAE 추정치이고 경계에서는 $\widehat A_T=0$으로 둔다. 여러 길이의 TD 잔차를 합치면

$$
\widehat A_t^{\mathrm{GAE}(\gamma,\lambda)}
=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}
=\delta_t+\gamma\lambda\widehat A_{t+1}.
$$

합에서 $l=0$ 항을 떼면 나머지는 $\gamma\lambda$를 곱한 다음 시점의 합이다. 이 성질 덕분에 $\widehat A_T=0$에서 시작해 역순으로 한 번만 훑으면 된다. 실제 종료에서 다음 상태 가치는 0이다. 시간 제한으로 수집만 멈췄다면 해당 전이의 다음 관측으로 bootstrap할 수도 있다. 과제의 경계 처리는 아래 TODO에서 따로 짚는다.

$\lambda=0$이면 한 단계 TD 잔차만 쓰고, $\lambda=1$이면 수집한 구간의 잔차를 끝까지 더한다. 짧은 추정은 가치함수의 오차에 더 의존하고, 긴 추정은 관측 보상이 달라지며 생기는 변동에 더 노출된다.

두 TD 잔차가 $\delta_t=2$, $\delta_{t+1}=-1$이고 $\gamma=0.9$, $\lambda=0.95$라면 뒤에서부터 계산한 $\widehat A_t=2+0.9\cdot0.95\cdot(-1)=1.145$다. 시간 제한 없이 진짜 종료된 뒤의 잔차는 이어 붙이지 않는다. 먼저 2~3단계짜리 인공 rollout로 이 계산을 재현하면 실제 환경의 긴 배열에서 생기는 off-by-one 오류를 찾기 쉽다.

## 6. HumanoidStandup의 $\lambda$ 비교

HumanoidStandup에서는 $\lambda=0$, $0.95$, $1$을 같은 환경·네트워크·batch·학습률로 비교한다. 과제의 명시적인 과업 길이와 할인율을 유지해야 곡선의 차이를 $\lambda$에 연결할 수 있다. 한 그래프에 평가 반환과 누적 환경 단계를 표시하고, 어떤 값이 더 빨리 좋아졌으며 최종 성과와 변동이 어떠했는지 설명한다.

실험의 공통 조건은 HumanoidStandup-v5, episode 길이 100, 할인율 0.99, 50 iteration, 3개 hidden layer, 폭 128, batch 2000, actor 학습률 0.001, reward-to-go와 baseline 사용이다. 과제의 점검 기준은 가장 좋은 실행에서 평균 점수 약 $1.15\times10^4$다.

**$\lambda=0$과 1은 각각 무엇인가?** 0이면 $\hat A_t=\delta_t$로 한 단계 TD 오차만 쓴다. 1이면 $\hat A_t=\sum_l\gamma^l\delta_{t+l}$로 관측 가능한 긴 구간을 합치며, 완결된 episode에서는 Monte Carlo 반환에서 현재 $V$를 뺀 형태로 망원합된다. 시간 제한으로 잘렸다면 끝에서 bootstrap한 가치가 남는다. 짧은 쪽은 가치망 편향에, 긴 쪽은 반환 분산에 더 민감할 수 있다. 세 곡선의 도달 속도와 최종 점수로 이 절충을 해석한다.

단일 실행에서 특정 $\lambda$가 더 좋아 보인다고 일반적인 우위를 주장할 수는 없다. 가치함수의 품질, 보상의 지연, 에피소드 길이에 따라 유리한 편향–분산 절충이 달라진다.

## 7. PPO-Clip의 목적함수

수집 때의 정책을 $\pi_{\mathrm{old}}$로 고정하고 현재 정책 $\pi_\theta$와의 행동 확률비를 $\rho_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)$라 하자. 이는 보상 $r_t$와 다른 양이다. $\widehat A_t$는 고정된 advantage 추정치, $\mathbb E_t$는 rollout의 시점 표본 평균이다. $\epsilon>0$은 clipping 구간의 반폭이고 $\operatorname{clip}(x,l,u)$는 $x$를 $[l,u]$로 자른다. PPO-Clip은 다음 목적을 최대화한다.

$$
L^{\mathrm{clip}}(\theta)
=\mathbb E_t\!\left[
\min\!\left(
\rho_t(\theta)\widehat A_t,\,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\widehat A_t
\right)\right].
$$

$\widehat A_t>0$이면 그 행동의 확률을 과도하게 높이는 이득을 제한하고, $\widehat A_t<0$이면 확률을 과도하게 낮추는 이득을 제한한다. 구현에서는 rollout 때의 이전 로그확률을 보존하고 현재 로그확률과의 차이를 지수화해 비를 계산하는 편이 안정적이다. clip은 엄격한 KL 신뢰 영역 보장이 아니므로 실제 정책 변화도 진단해야 한다.

수치로 clipping을 확인하자. $\widehat A=2$, $\rho=1.3$, $\epsilon=0.2$라면 원래 항은 2.6, clipped 항은 2.4이므로 목적은 2.4를 쓴다. $\widehat A=-2$, $\rho=0.5$라면 두 항은 -1과 -1.6이므로 -1.6을 쓴다. 두 부호에서 모두 `min`을 적용해야 한다. 구현 결과를 이 작은 예와 비교하면 부호 실수를 빨리 찾을 수 있다.

<details><summary>clipping을 적용했는데도 KL이 커질 수 있나?</summary><p>그렇다. 목적함수는 관측된 표본의 유리한 추가 이득을 제한할 뿐 모든 상태의 정책 거리를 강제로 묶지 않는다. 학습 로그에 평균 KL과 clip fraction을 함께 기록하고, 너무 큰 이동이 반복되면 epoch 수나 학습률을 조정해야 한다.</p></details>

## 8. Reacher에서 여러 번의 갱신

Reacher에서는 GAE와 baseline을 공통으로 사용하는 정책경사와 PPO를 비교한다. PPO는 수집한 batch를 4개의 minibatch로 나누어 4 epoch 학습한다. 같은 경험을 반복해서 활용하면서, 확률비와 clipping으로 지나친 정책 변화에서 얻는 추가 이득을 제한한다.

비교의 공통 조건은 Reacher-v4, episode 길이 1000, 할인율 0.99, 100 iteration, batch 5000, 학습률 0.003, advantage 정규화, reward-to-go, baseline, GAE $\lambda=0.97$이다. PPO에만 4 epoch·4 minibatch를 더한다. 과제의 점검 기준은 PPO 평균 점수가 약 -10이며 적어도 -15 수준에 도달하는 것이다. 최종 정책 두 개의 반환을 같은 환경 단계 예산에서 비교한다.

추가 질문은 **PPO surrogate 대신 단순 정책경사 손실로 같은 batch를 여러 번 갱신하면 어떻게 되는가**다. 첫 갱신 뒤에는 정책이 달라졌지만 자료는 이전 정책에서 수집한 그대로다. 이를 계속 on-policy 표본처럼 쓰면 유리해 보이는 행동의 확률이 지나치게 변할 수 있다. 실제 반환이 하락했는지, 변동이 커졌는지, 변화가 작았는지를 같은 환경 단계 수에서 비교하고 이 분포 차이와 연결해 설명한다.

## 구현 순서

### 1. Rollout 수집과 궤적별 반환

`utils.rollout_trajectory`에서 현재 관측 `ob`로 행동을 고른다. `env.step`이 반환한 다음 관측을 다음 반복의 `ob`로 사용한다. 아래는 기존 저장 코드 앞에 들어가는 TODO의 구현이다. 종료가 감지된 전이까지 배열에 저장한 뒤 반복문을 빠져나온다.

```python
ac = policy.get_action(ob)
next_ob, rew, terminated, truncated, _ = env.step(ac)
steps += 1
rollout_done = terminated or truncated or steps >= max_length
```

반환은 **궤적별로 먼저** 계산한다. 두 궤적을 붙인 뒤 이 재귀를 돌리면 뒤 궤적의 보상이 앞 궤적으로 넘어간다. 전체 반환은 reward-to-go의 첫 원소와 같으므로 같은 계산을 재사용할 수 있다.

```python
def _discounted_reward_to_go(self, rewards):
    ret = np.empty_like(rewards, dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + self.gamma * running
        ret[t] = running
    return ret

def _discounted_return(self, rewards):
    ret = self._discounted_reward_to_go(rewards)
    return np.full_like(ret, ret[0])

def _calculate_q_vals(self, rewards):
    calculate = (self._discounted_reward_to_go if self.use_reward_to_go
                 else self._discounted_return)
    return [calculate(trajectory_rewards) for trajectory_rewards in rewards]
```

보상이 `[1,2,3]`이고 $\gamma=0.9$이면 reward-to-go는 `[5.23,4.7,3]`, 전체 반환은 `[5.23,5.23,5.23]`이다. `PGAgent.update`에서는 `q_values = self._calculate_q_vals(rewards)` 뒤 다섯 배열을 시간축으로 이어 붙인다.

```python
obs, actions, rewards, terminals, q_values = (
    np.concatenate(paths, axis=0)
    for paths in (obs, actions, rewards, terminals, q_values)
)
advantages = self._estimate_advantage(obs, rewards, q_values, terminals)
```

### 2. Critic과 GAE

`ValueCritic.forward`는 `self.network(obs)`를 반환한다. 출력은 `[B,1]`이고 회귀 목표 `q_values`는 `[B]`다. 마지막 축만 제거하면 batch가 한 건일 때도 두 배열의 모양이 같다. 축을 그대로 두고 빼면 각 예측이 모든 표본의 목표와 짝지어져 `[B,B]`가 될 수 있다.

```python
# ValueCritic.update: run after obs and q_values become tensors.
values = self(obs).squeeze(-1)
loss = F.mse_loss(values, q_values)
self.optimizer.zero_grad()
loss.backward()
self.optimizer.step()
return {"Baseline Loss": ptu.to_numpy(loss)}
```

Critic이 없으면 반환 추정치를, critic만 있으면 반환에서 가치 추정치를 뺀 값을 actor에 준다. GAE를 쓰면 TD 잔차를 뒤에서부터 합산한다. 아래 `keep`은 다음 인덱스도 같은 궤적일 때 1이다. 따라서 나란히 붙인 다른 궤적의 첫 상태나 advantage가 마지막 전이의 계산에 들어오지 않는다.

```python
def _estimate_advantage(self, obs, rewards, q_values, terminals):
    if self.critic is None:
        return q_values
    with torch.no_grad():
        values = self.critic(ptu.from_numpy(obs)).squeeze(-1)
        values = ptu.to_numpy(values)
    if self.gae_lambda is None:
        return q_values - values

    keep = 1.0 - terminals
    next_values = np.append(values[1:], 0.0)
    deltas = rewards + self.gamma * keep * next_values - values

    advantages = np.empty_like(rewards, dtype=np.float32)
    running = 0.0
    for i in reversed(range(len(rewards))):
        running = deltas[i] + self.gamma * self.gae_lambda * keep[i] * running
        advantages[i] = running
    return advantages
```

<details><summary>시간 제한에서 bootstrap하면서 다음 episode를 섞지 않으려면?</summary><p>$m_t$는 실제 종료에서만 0이고, $c_t$는 다음 줄이 같은 rollout의 연속일 때만 1이다. 전이의 실제 다음 관측을 $s'_t$라 하면 $\delta_t=r_t+\gamma m_t V_\phi(s'_t)-V_\phi(s_t)$를 구한 뒤 $\widehat A_t=\delta_t+\gamma\lambda c_t\widehat A_{t+1}$를 계산한다. 시간 제한으로 끊고 reset하면 $m_t=1,c_t=0$이므로 마지막 다음 관측으로 가치를 계산하고, 새 episode의 잔차는 잇지 않는다. 스타터의 단일 `terminal` 배열에는 이 두 표시를 복원할 정보가 없다.</p></details>

### 3. Actor의 분포와 정책 갱신

`MLPPolicy.forward`는 이산 행동에 `Categorical`, 연속 행동에 대각 Gaussian을 사용한다. 단일 관측을 한 건의 batch로 넣은 뒤 첫 축만 제거한다. 그래서 CartPole에서 행동은 `shape == ()`인 정수 NumPy 값, 연속 제어에서는 `[d_a]` 벡터다. 두 경우 모두 `env.action_space.shape`와 맞는다.

```python
def forward(self, obs):
    if self.discrete:
        return distributions.Categorical(logits=self.logits_net(obs))
    return distributions.Normal(self.mean_net(obs), self.logstd.exp())

@torch.no_grad()
def get_action(self, obs):
    sample = self(ptu.from_numpy(obs[None])).sample()
    return ptu.to_numpy(sample[0])
```

코드를 직접 작성할 때는 `MLPPolicy`에 아래 `action_log_probs`를 두면 PG, PPO, 옛 로그확률 계산에 같은 로직을 쓸 수 있다. `ptu.from_numpy`가 행동도 float tensor로 바꾸므로 이산 인덱스는 정수로 되돌린다. `Normal`은 행동 성분마다 로그밀도를 내므로 마지막 축을 합해 전이당 하나의 로그밀도를 만든다.

```python
def action_log_probs(self, obs, actions):
    dist = self(obs)
    if self.discrete:
        return dist.log_prob(actions.long())
    return dist.log_prob(actions).sum(dim=-1)

# In PGAgent._calculate_log_probs, before any PPO epoch.
with torch.no_grad():
    logp = self.actor.action_log_probs(ptu.from_numpy(obs), ptu.from_numpy(actions))
return ptu.to_numpy(logp)
```

Actor의 `update`와 `ppo_update`에는 각각 아래 중 해당하는 손실을 사용한다. 입력은 스타터에서 이미 tensor로 바뀌어 있다. PPO의 `old_logp`는 수집 정책의 로그확률이고, `logp`는 현재 파라미터로 계산한다.

```python
# MLPPolicyPG.update
logp = self.action_log_probs(obs, actions)
loss = -(logp * advantages).mean()
```

```python
# MLPPolicyPG.ppo_update
logp = self.action_log_probs(obs, actions)
ratio = torch.exp(logp - old_logp)
clipped = ratio.clamp(1 - ppo_cliprange, 1 + ppo_cliprange)
loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
```

두 함수 모두 `self.optimizer.zero_grad()` → `loss.backward()` → `self.optimizer.step()` 순으로 갱신한다. 스타터의 로그 키인 `"Actor Loss"`와 `"PPO Loss"`에는 각각 `ptu.to_numpy(loss)`를 넣는다.

### 4. 한 batch를 몇 번 갱신하는가

기본 PG 분기에서는 전체 batch로 advantage를 정규화한 뒤 actor를 한 번 갱신한다. 두 TODO는 아래처럼 이어진다. `1e-6`은 모든 advantage가 같은 batch에서도 0으로 나누지 않게 한다.

```python
if self.normalize_advantages:
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
info = self.actor.update(obs, actions, advantages)
```

PPO는 수집 정책의 로그확률을 첫 epoch 전에 한 번 계산한다. Epoch마다 순서를 섞을 때 관측, 행동, advantage, 옛 로그확률에 같은 인덱스를 쓴다. 정규화는 매 minibatch에서 계산한다.

```python
old_logp = self._calculate_log_probs(obs, actions)
indices = np.arange(len(obs))
size = (len(obs) + self.n_ppo_minibatches - 1) // self.n_ppo_minibatches
for _ in range(self.n_ppo_epochs):
    np.random.shuffle(indices)
    for start in range(0, len(obs), size):
        idx = indices[start:start + size]
        adv = advantages[idx]
        if self.normalize_advantages:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        info = self.actor.ppo_update(
            obs[idx], actions[idx], adv, old_logp[idx], self.ppo_cliprange
        )
```

PG 분기와 PPO 분기에는 각각 critic 갱신 TODO가 있다. PPO는 critic 사용이 필수이며 PG는 선택이다. 두 곳 모두 같은 batch의 반환 추정치를 회귀 목표로 쓴다.

```python
if self.critic is not None:
    for _ in range(self.baseline_gradient_steps):
        critic_info = self.critic.update(obs, q_values)
        info.update(critic_info)
```

`advantages`를 회귀시키면 이미 빼 둔 baseline이나 정규화가 목표에 섞인다. Critic에는 `q_values`, actor에는 `advantages`를 넘기는 이유다.

<details><summary>두 개의 rollout으로 GAE의 경계 처리를 확인하려면?</summary><p>가치가 모두 0이고, 연결한 보상이 `[1, 2, 10]`, 종료 표시가 `[0, 1, 1]`이라고 하자. $\gamma=0.9,\lambda=0.5$이면 출력은 `[1.9, 2, 10]`이다. 보상 10은 두 번째 rollout에 있으므로 앞 rollout의 시점 0과 1에 영향을 주지 않는다.</p></details>

보고서에는 CartPole의 두 batch 그래프, HalfCheetah의 baseline 손실과 반환, HumanoidStandup의 $\lambda$ 비교, Reacher의 PPO 비교와 각 질문의 해석을 담는다. 직접 실행한 명령과 설정을 기록하고, 실제 결과를 사용한다. 보고서 PDF와 필요한 코드를 묶어 제출하며 영상과 TensorBoard 로그는 제외한다. 과제의 압축 파일 크기 기준은 **20 MB 미만**이다.
