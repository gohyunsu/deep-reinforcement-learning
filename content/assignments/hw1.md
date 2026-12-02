# 과제 1 · 모방학습

전문가 시연을 잘 따라 하는 정책도 실제로 실행하면 작은 오차 때문에 낯선 상태에 도달할 수 있다. 이 과제에서는 BC를 구현해 이런 실패를 관찰하고, 정책이 방문한 상태에 전문가의 교정 행동을 붙이는 DAgger로 확장한다. 데이터 수집과 저장, 손실 계산, 정책 평가를 순서대로 연결한다.

## 먼저 연결할 개념

- [행동 복제의 목적함수](../lecture/01-2.html#s08): 전문가 데이터에서 정책의 로그우도를 높인다.
- [오류 누적과 상태 분포 이동](../lecture/01-2.html#s13): 훈련 정확도와 rollout 성공률이 다를 수 있다.
- [DAgger의 데이터 집계](../lecture/01-2.html#s19): 현재 정책이 방문한 상태에도 전문가 행동을 붙인다.

## 1. 환경 인터페이스를 먼저 확인하기

환경을 초기화하면 시작 관측을 받는다. 정책은 이 관측으로 행동을 고르고, 환경은 다음 관측·보상·종료 여부를 돌려준다. 이산 행동에서는 정해진 후보 중 하나를, 연속 행동에서는 허용 범위 안의 실수 벡터를 출력한다. Ant를 비롯한 MuJoCo 보행 환경은 연속값으로 관절을 제어한다.

### 환경 튜토리얼의 세 질문

1. **step(action)의 역할과 반환값은?** 행동을 환경에 적용해 한 시점 진행한다. Gymnasium 인터페이스에서는 (observation, reward, terminated, truncated, info)를 반환한다. terminated는 과업의 실제 종료, truncated는 시간 제한 등 외부 중단이다. 다음 실행 여부는 보통 두 flag의 논리합으로 판단한다.
2. **reset()의 역할과 반환값은?** 새 episode를 시작하고 내부 상태를 초기화한다. Gymnasium에서는 (initial_observation, info)를 반환한다. 이전 episode의 마지막 관측을 그대로 이어 쓰지 않는다.
3. **이산·연속 행동공간은 어떻게 확인하나?** env.action_space를 출력하거나 형식을 확인한다. Discrete(n)은 정수 행동 $0,\ldots,n-1$, Box(low, high, shape)는 범위와 차원을 가진 연속 벡터다. env.action_space.sample()로 실제 표본의 모양을 확인할 수도 있다.

오래된 Gym에서는 reset()이 관측 하나만, step()이 (observation, reward, done, info) 네 항목을 반환하는 경우도 있다. 코드에서 반환값을 나누어 받는 방식은 사용하는 버전과 맞아야 한다. info에는 보상·관측 외의 보조 진단 정보가 담긴다.

한 rollout은 초기화 뒤 행동 선택 → 환경 진행 → 전이 저장을 종료까지 반복해 만든다. 관측·행동·보상 배열의 첫 차원은 시간이며, 각 인덱스가 같은 행동 시점에 대응해야 한다.

<details><summary>한 단계 진행에서 받은 종료 신호를 왜 따로 보관할까?</summary><p>실제 실패·성공으로 끝난 episode와 시간 제한 때문에 끊긴 rollout은 가치함수 학습에서 다르게 처리될 수 있다. 이 과제는 BC 중심이어도 평가 episode 수와 길이를 정확히 세려면 종료 원인을 기록하는 편이 좋다.</p></details>

시연의 한 쌍은 행동을 고를 때 본 관측 $o_t$와 그때 고른 $a_t$다. 행동 뒤에 나온 $o_{t+1}$를 짝지으면, 정책은 행동의 결과를 보고 그 행동을 예측하도록 학습된다. 배열 크기가 맞아도 생길 수 있는 오류이므로 저장 순서가 중요하다.

## 2. 행동 복제의 데이터 흐름

전문가 시연의 모든 시점을 모아 상태–행동 쌍 $N$개를 만든다. $s_i$는 $i$번째 쌍의 상태, $a_i^*$는 그때 전문가가 고른 행동이다. $\pi_\theta(a_i^*\mid s_i)$는 파라미터 $\theta$인 정책이 그 행동에 주는 확률 또는 밀도다. 행동 복제는 평균 음의 로그우도

$$
\mathcal L_{\mathrm{BC}}(\theta)=-\frac1N\sum_{i=1}^N\log\pi_\theta(a_i^*\mid s_i)
$$

를 최소화한다. 연속 행동에서는 $d_a$를 행동 벡터의 차원, $\mu_\theta(s)$를 정책의 평균 행동이라 하자. 정책 분포를 평균 $\mu_\theta(s)$, 고정 공분산 $\sigma^2I$인 Gaussian으로 두면 한 쌍의 음의 로그밀도는

$$
-\log\pi_\theta(a_i^*\mid s_i)
=\frac{\|a_i^*-\mu_\theta(s_i)\|_2^2}{2\sigma^2}
+\frac{d_a}{2}\log(2\pi\sigma^2).
$$

$I$는 $d_a$차원 항등행렬, $\|\cdot\|_2$는 유클리드 길이, $\log(2\pi\sigma^2)$의 $\pi$는 원주율이다. 오른쪽 두 번째 항은 $\theta$에 무관하므로 평균 행동의 제곱오차를 최소화하는 것과 같은 최적점이다. 실제 실행에서는 정책이 자기 행동으로 훈련과 다른 상태를 만들 수 있어 rollout 반환도 평가한다.

구현은 공통 MLP 생성 → 정책의 행동·학습 함수 → 궤적 수집 유틸리티 → replay buffer → BC 에이전트 → trainer 순서로 연결하면 의존성을 따라 검증하기 쉽다. $B$를 한 batch의 시연 수, $d_s$와 $d_a$를 상태·행동 벡터 차원이라 하자. 관측 batch의 모양이 $B\times d_s$라면 정책 평균은 $B\times d_a$이어야 하고, 행동과 전문가 목표의 단위·범위가 같아야 한다.

### 점검할 연결

1. 환경에서 얻은 관측이 정책 입력과 같은 차원인가?
2. 정책에서 나온 행동이 환경의 행동 범위를 만족하는가?
3. replay buffer가 상태와 그때의 전문가 행동을 같은 인덱스로 보관하는가?
4. 평가할 때 탐색·훈련용 잡음을 실수로 더하지 않는가?
5. 훈련·평가의 반환을 같은 종료 조건으로 계산하는가?

시연의 팔 목표 위치가 $a^*=0.6$인데 정책 평균이 $\mu_\theta(s)=0.2$라면 오차는 $-0.4$다. 제곱오차를 줄이는 갱신은 평균을 $0.6$ 쪽으로 옮긴다. 이 비교가 의미 있으려면 예측과 시연이 같은 단위여야 한다. 행동을 정규화해 학습했다면 환경에 전달할 때는 그 변환을 되돌린다.

<details><summary>훈련 손실이 낮은데 행동이 늘 경계값에 붙는다면?</summary><p>먼저 정책이 낸 원래 값과 환경에 전달한 값을 비교한다. 행동 단위를 잘못 복원하거나 Gaussian의 표준편차가 크면 많은 표본이 범위를 벗어나 clip될 수 있다. tanh를 쓰는 경우에는 변환 전 값이 큰지 확인한다. 시연과 정책 출력의 단위, 표본의 분산, 범위 변환을 차례로 살피면 포화가 생기는 위치를 찾을 수 있다.</p></details>

### 코드 흐름: 시연에서 정책 업데이트까지

`utils.rollout_trajectory`는 `reset` 뒤 **현재** 관측으로 행동을 구하고, `step`이 돌려준 다음 관측과 보상을 같은 시점의 전이로 저장한다. `rollout_trajectories`는 한 궤적의 길이가 아니라 모은 전체 단계 수가 `min_timesteps_per_batch` 이상일 때 멈춘다. `replay_buffer.sample_random_data`는 다섯 배열에서 **동일한 무작위 인덱스**를 써야 상태와 행동의 짝이 유지된다.

`pytorch_util.build_mlp`의 TODO는 숨은 층마다 입력 차원을 갱신하고, 마지막에 행동 차원의 출력층을 붙이는 일이다. 스타터의 활성화 함수 변환과 차원 목록을 이용하면 다음과 같이 쓸 수 있다.

```python
dims = [input_size] + [size] * n_layers + [output_size]
layers = []
for i in range(n_layers):
    layers.append(nn.Linear(dims[i], dims[i + 1]))
    layers.append(activation)
layers.append(nn.Linear(dims[-2], dims[-1]))
layers.append(output_activation)
return nn.Sequential(*layers)
```

숨은 층이 0개이면 입력에서 출력으로 직접 연결된다. `MLPPolicySL.forward`는 평균망의 출력과 `exp(logstd)`로 Gaussian을 만들고, `update`는 전문가 행동의 음의 로그밀도를 최소화한다. 아래 코드에서 `log_prob`의 행동 차원을 먼저 합치고 batch 평균을 내는 순서가 중요하다.

`Independent`처럼 행동 차원을 이미 묶은 분포는 `log_prob`가 `[batch]`를 반환하므로 다시 `sum(-1)`하지 않는다. 분산도 학습하려면 `logstd`를 optimizer 매개변수에 포함한다.

`bc_trainer.train_agent`는 버퍼에서 `train_batch_size`개를 뽑아 `BCAgent.train`으로 전달한다. 여기서 `batch_size`는 **새 rollout 수집량**, `train_batch_size`는 **한 gradient step의 표본 수**다. 수집과 학습에 쓰는 두 크기는 서로 다를 수 있다.

한 관측 `[d_s]`는 `get_action`에서 `[1,d_s]`로 확장하고, 이미 묶인 관측 `[B,d_s]`는 그대로 둔다. `forward`에서 `[d_a]`인 표준편차는 `[B,d_a]`인 평균에 broadcasting되므로 모든 상태가 행동 차원별 표준편차를 공유한다.

```python
def forward(self, observation):
    mean = self.mean_net(observation)          # [B, d_a]
    std = torch.exp(self.logstd)               # [d_a]
    return distributions.Normal(mean, std)

def update(self, observations, actions):
    obs = ptu.from_numpy(observations)
    acs = ptu.from_numpy(actions)
    loss = -self.forward(obs).log_prob(acs).sum(-1).mean()
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return {"Training Loss": ptu.to_numpy(loss)}
```

앞의 MSE 유도는 분산을 고정했지만, 이 코드는 `logstd`도 학습한다. 한 행동 차원의 평균을 $\mu$, 표준편차를 $\sigma$, $u=\log\sigma$, 전문가 행동을 $a^*$라 두면 음의 로그밀도는 $\ell=\frac12(a^*-\mu)^2e^{-2u}+u+C$다. $C$는 파라미터에 무관한 상수다. 따라서 $\partial\ell/\partial u=1-(a^*-\mu)^2/\sigma^2$이고, 오차의 절댓값이 현재 표준편차보다 크면 분산을 늘리는 방향의 경사가 생긴다. 평균의 회귀와 분산 조절을 함께 하므로 단순 MSE와 완전히 같은 학습은 아니다.

`get_action`은 위 분포에서 표본을 뽑아 NumPy 배열로 반환한다. 호출자가 단일 행동 `[d_a]`를 기대하면 batch 축을 제거한다. `torch.no_grad()` 안에서는 평가에 불필요한 계산 그래프를 만들지 않는다.

```python
with torch.no_grad():
    dist = self.forward(ptu.from_numpy(observation))
    action = ptu.to_numpy(dist.sample())
```

### 수집·샘플링·재라벨링의 TODO

`rollout_trajectory`는 `ob, _ = env.reset()`으로 시작한다. 반복문에서 현재 `ob`를 저장하고 `ac = policy.get_action(ob)`으로 행동을 고른다. `step` 뒤에는 다음 관측과 보상을 기록하고, `terminated or truncated or steps >= max_traj_length`이면 마지막 전이까지 저장한 뒤 멈춘다. 전체 단계가 필요한 `rollout_trajectories`와 고정 개수의 영상이 필요한 `rollout_n_trajectories`는 호출 횟수를 정하는 방식이 다르다.

```python
# rollout_trajectories: stop after at least the requested number of steps.
while timesteps_this_batch < min_timesteps_per_batch:
    traj = rollout_trajectory(env, policy, max_traj_length, render)
    trajs.append(traj)
    timesteps_this_batch += get_trajlength(traj)

# rollout_n_trajectories: collect exactly ntraj episodes.
trajs = [
    rollout_trajectory(env, policy, max_traj_length, render)
    for _ in range(ntraj)
]
```

버퍼에서는 서로 다른 전이 `batch_size`개를 뽑는다. 한 번 뽑은 인덱스를 다섯 배열에 그대로 적용해야 같은 전이끼리 짝이 맞는다.

```python
# ReplayBuffer.sample_random_data
idx = np.random.choice(len(self.obs), size=batch_size, replace=False)
return self.obs[idx], self.acs[idx], self.rews[idx], self.next_obs[idx], self.terminals[idx]
```

`collect_training_trajectories`는 첫 반복에 저장된 전문가 궤적이 있으면 이를 읽어 새 환경 단계 수 0과 함께 반환한다. 직접 수집할 때는 첫 반복에 `batch_size_initial`, 이후에 `batch_size`를 사용한다. 로깅용 영상은 `rollout_n_trajectories`로 따로 모은다. `train_agent`는 `self.agent.sample(self.params["train_batch_size"])`에서 다섯 배열을 받고, 그중 관측·행동을 `self.agent.train(ob_batch, ac_batch)`에 넘겨 로그를 모은다.

```python
# BCTrainer.do_relabel_with_expert
for traj in trajs:
    traj["action"] = expert_policy.get_action(traj["observation"])
return trajs
```

DAgger에서는 첫 반복의 전문가 궤적을 읽은 뒤 다음 반복부터 `collect_training_trajectories`가 학습 정책으로 상태를 수집한다. `do_relabel_with_expert`는 궤적의 `observation` 전체를 전문가에게 질의해 `action` 라벨만 교체하고 버퍼에 합친다. 정책이 실행한 행동을 라벨로 남기면 자기 오류를 복제한다. `terminal`은 이 스타터의 **rollout 종료 표시**이므로, 후속 가치학습에서 쓰는 MDP의 실제 종료 마스크와 자동으로 같은 뜻으로 해석하지 않는다.

## 3. BC 실험과 숫자의 의미

첫 실험은 **Ant-v4**와 **Walker2d-v4·HalfCheetah-v4·Hopper-v4 중 하나**에서 BC 정책을 평가한다. Ant에서는 전문가 성과의 30% 이상이 구현 점검용 목표다. 전문가 반환은 실행 로그의 Initial_DataCollection_AverageReturn에서 확인한다. 보고할 값은 각 정책 rollout 반환의 평균과 표준편차다. $K$번의 episode 반환을 $R_1,\ldots,R_K$라 하면 $\bar R=K^{-1}\sum_kR_k$이고 표본 표준편차는 $\sqrt{\sum_k(R_k-\bar R)^2/(K-1)}$다. 한 episode만 수집해 놓고 표준편차를 보고할 수는 없다.

평가 표본 예산이 episode 길이보다 커야 여러 rollout을 얻는다. 예컨대 최대 길이가 1000단계이고 평가 예산이 5000단계이면 대략 다섯 episode를 얻는다. 표에는 환경, 전문가 성과, BC 평균±표준편차, 평가 episode 수, 훈련 데이터 양, 네트워크 크기와 업데이트 수를 함께 적으면 비교가 공정해진다.

**평가 rollout의 화면 한 장과 설명을 보고서에 넣는다.** 실행 영상을 확인하는 이유는 반환 숫자가 포착하지 못하는 이상 행동을 찾기 위해서다. 로봇이 제자리에서 높은 보상을 받거나 초기 몇 단계만 걷고 넘어지는 모습을 보면 보상 함수와 종료 조건을 다시 볼 수 있다.

계산 예로 세 episode의 반환이 90, 100, 110이면 평균은 100이다. $s_R$을 이 반환들의 표본 표준편차라 쓰면 앞서 정의한 $K-1$ 분모의 식에서

$$
s_R=\sqrt{\frac{(90-100)^2+(100-100)^2+(110-100)^2}{3-1}}=10.
$$

`100 ± 10`이라고만 쓰면 세 번의 실행 결과인지 여러 시드 평균인지 알기 어려우므로 episode 수와 시드 수도 함께 적는다. 전문가와 BC를 비교할 때 평가 환경의 초기 상태 범위를 같게 맞추는 것도 중요하다.

## 4. 하이퍼파라미터 실험

하나의 요인에 대해 기본 설정을 포함한 **네 가지 이상의 값**을 비교한다. 예를 들어 시연량을 바꾸면 다른 조건인 네트워크 크기·훈련 단계·평가 episode를 고정한다. 여러 조건을 동시에 바꾸면 어느 요인이 성능 차이를 만들었는지 알기 어렵다.

고를 수 있는 변수에는 정책 학습 gradient step 수(num_agent_train_steps_per_iter, 기본 1000), 수집 데이터 양(batch_size, 기본 1000), 지도학습 minibatch 크기(train_batch_size, 기본 100), MLP 층 수(n_layers, 기본 2), 폭(size, 기본 64), 학습률(learning_rate, 기본 $5\times10^{-3}$)이 있다. 예를 들어 데이터 양을 고르면 **기본값 1000을 포함한 네 값**을 같은 환경에서 시험하고, 선택 이유·각 값·평가 평균 반환을 그래프와 설명에 함께 적는다. 여기에 나열한 값은 starter 설정의 기준값이지 모든 환경에서 최적인 값은 아니다.

가로축은 바꾼 변수, 세로축은 평가 반환의 평균으로 그리고 가능하면 표준편차나 여러 시드 결과를 표시한다. 시연량을 늘렸는데 성과가 멈춘다면 모델 용량보다 시연의 다양성이나 상태 분포 이동이 병목일 수 있다. 학습 단계를 늘렸는데 훈련 손실만 내려간다면 과적합 또는 배포 분포 차이를 의심할 수 있다.

데이터 양을 바꿀 때는 **환경 단계 수, gradient update 수, 전문가 질의 수**를 따로 기록한다. 같은 1000번의 업데이트라도 데이터가 적은 조건에서는 각 표본을 더 자주 반복해서 보므로, 데이터 다양성의 효과와 반복 학습의 효과를 구분해 해석해야 한다.

## 5. DAgger의 반복

BC가 만든 초기 정책으로 환경을 실행해 현재 정책이 방문한 상태를 모은다. 반복 번호를 $k$, 현재 정책을 $\pi_k$, 그 방문 상태의 분포를 $d_{\pi_k}$라 쓰자. 전문가 정책 $\pi^*$에 상태 $s$를 입력해 교정 행동 $\pi^*(s)$를 얻고, 기존 시연 집합 $\mathcal D_k$에 합친다.

$$
\mathcal D_{k+1}=\mathcal D_k\cup
\{(s,\pi^*(s)):s\sim d_{\pi_k}\}.
$$

재라벨링 함수는 **학습 정책이 방문한 상태**에서 전문가가 고를 행동을 질의한다. 기존 시연을 다시 학습하는 것과 달리, 정책의 실수로 생긴 낯선 상태까지 훈련 데이터에 넣는 과정이다. 반복마다 추가한 라벨 수와 평가 반환으로 이 교정의 효과를 볼 수 있다.

<details><summary>DAgger 곡선이 매 반복 항상 올라가야 할까?</summary><p>그렇지 않다. 유한한 시연, 정책 최적화 오차, 환경의 무작위성 때문에 평가 반환은 출렁일 수 있다. 여러 반복과 가능한 경우 여러 시드의 경향을 보며 BC와 같은 조건에서 비교한다.</p></details>

차선 중앙의 $s_0$만 배운 BC가 실행 중 왼쪽으로 치우친 $s_1$에 도달했다고 하자. 이때 학습 정책의 행동을 그대로 라벨로 쓰면 잘못된 조향을 반복해서 배울 수 있다. DAgger는 전문가의 $\pi^*(s_1)$을 라벨로 붙여, 이탈한 상태에서 중앙으로 돌아오는 **복구 행동**을 학습하게 한다.

<details><summary>전문가 라벨을 매 단계 받을 수 없으면?</summary><p>질의 비용이 크면 위험하거나 불확실한 상태를 우선 선택해 사람에게 묻는 방식을 고려할 수 있다. 다만 그 경우 모든 방문 상태에 전문가 라벨을 붙이는 표준 DAgger와 데이터 분포가 달라지므로, 질의 기준과 횟수를 실험에 기록해야 한다.</p></details>

## 6. BC와 DAgger 비교

앞서 BC를 시험한 **같은 두 환경**에서 DAgger 반복 횟수에 따른 평균 반환 곡선을 그린다. 비교 기준선으로 BC와 전문가의 성과를 함께 표시하면 분포 이동 교정의 효과를 해석하기 쉽다. DAgger가 개선되어도 전문가까지 닿지 못한다면 전문가 라벨의 부족, 현재 정책이 방문한 상태의 다양성, 정책 표현력이나 최적화 설정을 살핀다. 두 환경의 그래프에는 환경 이름, 네트워크 구조, 학습 데이터 양과 반복 수를 명시한다.

곡선의 가로축이 반복 횟수이면 각 반복에서 추가한 데이터 양도 설명해야 한다. 반복 수가 같은 두 실험이라도 한 번에 수집한 상태가 다르면 사용한 전문가 피드백 예산이 다르기 때문이다.

## 결과를 정리하는 형식

| 항목 | 기록할 내용 | 해석할 질문 |
| --- | --- | --- |
| BC 성능 | 환경별 평균 반환과 표준편차 | 시연 행동을 실제 실행에서 재현했나? |
| 행동 영상 | 평가 rollout의 대표 장면 | 어느 단계에서 정책이 이탈하나? |
| 변수 실험 | 네 가지 이상 설정과 동일한 평가 조건 | 데이터·모델·업데이트 중 무엇이 병목인가? |
| DAgger 곡선 | 두 과업의 반복별 평균 반환 | 교정 데이터가 분포 이동을 줄였나? |
| 비교 설명 | 전문가·BC·DAgger, 데이터 예산 | 차이를 한 요인으로 과장하지 않았나? |

보고서에는 실제 실행한 설정과 결과를 쓴다. 보고서 PDF와 필요한 코드·노트북을 하나의 압축 파일로 묶고, 영상과 TensorBoard 로그는 제외한다. 과제의 압축 파일 크기 기준은 **20 MB 미만**이다.
