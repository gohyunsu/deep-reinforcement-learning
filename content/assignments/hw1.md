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

### 정책 TODO · MLP, 분포, 행동, 손실

`pytorch_util.build_mlp`에서 활성화 함수 이름을 모듈로 바꾸는 부분은 이미 구현되어 있다. 그 아래 TODO에는 은닉층의 선형 변환과 활성화를 차례로 쌓는다. 첫 층의 입력 너비는 `input_size`, 이후에는 직전 층의 출력 너비인 `size`다. 은닉층이 0개면 최종 선형층이 입력을 바로 받는다.

```python
# build_mlp: after converting the activation arguments to modules.
layers = []
in_features = input_size
for _ in range(n_layers):
    layers.extend([nn.Linear(in_features, size), activation])
    in_features = size
layers.extend([nn.Linear(in_features, output_size), output_activation])
return nn.Sequential(*layers)
```

`MLPPolicySL`의 연속 행동 구현에는 세 함수가 필요하다. 배치 크기를 $B$, 관측과 행동의 차원을 각각 $d_s,d_a$라 하자. `forward`는 $[B,d_s]$에서 $[B,d_a]$인 평균을 얻고, 행동 차원별 표준편차 $[d_a]$를 모든 표본에 적용한다. `Normal.log_prob`의 출력도 $[B,d_a]$이므로 행동 축을 먼저 더하면 표본당 로그밀도가 하나씩 남는다.

```python
def forward(self, observation):
    mean = self.mean_net(observation)
    return distributions.Normal(mean, self.logstd.exp())

def get_action(self, obs):
    observation = obs if obs.ndim > 1 else obs[None]
    with torch.no_grad():
        dist = self.forward(ptu.from_numpy(observation))
        action = dist.sample()
    return ptu.to_numpy(action)

def update(self, observations, actions):
    obs = ptu.from_numpy(observations)
    expert_actions = ptu.from_numpy(actions)
    dist = self.forward(obs)
    loss = -dist.log_prob(expert_actions).sum(dim=-1).mean()
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return {"Training Loss": ptu.to_numpy(loss)}
```

`get_action`은 관측 하나에도 batch 축을 붙이며 결과가 $[1,d_a]$다. 아래 rollout에서 환경에 넘길 때만 그 축을 없앤다. DAgger에서는 관측 전체에 질의하므로 $[T,d_a]$를 그대로 보존한다. $T$는 궤적의 단계 수다.

앞의 제곱오차는 분산을 고정했을 때 얻은 식이다. 과제 코드에서는 `logstd`도 학습한다. 한 행동 성분의 표준편차를 $\sigma$, 그 로그를 $u=\log\sigma$라 하면, 음의 로그밀도 $\ell=(a^*-\mu)^2/(2\sigma^2)+\log\sigma+C$는 $\ell=\tfrac12(a^*-\mu)^2e^{-2u}+u+C$가 된다. $\mu$는 예측 평균, $a^*$는 전문가 행동이며 $C$는 두 파라미터와 무관한 상수다. 오차항과 $u$를 각각 미분하면 $\partial\ell/\partial u=-(a^*-\mu)^2e^{-2u}+1$이다. 오차가 현재 표준편차보다 크면 이 표본은 $u$를 올리는 신호를 준다. 실제 갱신은 같은 행동 성분의 여러 표본에서 얻은 신호를 평균한다.

### 수집 TODO · `utils.py`와 `replay_buffer.py`

`rollout_trajectory`에서 관측을 저장한 뒤 행동을 고른다. `step`이 끝난 뒤의 `ob`는 다음 관측이며, 방금 실행한 행동과 같은 인덱스에 놓인다. 종료 판단은 `steps += 1` 뒤에 한다. 스타터의 영상 저장 코드는 반복문에서 행동을 고르기 전에 그대로 실행한다.

```python
# rollout_trajectory
ob, _ = env.reset()
obs, acs, rewards, next_obs, terminals, image_obs = [], [], [], [], [], []
steps = 0
while True:
    # Keep the starter's optional rendering block here.
    obs.append(ob)
    ac = np.asarray(policy.get_action(ob)).reshape(env.action_space.shape)
    acs.append(ac)

    ob, rew, terminated, truncated, _ = env.step(ac)
    steps += 1
    next_obs.append(ob)
    rewards.append(rew)

    rollout_done = terminated or truncated or steps >= max_traj_length
    terminals.append(rollout_done)
    if rollout_done:
        break

return Traj(obs, image_obs, acs, rewards, next_obs, terminals)
```

이 과제의 `terminal`은 수집을 멈췄다는 표시다. 가치학습에서 그 상태의 후속 보상이 실제로 끊겼는지 판단하는 마스크와 구분한다. `rollout_trajectories`는 마지막 궤적을 다 수집하므로 목표 단계 수를 넘길 수 있다. 영상용 `rollout_n_trajectories`는 궤적 개수로 멈춘다.

```python
def rollout_trajectories(env, policy, min_timesteps_per_batch,
                         max_traj_length, render=False):
    trajs = []
    timesteps_this_batch = 0
    while timesteps_this_batch < min_timesteps_per_batch:
        traj = rollout_trajectory(env, policy, max_traj_length, render)
        trajs.append(traj)
        timesteps_this_batch += get_trajlength(traj)
    return trajs, timesteps_this_batch

def rollout_n_trajectories(env, policy, ntraj, max_traj_length, render=False):
    return [
        rollout_trajectory(env, policy, max_traj_length, render)
        for _ in range(ntraj)
    ]
```

`ReplayBuffer.sample_random_data`의 TODO에서는 인덱스 `batch_size`개를 비복원 추출한 뒤 다섯 배열을 같은 인덱스로 자른다. 예를 들어 인덱스가 `[4, 1]`이면 첫 관측은 반드시 원래 4번 전문가 행동과 짝지어야 한다.

```python
idx = np.random.choice(len(self.obs), size=batch_size, replace=False)
return (
    self.obs[idx], self.acs[idx], self.rews[idx],
    self.next_obs[idx], self.terminals[idx],
)
```

### Trainer TODO · 초기 시연, minibatch, DAgger 라벨

`BCTrainer.collect_training_trajectories`에서 저장된 전문가 시연을 읽는 첫 반복은 새 환경 단계를 세지 않는다. 직접 수집한다면 첫 반복에는 `batch_size_initial`, 이후에는 `batch_size`를 단계 수 하한으로 사용한다. 이 함수가 별도로 모으는 영상 궤적은 훈련 버퍼에 합치지 않는다.

```python
def collect_training_trajectories(self, itr, collect_policy,
                                  load_initial_expertdata=None):
    if itr == 0 and load_initial_expertdata is not None:
        with open(load_initial_expertdata, "rb") as data_file:
            loaded_trajs = pickle.load(data_file)
        return loaded_trajs, 0, None

    size_key = "batch_size_initial" if itr == 0 else "batch_size"
    trajs, envsteps_this_batch = utils.rollout_trajectories(
        self.env, collect_policy, self.params[size_key], self.params["ep_len"],
    )
    train_video_trajs = None
    if self.log_video:
        train_video_trajs = utils.rollout_n_trajectories(
            self.env, collect_policy, MAX_NVIDEO, MAX_VIDEO_LEN, render=True,
        )
    return trajs, envsteps_this_batch, train_video_trajs
```

`train_agent`는 한 번 수집한 데이터로 여러 gradient step을 수행한다. `train_batch_size`는 그중 한 step에서 꺼낼 시연 쌍의 수다. 지도학습에 필요한 것은 관측과 라벨 행동이므로 나머지 세 배열은 넘기지 않는다.

```python
def train_agent(self):
    all_logs = []
    for _ in range(self.params["num_agent_train_steps_per_iter"]):
        ob_batch, ac_batch, _, _, _ = self.agent.sample(
            self.params["train_batch_size"]
        )
        all_logs.append(self.agent.train(ob_batch, ac_batch))
    return all_logs

def do_relabel_with_expert(self, expert_policy, trajs):
    for traj in trajs:
        traj["action"] = expert_policy.get_action(traj["observation"])
    return trajs
```

`run_training_loop`는 DAgger에서 재라벨링을 마친 뒤에 `add_to_replay_buffer`를 호출한다. 예를 들어 학습 정책의 실수로 로봇이 왼쪽으로 기울었다면, 그 관측은 그대로 두고 균형을 되찾을 전문가의 행동을 라벨로 삼는다. 궤적의 보상은 원래 실행의 결과로 남는다.

## 3. BC 실험과 숫자의 의미

첫 실험은 **Ant-v4**와 **Walker2d-v4·HalfCheetah-v4·Hopper-v4 중 하나**에서 BC 정책을 평가한다. Ant에서는 전문가 성과의 30% 이상이 구현 점검용 목표다. 전문가 반환은 `Initial_DataCollection_AverageReturn`에서 확인한다. 새 정책은 여러 episode의 실제 반환으로 평가한다.

$K$번의 반환을 $R_1,\ldots,R_K$, 평균을 $\bar R=K^{-1}\sum_{k=1}^K R_k$라 하자. 스타터의 `Eval_StdReturn`은 `np.std` 기본값을 사용해 분산의 분모가 $K$다. 유한 표본으로 분산을 추정할 때 쓰는 $K-1$과 구분해 로그 값을 인용한다. 최대 길이 1000인 환경에서 5000단계를 평가하면 최소 다섯 궤적을 모은다. 표에는 평가 episode 수와 seed도 함께 적는다.

**평가 rollout의 화면 한 장과 설명을 보고서에 넣는다.** 실행 영상을 확인하는 이유는 반환 숫자가 포착하지 못하는 이상 행동을 찾기 위해서다. 로봇이 제자리에서 높은 보상을 받거나 초기 몇 단계만 걷고 넘어지는 모습을 보면 보상 함수와 종료 조건을 다시 볼 수 있다.

반환이 90, 100, 110이라면 평균은 100이고, 스타터의 표준편차는 $\sqrt{(100+0+100)/3}\approx8.16$이다. $K-1$로 나눈 표본 표준편차는 10이다. 전문가와 BC를 비교할 때는 같은 환경과 종료 조건을 적용한다.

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

데이터가 유한하고 환경에 무작위성이 있으므로 평가 반환이 매 반복 오를 필요는 없다. 같은 평가 조건에서 BC 기준선과 비교하고, 반복별 반환과 새로 얻은 전문가 라벨 수를 함께 읽는다.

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
