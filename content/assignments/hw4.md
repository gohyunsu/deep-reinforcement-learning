# 과제 4 · Soft Actor-Critic

연속 행동에서는 행동 후보를 모두 열거할 수 없다. SAC는 actor에서 행동을 뽑고 critic으로 평가한다. Critic을 학습할 때에는 다음 상태의 Q가 회귀 목표가 되고, actor를 학습할 때에는 현재 행동의 Q가 그 행동을 개선하는 신호가 된다. 엔트로피 보너스와 두 가지 actor 미분을 이 구분에서 출발해 구현한다.

## 1. 코드 구조와 한 번의 학습 순서

`run_hw4.py`가 환경·replay·평가를 연결하고, `sac_agent.py`가 actor와 critic의 업데이트를 담당한다. 이산 행동이 $m$개인 DQN은 한 상태에서 Q값 $m$개를 출력한다. 여기서는 `state_action_value_critic.py`가 연속 행동 쌍 $(s,a)$를 받아 **스칼라** $Q(s,a)$를 낸다. `mlp_policy.py`는 행동분포를 만들고, `experiments/sac/*.yaml`이 실험별 설정을 고정한다.

```text
환경에서 (s,a,r,s',done) 수집 → replay에 저장
replay batch → target critic으로 y 계산 → critic 손실
같은 batch의 상태 → actor 손실 → actor 갱신
hard 또는 soft target 갱신 → 평가·기록
```

### 실행 TODO · `run_hw4.py`

처음 `random_steps` 동안은 환경의 행동공간에서 표본을 뽑는다. 이후의 행동 선택 TODO는 `agent.get_action(observation)`으로 채운다. `training_starts`에 도달하면 두 번째와 세 번째 TODO에서 minibatch를 뽑고 학습한다. 탐색 종료와 학습 시작을 정하는 두 step은 별개다.

```python
# Action selection
if step < config["random_steps"]:
    action = env.action_space.sample()
else:
    action = agent.get_action(observation)

# After the starter inserts the transition and handles the episode boundary
if step >= config["training_starts"]:
    batch = replay_buffer.sample(config["batch_size"])
    batch = ptu.from_numpy(batch)
    update_info = agent.update(**batch, step=step)
```

버퍼의 키 `observations, actions, rewards, next_observations, dones`는 `update`의 매개변수와 일치한다. 행동은 환경에 넣을 NumPy 배열이며, replay batch를 학습 함수로 넘기기 직전에 tensor로 바꾼다.

환경의 `done`은 실제 종료, `truncated`는 시간 제한이다. 둘 다 rollout을 끝내지만 TD target의 종료 마스크에는 `done`을 쓴다. Reset 뒤의 새 전이는 초기화 함수가 돌려준 관측에서 시작한다.

## 2. Critic의 bootstrap과 target 갱신

한 전이를 $(s,a,r,s',d)$라 쓰자. $d=1$은 실제 종료, $\gamma$는 할인율이다. Online critic의 파라미터는 $\phi$, target critic의 파라미터는 $\bar\phi$, 정책은 $\pi_\theta$다. 먼저 다음 행동 $a'\sim\pi_\theta(\cdot\mid s')$를 뽑아 목표 $y=r+\gamma(1-d)Q_{\bar\phi}(s',a')$를 만든다. Critic은 이 목표를 고정하고 $(Q_\phi(s,a)-y)^2$의 batch 평균을 줄인다. 목표까지 함께 미분하면 ‘현재 예측을 고정된 목표에 맞춘다’는 TD 업데이트가 달라지므로 target은 `no_grad`에서 계산한다.

Target은 설정에 따라 hard 또는 soft 방식으로 갱신한다. Hard 갱신은 `target_update_period`마다 $\bar\phi\leftarrow\phi$로 복사하고, soft 갱신은 매 단계 $\bar\phi\leftarrow(1-\tau)\bar\phi+\tau\phi$로 조금씩 바꾼다. $\tau$는 새 파라미터의 반영 비율이므로 작을수록 목표가 천천히 움직인다.

Pendulum의 첫 sanity run에서는 critic이 예측하는 값의 크기를 살펴본다. 아래 계산은 초기 정책에서 매 단계 비슷한 보상이 나온다는 근사다. 매 단계 보상이 $-10$으로 계속된다면 $Q\approx-10/(1-0.99)=-1000$이다. 로그의 약 $-700$은 실제 보상과 episode 길이가 이 단순한 가정과 다르기 때문에 나올 수 있다.

## 3. 엔트로피와 actor 손실

상태 $s$에서 정책이 행동을 얼마나 넓게 뽑는지는 엔트로피 $\mathcal H(\pi_\theta(\cdot\mid s))=\mathbb E_{a\sim\pi_\theta}[-\log\pi_\theta(a\mid s)]$로 나타낸다. 코드의 `temperature`에 해당하는 $\alpha\ge0$를 곱하면, actor가 높이는 목적은 $\mathbb E_a[Q_\phi(s,a)-\alpha\log\pi_\theta(a\mid s)]$다. 다음 상태의 행동도 같은 기준으로 평가하면 soft target이 나온다.

$$
y=r+\gamma(1-d)\left[Q_{\bar\phi}(s',a')-\alpha\log\pi_\theta(a'\mid s')\right]
$$

이 식은 Q와 엔트로피를 같은 $a'$에서 평가한 한 표본 추정이다. 아래 과제 구현은 엔트로피를 별도 표본으로 추정하지만 평균은 같다. Actor 코드의 `loss - self.temperature * entropy`는 위 최대화 목적 전체에 음의 부호를 붙여 최소화한 것이다.

### 분포와 배열 모양

Batch 크기를 $B$, 행동 차원을 $d_a$라 하면 행동은 `[B,d_a]`, 로그밀도와 엔트로피는 `[B]`다. 과제 1·2의 `Normal`과 달리 이 과제의 분포는 `Independent(..., 1)`로 행동 차원을 이미 묶는다. 따라서 `log_prob` 뒤에서 다시 `sum(-1)`하면 batch까지 합쳐 버린다. [PyTorch 분포 문서](https://docs.pytorch.org/docs/stable/distributions.html#torch.distributions.independent.Independent)

```python
def entropy(self, action_distribution):
    action = action_distribution.rsample()    # [B, d_a]
    return -action_distribution.log_prob(action)  # [B]
```

`rsample`은 정책 파라미터에서 표본까지 미분 경로를 유지한다. 엔트로피로 actor를 학습할 때는 분포뿐 아니라 그 분포에서 나온 표본의 변화도 미분한다. Critic target에서는 대괄호 안의 미래 가치를 고정하므로 계산 전체를 `no_grad`로 감싼다. Pendulum의 엔트로피 학습 실험에서는 구간 $[-1,1]$의 균등분포 값 $\log2\approx0.69$를 기준으로 본다.

<details><summary>tanh로 행동을 제한하면 로그밀도는 어떻게 달라질까?</summary><p>변환 전 Gaussian 표본을 $u$, 실제 행동을 $a=\tanh u$라 하자. 변수변환 공식으로 $\log\pi(a\mid s)=\log p_U(u\mid s)-\sum_j\log(1-a_j^2)$다. $p_U$는 변환 전 밀도, $j$는 행동 차원이며 $da_j/du_j=1-a_j^2$가 보정항을 만든다. 스타터의 `TanhTransform`이 이 계산을 맡는다. Gaussian 로그밀도만 사용하면 실제 행동분포와 다른 엔트로피를 최적화하게 된다.</p></details>

### 같은 actor 목적을 미분하는 두 경로

상태 $s$와 critic을 고정하고 $F(\theta;s)=\mathbb E_{a\sim\pi_\theta}[Q_\phi(s,a)]$를 미분하자. 적분형 $F=\int\pi_\theta(a\mid s)Q_\phi(s,a)\,da$에 $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\log\pi_\theta$를 대입하면 $\nabla_\theta F=\mathbb E_a[Q_\phi(s,a)\nabla_\theta\log\pi_\theta(a\mid s)]$다. 즉 REINFORCE에서는 표본 행동과 그 Q를 고정하고 로그밀도만 미분한다.

Reparameterization은 평균 $\mu_\theta(s)$와 표준편차 $\sigma_\theta(s)$에 독립 표준정규 잡음 $\xi$를 적용해 행동 $a=f_\theta(s,\xi)=\mu_\theta(s)+\sigma_\theta(s)\odot\xi$를 만든다. $\odot$는 원소별 곱이다. Tanh 정책에서는 여기에 tanh를 한 번 더 적용한다. 미분과 기대값을 교환할 수 있다고 가정하면, 잡음의 분포는 $\theta$와 무관하므로 연쇄법칙을 적용할 수 있다.

$$
\nabla_\theta F
=\mathbb E_\xi[
   (D_\theta f_\theta(s,\xi))^{\mathsf T}
   \nabla_a Q_\phi(s,a)\vert_{a=f_\theta(s,\xi)}
 ].
$$

$D_\theta f_\theta$는 파라미터 변화에 따른 행동의 Jacobian이다. 이번에는 Q의 행동 미분을 거쳐 actor까지 경사가 이어져야 한다.

```python
def actor_loss_reinforce(self, obs):
    dist = self.actor(obs)
    with torch.no_grad():
        action = dist.sample((self.num_actor_samples,))  # [M, B, d_a]
        repeated_obs = obs[None].expand(self.num_actor_samples, -1, -1)
        q = self.critic(repeated_obs, action).mean(dim=0)  # [M, B]
    logp = dist.log_prob(action)                         # [M, B]
    loss = -(logp * q).mean()
    return loss, self.entropy(dist).mean()

def actor_loss_reparametrize(self, obs):
    dist = self.actor(obs)
    action = dist.rsample()                              # [B, d_a]
    loss = -self.critic(obs, action).mean()
    return loss, self.entropy(dist).mean()
```

여기서 $M$은 상태별 행동 표본 수다. REINFORCE는 `log_prob`를 통해, reparameterization은 행동과 Q를 통해 actor로 경사를 보낸다. 따라서 전자의 `log_prob`를 `no_grad`에 넣거나 후자의 행동·Q를 `detach`하면 학습에 필요한 경로가 끊긴다.

`update_actor`는 반환된 `loss`에서 `self.temperature * entropy`를 빼고 actor optimizer를 실행한다. 이 과제의 actor는 여러 critic의 **평균**을 사용한다. Entropy sanity 설정의 `actor_gradient_type="none"`에서는 Q 항을 빼고 엔트로피만 최적화한다. 다음 절의 `min`은 critic의 target backup에 적용한다.

## 4. 두 critic의 backup이 다른 이유

`q_backup_strategy`에는 `[2,B]`의 target Q가 들어온다. `doubleq`는 두 행을 바꿔 각 critic이 상대 critic의 예측을 목표로 쓰게 한다. `min`은 표본별로 작은 값을 골라 두 critic 모두의 목표로 쓴다. 같은 표본의 예측이 8과 3이면 전자의 목표 입력은 3과 8, 후자는 3과 3이다. 두 망의 역할을 바꾸는 방식과 낙관적인 예측을 억제하는 방식의 차이다.

```python
if self.target_critic_backup_type == "doubleq":
    next_qs = next_qs.flip(0)                   # [2, B]
elif self.target_critic_backup_type == "min":
    next_qs = next_qs.min(dim=0).values          # [B]
if next_qs.ndim == 1:
    next_qs = next_qs[None].expand(self.num_critic_networks, -1)
```

이제 `update_critic`의 TODO에서 다음 행동을 뽑고 target critic을 호출한다. `next_qs`와 `target_values`는 모두 `[C,B]`이며 $C$는 critic 수다. 보상과 종료 마스크 앞에 축을 하나 더해 모든 critic에 같은 전이를 적용한다. `self.entropy`는 Q 평가와 별도의 행동을 뽑아도 엔트로피의 기댓값은 같다.

```python
with torch.no_grad():
    next_action_distribution = self.actor(next_obs)
    next_action = next_action_distribution.sample()
    next_qs = self.target_critic(next_obs, next_action)
    next_qs = self.q_backup_strategy(next_qs)
    if self.use_entropy_bonus and self.backup_entropy:
        next_action_entropy = self.entropy(next_action_distribution)
        next_qs = next_qs + self.temperature * next_action_entropy[None]
    alive = (1 - done.float())[None]
    target_values = reward[None] + self.discount * alive * next_qs
q_values = self.critic(obs, action)
loss = self.critic_loss(q_values, target_values)
self.critic_optimizer.zero_grad()
loss.backward()
self.critic_optimizer.step()
```

샘플의 실제 종료 여부 `done`이 참이면 두 critic 모두 목표가 즉시 보상으로 돌아간다. `update`의 세 TODO는 같은 minibatch로 critic을 `num_critic_updates`번 학습하고, actor를 한 번 갱신하고, 설정에 맞춰 target을 갱신하는 일이다. Actor 손실에서 Q를 통과해 미분하더라도 실행하는 optimizer는 actor의 것이다.

```python
critic_infos = []
for _ in range(self.num_critic_updates):
    critic_infos.append(self.update_critic(
        observations, actions, rewards, next_observations, dones
    ))
actor_info = self.update_actor(observations)

if self.target_update_period is not None:
    if step % self.target_update_period == 0:
        self.update_target_critic()
else:
    self.soft_update_target_critic(self.soft_target_update_rate)
```

이후 스타터가 critic 로그를 평균하고 두 학습률 schedule을 한 번씩 진행한다. 예를 들어 hard 갱신 주기가 10이면 step 19에서는 target을 유지하고 step 20에서는 복사한다. Soft 설정이면 매 step에서 지정한 비율만 반영한다.

## 5. 실험과 해석의 기준

1. **Pendulum sanity:** `sanity_pendulum_1.yaml`의 Q 추세와 $-10/(1-\gamma)$ 계산을 설명한다. `sanity_pendulum_2.yaml`의 엔트로피가 $\log2$ 근처로 가는지도 확인한다.
2. **REINFORCE:** InvertedPendulum에서 평가 반환이 약 1000에 접근하는 곡선을 제시한다. HalfCheetah의 `reinforce1`은 50만 단계 이내 한 번 이상 양의 반환, `reinforce10`은 한 번 이상 1000을 넘는지 점검하고 **두 곡선을 한 그래프**에서 비교한다.
3. **Reparameterization:** InvertedPendulum의 반환 약 1000을 확인한다. HalfCheetah는 한 번 이상 5000을 넘는지 점검하고 `reinforce1`·`reinforce10`·`reparametrize` 세 곡선을 같은 축에서 비교한다. 선택적 Humanoid 실험은 별도다.
4. **Hopper bias:** 같은 seed 49로 `hopper.yaml`, `hopper_doubleq.yaml`, `hopper_clipq.yaml`을 실행해 **eval_return과 q_values 두 지표**를 함께 그린다. 높은 Q만으로 좋은 정책을 결론내리지 않는다.

실제 점수의 우열은 실행 결과로만 쓴다. 모든 그래프에 환경·설정·환경 단계 축을 밝히고, 코드와 보고서 PDF를 한 압축 파일에 넣는다. 영상과 로그는 빼고 **20 MB 미만**으로 제출한다.
