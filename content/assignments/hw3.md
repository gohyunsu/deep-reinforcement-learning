# 과제 3 · DQN과 Double DQN

과제 3은 replay에 저장한 전이로 Q함수를 학습하고, 그 값이 가장 큰 행동을 선택하는 DQN을 구현한다. CartPole의 상태 벡터와 Atari의 화면은 입력 형태가 다르지만 TD 목표를 만드는 원리는 같다. 이어서 Double DQN으로 행동 선택과 가치 평가를 분리하고, 그 변화가 예측 Q와 실제 반환에 어떻게 나타나는지 살펴본다.

## 먼저 확인하는 DQN T/F

1. **“Q-learning은 off-policy sample을 활용할 수 없어서 표본 효율이 낮다” — F.** 행동을 수집한 정책과 Bellman 목표의 greedy 정책이 달라도 transition으로 학습할 수 있다. Replay를 이용한 재사용도 가능하다.
2. **“Actor가 없으면 연속 행동의 모든 후보 Q값을 평가해 최대 행동을 고르기 어렵다” — T.** 이산 행동의 유한 목록과 달리 연속 행동은 무한히 많아 전수 열거할 수 없다. 다만 최적화 자체가 수학적으로 불가능하다는 뜻은 아니며, DDPG 등은 actor로 최대화를 근사한다.
3. **“같은 신경망으로 현재 Q와 목표 Q를 모두 만들면 moving target 문제가 생기므로, 안쪽 학습 반복에서는 고정된 target network를 쓸 수 있다” — T.** 온라인 망을 갱신하는 동안 target 망을 한동안 고정해 회귀 목표의 급격한 변화를 늦춘다.
4. **“학습이 진행될수록 보통 $\epsilon$을 키워 탐색을 늘린다” — F.** 대개 초기에 크게 탐색하고 이후 $\epsilon$을 낮춰 학습한 행동을 더 많이 활용한다.

## 1. DQN의 한 번의 업데이트

전이 $(s_t,a_t,r_t,s_{t+1},d_t)$에서 $s_t$는 현재 상태, $a_t$는 행동, $r_t$는 즉시 보상, $s_{t+1}$은 다음 상태, $d_t\in\{0,1\}$은 **환경의 실제 종료** 표시다. 온라인 Q망의 매개변수를 $\theta$, 느리게 갱신되는 target 망의 매개변수를 $\bar\theta$, 할인율을 $\gamma$라 두자. 이산 행동에서 DQN의 목표와 제곱 TD 손실은

$$
y_t=r_t+\gamma(1-d_t)\max_{a'}Q_{\bar\theta}(s_{t+1},a'),
\qquad
L(\theta)=\mathbb E_{(s_t,a_t,r_t,s_{t+1},d_t)\sim\mathcal D}
\bigl[(Q_\theta(s_t,a_t)-y_t)^2\bigr].
$$

$\mathcal D$는 replay buffer의 전이 분포다. 계산한 $y_t$는 현재 온라인 망의 gradient가 흘러들지 않도록 고정된 target으로 취급한다. 실제로 종료한 상태라면 $d_t=1$이므로 다음 상태의 가치는 더하지 않는다. 예를 들어 $r_t=2$, $\gamma=0.9$, 다음 상태의 최대 target Q가 4라면 비종료 전이의 목표는 $5.6$이고, 종료 전이의 목표는 $2$다.

**시간 제한으로 수집을 멈춘 것**과 MDP가 실제로 종료한 것은 다르다. 계속되는 과업이라면 reset하더라도 TD 목표의 마스크는 $d_t=0$이고, 실제 종료에서는 $d_t=1$이다.

이 과제의 `run_hw3.py`는 `truncated` 전이를 replay에 **넣지 않고** reset하므로, 잘린 마지막 전이에는 TD 목표를 계산하지 않는다. 평가용 `sample_trajectory`는 `terminated or truncated`에서 수집을 멈추고, `terminal` 배열에는 실제 종료인 `terminated`만 기록한다.

### 에이전트 TODO · `dqn_agent.py`

`get_action`은 관측 하나를 batch로 만들고, 무작위 분기와 greedy 분기 모두 길이 1인 정수 tensor를 만든다. 마지막 `.item()`으로 환경에 줄 정수 하나를 얻는다. $\epsilon=1$이면 전부 탐색, $\epsilon=0$이면 전부 greedy다.

```python
def get_action(self, observation, epsilon=0.02):
    observation = ptu.from_numpy(np.asarray(observation))[None]
    with torch.no_grad():
        if np.random.random() < epsilon:
            action = torch.randint(
                self.num_actions, (1,), device=observation.device
            )
        else:
            action = self.critic(observation).argmax(dim=1)
    return ptu.to_numpy(action).squeeze(0).item()
```

`update_critic`에서는 batch 크기를 $B$, 행동 수를 $m$이라 할 때 Q 출력이 $[B,m]$이다. 각 표본의 행동 번호로 열 하나를 골라 $[B]$인 보상 및 종료 마스크와 짝짓는다. `keepdim=True`를 쓰면 다음 행동 번호가 $[B,1]$로 유지되어 바로 `gather`에 넣을 수 있다.

```python
# update_critic: compute the fixed target, then the trainable prediction.
with torch.no_grad():
    next_qa_values = self.target_critic(next_obs)  # [B, m]
    if self.use_double_q:
        next_action = self.critic(next_obs).argmax(dim=1, keepdim=True)
    else:
        next_action = next_qa_values.argmax(dim=1, keepdim=True)
    next_q_values = next_qa_values.gather(1, next_action).squeeze(1)
    target_values = reward + self.discount * (1 - done.float()) * next_q_values

qa_values = self.critic(obs)
q_values = qa_values.gather(1, action.long()[:, None]).squeeze(1)
loss = self.critic_loss(q_values, target_values)
```

예를 들어 Q 출력이 `[[1, 4], [7, 2]]`이고 실제 행동이 `[0, 1]`이면 현재 Q는 `[1, 2]`다. 각 행의 최댓값 `[4, 7]`을 쓰면 실행하지 않은 행동의 가치를 갱신하게 된다. `.squeeze(1)`은 $B=1$일 때도 batch 축을 남긴다.

스타터는 이 손실로 gradient를 초기화하고, 역전파·gradient clipping·optimizer step·학습률 갱신을 진행한다. $i$번째 표본의 고정된 목표를 $y_i$라 하면 MSE의 기울기는 $\frac{2}{B}\sum_i(Q_\theta(s_i,a_i)-y_i)\nabla_\theta Q_\theta(s_i,a_i)$다. 그래서 현재 Q는 `no_grad` 밖에서 구한다. `update`는 이 함수를 한 번 실행한 뒤 정해진 step에서만 갱신된 critic을 target으로 복사한다.

```python
def update(self, obs, action, reward, next_obs, done, step):
    critic_stats = self.update_critic(obs, action, reward, next_obs, done)
    if step % self.target_update_period == 0:
        self.update_target_critic()
    return critic_stats
```

### 실행 TODO · `run_hw3.py`

학습 단계에는 탐색 스케줄의 `epsilon`을 넘긴다. 일반 버퍼는 현재·다음 관측을 모두 저장하고, Atari용 버퍼는 다음 관측의 마지막 frame만 저장한다. Atari 분기의 나머지 frame은 이전 단계 또는 reset 때 저장되어 있다. 다음 코드는 스타터에서 비어 있던 부분과 그 주변의 제어 흐름을 보여 준다. Episode 로그는 reset 분기에 그대로 둔다.

```python
action = agent.get_action(observation, epsilon)
next_observation, reward, terminated, truncated, info = env.step(action)
next_observation = np.asarray(next_observation)

if not truncated:
    if isinstance(replay_buffer, MemoryEfficientReplayBuffer):
        replay_buffer.insert(action, reward, next_observation[-1], terminated)
    else:
        replay_buffer.insert(
            observation=observation, action=action, reward=reward,
            next_observation=next_observation, done=terminated,
        )

if terminated or truncated:
    reset_env_training()
else:
    observation = next_observation

if step >= config["learning_starts"]:
    batch = replay_buffer.sample(config["batch_size"])
    batch = ptu.from_numpy(batch)
    update_info = agent.update(
        batch["observations"], batch["actions"], batch["rewards"],
        batch["next_observations"], batch["dones"], step,
    )
```

두 버퍼의 `sample`은 같은 키를 돌려주므로 이후 DQN 코드는 같다. `update`의 매개변수는 `obs, action, reward, next_obs, done`이라 사전 키와 이름이 다르다. 위처럼 각 값을 위치에 맞춰 넘긴다.

### 평가 TODO · `utils.sample_trajectory`

매 단계에 최신 `ob`로 행동을 고른다. 평가는 학습용 탐색 스케줄을 사용하지 않는다. 스타터는 아래 세 줄 다음에 현재 관측, 행동, 보상, 다음 관측, `terminated`를 저장하고 `ob = next_ob`로 진행한다. `rollout_done`이 참이면 마지막 전이를 저장한 뒤 끝난다.

```python
ac = agent.get_action(ob, epsilon=0.0)
next_ob, rew, terminated, truncated, info = env.step(ac)
rollout_done = terminated or truncated
```

## 2. Replay, target 망과 탐색

연속된 전이는 비슷한 상태를 담는 경우가 많다. Replay에서 무작위 minibatch를 뽑으면 이런 상관을 줄이면서 과거 경험을 다시 쓸 수 있다. Target network는 다른 문제를 다룬다. 온라인 망보다 천천히 갱신해, 예측을 바꿀 때 회귀 목표까지 즉시 움직이는 것을 늦춘다.

행동을 고를 때 $\epsilon$-greedy는 확률 $\epsilon$로 무작위 행동을, 나머지 확률로 $\arg\max_a Q_\theta(s,a)$를 선택한다. 행동이 $m$개이고 최대 Q의 행동이 하나라면, 그 행동도 무작위 탐색에 포함되므로 전체 선택확률은 $1-\epsilon+\epsilon/m$이다. 학습 초반에는 $\epsilon$을 크게 두어 다양한 전이를 모으고 이후 낮춘다. 평가는 학습 중 탐색 설정과 별도로 정한다.

Atari 화면에서는 한 프레임이 이동 방향을 알려주지 않을 수 있다. grayscale 변환은 색 차원을 줄이고, frame skip은 몇 단계 동안 같은 행동을 유지하며, frame stack은 연속 프레임을 묶어 시간 정보를 일부 되살린다. 화면 입력과 CartPole의 낮은 차원 상태 벡터는 네트워크 입력층이 다르지만 TD 목표의 수학은 같다.

Atari 설정은 원본 RGB 화면을 $84\times84$ grayscale로 바꾼다. Frame skip으로 같은 행동을 최대 4 frame 유지하고, 최근 네 grayscale frame을 쌓아 $[4,84,84]$ 관측을 만든다. Critic에는 이 관측 앞에 batch 축이 하나 더 붙는다. 스타터 구현에는 이와 함께 학습률 감소 schedule과 gradient norm clipping도 들어 있다. Clipping은 gradient norm이 임계값을 넘을 때 전체 gradient를 같은 방향으로 축소한다. 이런 장치는 알고리즘의 Bellman 목표와 별도로 **최적화의 안정성**을 위한 것이다.

## 3. Double DQN의 선택·평가 분리

Q 추정에 잡음이 있을 때 $\max_a \hat Q(s',a)$는 우연히 크게 나온 행동을 고른다. 모든 행동의 참값이 0인 one-step 문제에서도 추정치들의 최댓값의 기댓값은 보통 0보다 크다. 행동 후보가 많아지면 큰 양의 잡음이 선택될 기회도 늘어난다.

Double DQN은 다음 행동을 온라인 망으로 고르고 그 행동을 target 망으로 평가한다.

$$
a^*=\arg\max_{a'}Q_\theta(s_{t+1},a'),\qquad
y_t^{\rm Double}=r_t+\gamma(1-d_t)Q_{\bar\theta}(s_{t+1},a^*).
$$

온라인 망이 우연히 높게 평가해 고른 행동도 target 망에서는 낮게 평가될 수 있다. 이렇게 선택과 평가를 나누면 같은 양의 오차가 두 번 쓰이는 효과를 줄인다. 다만 두 망의 오차가 완전히 독립은 아니므로 편향이 남을 수 있다. 일반 DQN은 이 두 역할을 모두 target 망에 맡긴다.

### Toy 실험의 두 질문

Toy 환경은 상태 하나와 행동 $m$개를 가진 한 단계 문제다. 모든 행동의 실제 기대 보상은 $\mu=0$이고 관측 보상은 $r\sim\mathcal N(0,1)$이다. 따라서 실제 $Q(s,a)$는 모든 $a$에서 0이다. 그런데 각 행동의 noisy 추정치를 독립인 $X_1,\ldots,X_m$이라 하면, 하나만 골라 평가하는 값의 기댓값은 0이어도 $\mathbb E[\max_i X_i]>0$이다. $m$이 커질수록 양의 잡음 중 더 큰 것이 선택될 기회가 늘어난다. 표준정규 잡음의 이상화에서는 최댓값의 대표적인 크기가 큰 $m$에 대해 대략 $\sqrt{2\log m}$로 자란다.

Double 추정의 직관은 **한 추정치로 선택하고 독립적인 다른 추정치로 평가**하는 데 있다. 두 번째 추정치를 $Y_i$라 하고 $I=\arg\max_iX_i$라 하면, 각 $Y_i$가 평균 0이고 선택에 쓰인 $X$들과 독립인 이상화에서

$$
\mathbb E[Y_I]
=\sum_{i=1}^{m}P(I=i)\mathbb E[Y_i\mid I=i]
=\sum_{i=1}^{m}P(I=i)\cdot0=0.
$$

실습에서는 $m=2,4,8,\ldots,1024$로 늘리며 **single-Q와 double-Q의 추정 오차를 같은 그래프에서 비교**한다. 실제 Double DQN의 두 망은 완전히 독립이지 않으므로 toy의 0 기대 오차를 그대로 보장하지는 않는다. 그래프에서 행동 수에 따른 오차 추세와 두 추정의 차이를 설명하면 된다.

`run_ddqn_toy_exp.py`의 세 TODO는 행동별 추정치 저장, single-Q 평가, double-Q 평가다. 한 번 실행해 받은 보상을 해당 행동의 Q로 저장한다. 두 Q 테이블은 각각 새로 표본을 모으므로, 선택에 쓴 양의 잡음이 두 번째 테이블에 그대로 들어가지 않는다.

```python
def estimate_q_values(env, q_table):
    for action in range(env.action_space.n):
        env.reset()
        _, reward, _, _, _ = env.step(action)
        q_table[action] = reward
    return q_table

def q_learning_value(q_values):
    action = torch.argmax(q_values)
    return q_values[action]

def double_q_learning_value(q_values, q_prime_values):
    action = torch.argmax(q_values)
    return q_prime_values[action]
```

`q_values=[2,-1]`과 `q_prime_values=[-0.5,1.5]`를 넣으면 single은 2, double은 −0.5다. Double에서 두 번째 배열의 최댓값 1.5를 골랐다면 선택·평가를 분리한 것이 아니다.

## 4. 실험 결과를 해석하는 순서

CartPole-v1에서는 DQN을 **seed 1·2·3**으로 실행해 평가 반환을 세 시드의 평균과 표준편차로 그린다. 세로축은 eval_return, 가로축은 학습 환경 단계 수로 맞춘다. 원래 설정의 점검 목표는 약 30만 단계 부근에 반환 500에 가까워지는 것이다. 이는 관찰 결과를 대신하지 않는다.

학습률 비교에서는 기본 **0.001**과 변경 설정 **0.05**를 CartPole-v1에서 비교한다. 예측 Q값, critic error, 평가 반환의 **세 그래프**에 각각 두 곡선을 그린다. 큰 학습률에서는 Q의 급격한 변화가 bootstrap 목표에도 전파될 수 있다. Q만 커졌는지, 오차와 실제 반환도 함께 변했는지를 시간 순서로 읽으면 학습의 불안정성을 해석할 수 있다.

Atari **Asterix-v5**에서는 Double DQN을 seed 1·2·3으로 학습한다. 세 시드의 평가 반환 평균과 표준편차를 단계 수에 대해 그린다. 과제의 점검 목표는 각 실행에서 평가 반환이 학습 중 한 번 이상 1200을 넘는 것이다. 일시적인 최고점과 전체 학습 곡선의 수준을 구분한다.

마지막 CartPole hyperparameter 실험은 하나의 변수를 골라 **기본값을 포함한 네 값**을 같은 그래프에서 비교한다. learning rate, network architecture, exploration schedule 등이 후보이며 네 설정 파일과 변수 선택 이유를 남긴다. 다른 변수와 평가 방식을 고정해야 네 곡선의 차이를 고른 변수와 연결할 수 있다.

보고서의 결과물은 다음 다섯 묶음으로 확인한다.

1. **CartPole DQN:** 세 seed의 평가 반환 평균·표준편차와 환경 단계 x축.
2. **Learning rate 비교:** Q 예측, critic error, 평가 반환의 세 그래프에서 각각 0.001과 0.05를 비교.
3. **Double Q toy:** 행동 수가 2에서 1024로 커질 때 single·double 추정 오차의 막대그래프.
4. **Asterix Double DQN:** 세 seed의 평균·표준편차 곡선과 각 실행의 최고점.
5. **Hyperparameter:** 기본값 포함 네 값의 평가 반환 곡선, 동일 환경·평가 조건과 변수 선택 이유.

<details><summary>Q값이 높아지는데 실제 성적이 나빠질 수 있나?</summary><p>그렇다. Q는 bootstrap으로 학습된 예측이고 평가 반환은 실제 환경에서 관찰한 결과다. max 연산의 선택 편향, 큰 학습률이나 드문 상태의 추정 오류는 예측만 높일 수 있다. 두 지표의 간격 자체가 중요한 진단 신호다.</p></details>

<details><summary>왜 Double DQN에서도 target network가 필요한가?</summary><p>Double DQN의 target 망은 값 평가를 맡고, 온라인 망은 다음 행동을 고른다. target 망은 원래 DQN에서처럼 목표의 급격한 이동을 늦추는 역할도 계속한다. 선택·평가 분리와 목표 안정화가 동시에 작동한다.</p></details>

보고서 PDF와 코드를 한 압축 파일에 넣고, 영상과 로그는 제외한다. 과제의 압축 파일 크기 기준은 **20 MB 미만**이다.
