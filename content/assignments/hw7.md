# 과제 7 · 사람의 선호로 보상 학습

사람은 두 rollout 가운데 더 나은 쪽을 고르고, 보상망은 그 판단에서 매 단계에 줄 점수를 배운다. 그 점수로 환경 보상 배열을 바꾸면 [과제 2의 PPO](hw2.html#part-10)를 다시 쓸 수 있다. PointMaze에서는 synthetic 라벨과 사람 판단의 차이를 보고, Hopper에서는 어느 rollout에서 백플립이 완성됐는지 비교한다.

## 1. 궤적 비교에서 단계별 보상으로

$\tau_j=((s_{j,t},a_{j,t}))_{t=0}^{T_j-1}$는 $j$번째 궤적이며 $T_j$는 그 길이다. $s_{j,t}$와 $a_{j,t}$는 시점 $t$의 관측 벡터와 연속 행동이다. 보상망 $r_\phi(s,a)$는 관측·행동 한 쌍의 점수를 내고, 파라미터 $\phi$는 두 궤적의 점수 차이가 라벨을 설명하도록 학습한다. 궤적 점수를 $U_j=\sum_{t=0}^{T_j-1}r_\phi(s_{j,t},a_{j,t})$로 두면 Bradley–Terry 모형은 다음과 같다.

$$
p_\phi(2\mid\tau_1,\tau_2)
=\frac{e^{U_2}}{e^{U_1}+e^{U_2}}
=\sigma(U_2-U_1),\qquad
\sigma(v)=\frac{1}{1+e^{-v}}.
$$

둘째 등식은 분자와 분모를 $e^{U_2}$로 나누면 얻는다. 점수 차이가 커질수록 높은 쪽을 선호할 확률이 1에 가까워진다. 과제 설정에서는 길이가 같은 전체 궤적의 보상을 **할인 없이 합해** 선호를 예측한다. PPO에서 단계별 예측 보상으로 반환을 만들 때는 기존 할인율을 적용한다.

버퍼의 스칼라 라벨 $m$은 **두 번째 궤적**에 대한 선호 비중이다. 이를 첫 번째와 두 번째 순서의 목표 분포 $\mu=(1-m,m)$로 바꾼다.

| 화면에서 고른 답 | 버퍼의 $m$ | 목표 분포 $\mu$ |
| --- | --- | --- |
| 첫 번째 | 0 | $(1,0)$ |
| 두 번째 | 1 | $(0,1)$ |
| Neutral | 0.5 | $(0.5,0.5)$ |

$p_j$를 모형이 궤적 $j$를 선호한다고 예측한 확률이라 하면, 한 쌍의 교차 엔트로피는 $\ell=-\sum_{j=1}^2\mu_j\log p_j$다. Softmax 정의를 대입하면 $\log p_j=U_j-\log(e^{U_1}+e^{U_2})$이고 $\sum_j\mu_j=1$이므로

$$
\ell=\log(e^{U_1}+e^{U_2})-\sum_{j=1}^2\mu_j U_j,\qquad
\frac{\partial\ell}{\partial U_j}=p_j-\mu_j.
$$

예를 들어 $U_1=1,U_2=2$면 $p_2\approx0.731$이다. 사람이 첫 번째를 골랐다면 $m=0$이므로 경사 하강은 첫 점수를 올리고 두 번째를 내리는 방향으로 작용한다. Neutral은 두 점수의 차이를 줄인다. 이 신호는 궤적 점수의 합을 통해 각 시점의 보상으로 전달된다.

같은 길이 $T$의 두 궤적에서는 매 단계 점수에 상수 $c$를 더해도 두 합이 똑같이 $Tc$만큼 바뀌어 선호 확률은 그대로다. 선호 손실만으로는 보상의 절대 기준을 정할 수 없는 이유다. learned reward로 정책을 평가할 때는 보상의 총합과 별도로 목표 도달이나 백플립 성공처럼 행동에서 확인할 수 있는 지표가 필요하다.

## 2. RewardPredictor의 TODO

### 입력 차원과 단계별 점수

`PGAgent.__init__`의 TODO는 한 시점의 관측과 행동을 붙였을 때의 입력 너비다.

```python
self.reward_predictor = RewardPredictor(
    input_size=ob_dim + ac_dim, n_layers=2, layer_size=64, learning_rate=1e-4
)
```

`predict_rewards`에서 batch 크기를 $B$, 궤적 길이를 $T$, 관측·행동 차원을 각각 $d_s,d_a$라 하자. 스타터가 관측을 `[B*T,d_s]`, 행동을 `[B*T,d_a]` tensor로 펼쳐 둔다. TODO에서 두 배열의 마지막 축을 이어 붙여 보상망에 넘기면 `[B*T,1]`인 점수를 얻는다. 원래의 batch와 시간축을 복원하면 각 시점의 보상을 꺼낼 수 있다.

```python
# RewardPredictor.predict_rewards: flattened inputs are already tensors.
state_action = torch.cat((obs_flat, acts_flat), dim=-1)
rewards_flat = self.reward_net(state_action)
rewards = rewards_flat.reshape(batch_size, n_frames)
```

단일 궤적 `[T,d_s]`인 경우 스타터가 batch 축을 임시로 추가한 뒤 결과에서 제거한다. 그래서 학습할 때에는 `[B,T]` tensor, 단일 rollout을 평가할 때에는 `[T]` NumPy 배열을 얻는다. `training=True`는 reward loss에서 계산 그래프를 유지하기 위해 필요하다. `training=False`에서는 NumPy로 변환하므로 PPO가 보상망으로 역전파하지 않는다.

### 쌍별 확률, 안정적인 loss, optimizer

`predict_preferences`의 TODO에서 `sum(dim=1)`로 각 궤적의 시간축을 합하고, `stack(..., dim=1)`으로 두 점수를 한 행의 두 열에 놓는다. 기본 호출은 스타터와 같이 확률을 반환한다. 아래 구현은 손실을 구할 때만 `return_logits=True`로 점수를 받아 `F.log_softmax`를 적용한다. 이렇게 하면 작은 확률이 0으로 반올림된 뒤 로그에 들어가는 일을 피할 수 있다.

```python
def predict_preferences(self, obs1, acts1, obs2, acts2, *, return_logits=False):
    reward_1 = self.predict_rewards(obs1, acts1, training=True)  # [B,T]
    reward_2 = self.predict_rewards(obs2, acts2, training=True)
    score_1 = reward_1.sum(dim=1)                               # [B]
    score_2 = reward_2.sum(dim=1)
    logits = torch.stack((score_1, score_2), dim=1)             # [B,2]
    return logits if return_logits else F.softmax(logits, dim=1)

def compute_loss_and_accuracy(self, obs1, acts1, obs2, acts2, prefs):
    second = ptu.from_numpy(prefs)                              # [B,1]
    target = torch.cat((1.0 - second, second), dim=1)           # [B,2]
    logits = self.predict_preferences(obs1, acts1, obs2, acts2, return_logits=True)
    log_probs = F.log_softmax(logits, dim=1)
    loss = -(target * log_probs).sum(dim=1).mean()
    accuracy = (logits.argmax(dim=1) == target.argmax(dim=1)).float().mean()
    return loss, accuracy

def train_step(self, obs1, acts1, obs2, acts2, prefs):
    self.optimizer.zero_grad()
    loss, accuracy = self.compute_loss_and_accuracy(obs1, acts1, obs2, acts2, prefs)
    loss.backward()
    self.optimizer.step()
    return loss.item(), accuracy.item()
```

동률도 학습에 반영하려면 `argmax`로 라벨을 바꾸기 전에 두 열 전체로 loss를 구한다. 위 정확도는 스타터의 정의를 따른다. `argmax([0.5, 0.5])`가 첫 열을 골라 동률 행에도 첫 번째를 정답처럼 집계한다. 확정된 선호의 정확도가 필요하다면 그 행만 골라 따로 계산한다.

<details><summary>손실과 라벨 방향을 한 쌍으로 확인하려면?</summary><p>두 궤적의 점수가 `[1, 2]`라면 첫 번째 선호의 손실은 $\log(1+e^1)\approx1.313$, 두 번째 선호는 $\log(1+e^{-1})\approx0.313$이다. Neutral은 두 손실의 평균인 약 $0.813$이다. 순서를 바꾸고 라벨도 $m$에서 $1-m$으로 바꾸면 손실이 같아야 한다.</p></details>

## 3. 학습 루프의 TODO

### 선호 쌍을 저장하고 다시 뽑기

`run_hw7.py`는 비교를 요청하는 iteration에서 영상이 있는 rollout을 모은다. Synthetic 모드에서는 두 궤적의 **마지막 환경 보상**을 비교하고, 사람 모드에서는 Colab의 응답을 기다린다. 화면에는 영상의 마지막 2초가 나오지만 replay에는 전체 관측·행동을 저장한다. `annotated_traj_list`에서 꺼낸 각 쌍을 다음과 같이 넣는다.

```python
traj1, traj2, prefs = annotated_traj
replay_buffer.insert(
    observation_1=traj1["observation"],
    observation_2=traj2["observation"],
    action_1=traj1["action"],
    action_2=traj2["action"],
    prefs=float(prefs),
)
```

`insert`는 float 하나를 길이 1인 배열로 저장하므로 batch의 `prefs`는 `[B,1]`이다. 버퍼는 같은 모양의 궤적을 한 배열로 쌓는다. 실험을 변경해 궤적 길이가 달라지면 그대로 넣을 수 없으며, 길이를 통일하거나 padding과 mask를 함께 설계해야 한다. Padding을 쓰면 가짜 시점의 점수를 합에 포함하지 않도록 한다.

피드백을 받은 iteration마다 보상망을 100번 갱신한다. 각 갱신은 방금 받은 라벨과 이전 라벨이 함께 있는 버퍼에서 16쌍을 뽑는다. `train_step`의 순서는 관측 1, 행동 1, 관측 2, 행동 2, 라벨이다.

```python
batch = replay_buffer.sample(batch_size_reward_predictor)
loss, accuracy = agent.reward_predictor.train_step(
    batch["observations_1"],
    batch["actions_1"],
    batch["observations_2"],
    batch["actions_2"],
    batch["prefs"],
)
```

### 새 보상으로 PPO를 학습하고 평가하기

라벨을 만든 뒤에는 현재 batch의 단계별 보상을 예측 보상으로 바꾼다. PPO는 기존 `PGAgent.update`에서 이 값으로 reward-to-go와 GAE를 만든다. 예측 보상은 PPO 갱신 사이에 바뀔 수 있지만, 한 번 모은 batch에서 여러 PPO epoch를 돌 때는 그 batch의 반환과 advantage를 같은 예측 보상으로 계산한다.

```python
# Apply before agent.update. Use the same loop for eval_trajs before logging.
for traj in trajs:
    with torch.no_grad():
        traj["reward"] = agent.reward_predictor.predict_rewards(
            traj["observation"], traj["action"], training=False
        )
```

평가 TODO에서는 위 코드의 반복 대상을 `eval_trajs`로 바꾼다. 따라서 `Eval_AverageReturn`은 **학습된 보상으로 계산한 반환**이다. 보상망이 새 라벨을 반영하면 같은 행동의 점수도 달라질 수 있다. 목표 도달과 백플립 성공은 저장한 평가 영상에서 직접 판정한다. 환경 보상은 synthetic 비교에 먼저 사용하므로, 라벨을 만들기 전에 덮어쓰면 학습 신호가 달라진다.

<details><summary>선호를 잘 맞히는데 정책이 목표를 이루지 못하는 이유는?</summary><p>점수 차이만 라벨에 관여하므로 길이가 같은 궤적에 매 단계 같은 상수를 더해도 예측 확률은 같다. 여러 상태에 보상을 어떻게 나눠 줄지도 제한된 비교만으로는 하나로 정해지지 않는다. 새 정책이 방문한 상태나 영상에 나오지 않는 초반 행동에서 점수가 실제 목표와 어긋날 수 있다. 그래서 실행 영상에서 실제 결과를 확인하고, 새 rollout 사이의 비교를 계속 모은다.</p></details>

## 4. 세 실험에서 답할 질문

| 실험 | 피드백 기준 | 보고할 결과 |
| --- | --- | --- |
| PointMaze · synthetic | 마지막 환경 보상이 높은 쪽을 고른다. | Figure 1에 rollout 프레임을 넣고, 벽과 우회 경로 때문에 왜 목표 도달이 어려웠는지 설명한다. |
| PointMaze · 사람 | 벽을 따라 우회하더라도 목표로 이어지는 진전을 고른다. 같은 진전이면 더 빠른 수행을 선호한다. | Figure 3에 성공 프레임을 넣고, 단순 거리 보상과 사람 피드백이 서로 다른 행동을 유도하는 조건을 설명한다. |
| Hopper-v5 · 사람 | 뒤로 한 바퀴 완전히 회전하면 성공이다. 회전 중 바닥에 닿아도 된다. | Figure 4에는 rollout 프레임, Figure 5에는 `Eval_AverageReturn` 곡선을 넣고, 마지막 성공 영상도 GIF로 제출한다. |

PointMaze에서는 벽 건너편의 목표가 가까워 보여도 실제로 갈 수 있는 길은 벽을 돌아야 한다. 마지막 위치나 거리에 따른 synthetic 라벨은 우회의 가치를 충분히 드러내지 못할 수 있다. 영상에서 공이 벽 앞에 머무르는지, 통로로 움직이는지, 실제로 목표까지 도달하는지를 비교하면 학습 결과를 설명하기 쉽다.

제공된 `hw7.ipynb`의 Colab CPU 설정으로 실험한다. Hopper는 100 iteration 동안 5 iteration마다 피드백을 받고, 사람의 응답 시간에 따라 수 시간이 걸릴 수 있다. 피드백에는 같은 기준을 유지하고, 마지막에는 인터페이스의 **Finish**로 종료한다. 보고서, 수정 코드, `[Student_ID]_Hopper_Backflip.gif`를 `hw7_[StudentID].zip` 한 파일에 담아 50 MB 미만으로 제출한다.
