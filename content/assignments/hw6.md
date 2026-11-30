# 과제 6 · Dynamics model과 MPC

이 과제에서는 환경의 다음 상태를 예측하는 모델을 학습하고, 그 모델로 여러 행동열의 미래 보상을 비교한다. 별도의 actor 신경망은 없다. 현재 상태에서 계획한 행동열 중 **첫 행동만 실행하고 다시 계획**하는 MPC가 정책 역할을 한다. 모델 정확도, 행동열을 평가하는 계산 예산, 계획 지평이 성능을 함께 결정한다.

## 1. 파일과 데이터의 흐름

`run_hw6.py`가 첫 반복에는 random policy로 `initial_batch_size` 이상, 이후에는 `ModelBasedAgent`로 `batch_size` 이상 전이를 모아 replay에 넣는다. 전체 버퍼의 통계로 입력 $(s,a)$와 출력 변화량 $s'-s$를 정규화한 뒤, ensemble의 **각 모델에 별도 minibatch**를 주어 학습한다. `model_based_agent.py`의 `get_loss`, `get_dynamics_predictions`, `evaluate_action_sequences`, `get_action`이 순서대로 예측 학습·한 단계 예측·행동열 평가·MPC 선택을 맡는다.

## 2. Dynamics model의 손코딩

상태 차원을 $d_s$, 행동 차원을 $d_a$, batch 크기를 $B$라 하자. $i$번째 모델 $f_i$는 정규화한 상태·행동 `[B,d_s+d_a]`를 받아 정규화된 변화량 `[B,d_s]`을 낸다. 입력을 이어 붙인 벡터를 $x=[s;a]$라 하면 $\operatorname{norm}(s,a)=(x-\mu_x)/\sigma_x$다. $\mu_x$는 입력 평균, $\sigma_x$는 작은 양수를 더해 안정화한 표준편차이며 나눗셈은 원소별이다. 변화량 $\Delta s=s'-s$의 평균과 안정화한 표준편차를 $\mu_\Delta,\sigma_\Delta$라 두면

$$
L_i=\frac1{B d_s}\sum_{j=1}^B\left\|f_i(\operatorname{norm}(s_j,a_j))-
\frac{s'_j-s_j-\mu_\Delta}{\sigma_\Delta}\right\|_2^2,
\qquad \hat s'=s+\sigma_\Delta\odot f_i(\operatorname{norm}(s,a))+\mu_\Delta.
$$

로 학습하고 다음 상태를 복원한다. $j$는 batch의 표본 인덱스, $\odot$는 원소별 곱이다. `MSELoss`는 batch와 상태 차원의 모든 원소를 평균하므로 분모는 $B d_s$다. `get_loss`에서 NumPy 입력을 tensor로 바꾼 뒤의 계산은 다음과 같다.

```python
obs_acs = torch.cat([obs, acs], dim=-1)
x = (obs_acs - self.obs_acs_mean) / self.obs_acs_std
target = (next_obs - obs - self.obs_delta_mean) / self.obs_delta_std
prediction = self.dynamics_models[i](x)
loss = self.loss_fn(prediction, target)
self.optimizer.zero_grad()
loss.backward()
self.optimizer.step()
```

예측 함수에서는 같은 입력 정규화를 적용한 뒤 출력의 단위를 되돌린다. `x`를 위와 같이 만들고, 아래 계산은 `no_grad` 안에서 수행한다.

```python
normalized_delta = self.dynamics_models[i](x)
delta = normalized_delta * self.obs_delta_std + self.obs_delta_mean
pred_next_obs = obs + delta
return ptu.to_numpy(pred_next_obs)
```

예를 들어 한 상태 성분이 1.4이고 변화량 평균이 0.1, 표준편차가 0.2, 모델 출력이 1.5라면 다음 상태 예측은 $1.4+(0.2\times1.5+0.1)=1.8$이다. 모델 출력 1.5 자체를 다음 상태로 쓰면 단위가 맞지 않는다. 버퍼를 갱신한 뒤에는 학습과 계획에서 같은 정규화 통계를 사용해야 한다. 보상은 별도 모델 대신 환경의 `get_reward`로 계산한다.

## 3. 행동열 평가와 CEM

후보 행동열은 `[K,H,d_a]`이다. $K$는 후보 수, $H$는 지평이다. `evaluate_action_sequences`는 각 후보를 ensemble의 $N$개 모델로 전개해 `[N,K]`의 누적 할인 보상을 만든 뒤 **모델 축 평균**을 돌려준다. 매 지평 단계에서 각 모델의 현재 상태는 독립적으로 다음 상태가 되어야 한다. 모든 모델에 같은 다음 상태를 덮어쓰면 ensemble의 불확실성 차이가 지워진다.

후보 $k$를 모델 $i$로 전개한 시점 $t$의 보상을 $\hat r_t^{i,k}$라 하면 점수는 $\hat J_k=N^{-1}\sum_{i=1}^N\sum_{t=0}^{H-1}\gamma^t\hat r_t^{i,k}$다. 평균은 **후보 축이 아니라 모델 축**으로 낸다. 같은 행동열을 서로 다른 모델이 평가한 결과를 모으는 것이다.

```python
N, K = self.ensemble_size, self.mpc_num_action_sequences
states = np.tile(obs, (N, K, 1))                  # [N, K, d_s]
scores = np.zeros((N, K), dtype=np.float32)
for t in range(action_sequences.shape[1]):
    actions = action_sequences[:, t, :]          # [K, d_a]
    next_states = np.stack([
        self.get_dynamics_predictions(i, states[i], actions)
        for i in range(N)
    ], axis=0)
    flat_states = next_states.reshape(N * K, -1)
    flat_actions = np.repeat(actions[None], N, axis=0).reshape(N * K, -1)
    rewards, _, _ = self.env.get_reward(flat_states, flat_actions)
    scores += self.discount ** t * rewards.reshape(N, K)
    states = next_states
return scores.mean(axis=0)                       # [K]
```

Random shooting은 균등하게 뽑은 $K$개 행동열 중 최고 점수의 첫 행동을 쓴다. CEM은 상위 $J$개 elite로 후보 분포를 좁힌다. Elite 행동열을 $A^{(1)},\ldots,A^{(J)}$라 하면 각 시점·행동 성분에서 $\mu=J^{-1}\sum_jA^{(j)}$, $\sigma^2=J^{-1}\sum_j(A^{(j)}-\mu)^2$를 계산한다. 이 평균과 분산은 elite에 Gaussian을 최대우도로 맞춘 값이다. 대각 Gaussian을 쓰므로 시점이나 관절 사이의 공분산은 추정하지 않는다.

`get_action`에서 처음 만든 균등 후보 `action_sequences`를 아래 반복에 넣는다. `cem_alpha`는 새 통계의 반영 비율이며 제공된 설정은 1이다. 첫 반복에는 이전 Gaussian이 없으므로 elite 통계로 초기화한다.

```python
mean, std = None, None
for _ in range(self.cem_num_iters):
    scores = self.evaluate_action_sequences(obs, action_sequences)
    J = self.cem_num_elites
    elite_idx = np.argpartition(scores, -J)[-J:]
    elites = action_sequences[elite_idx]         # [J, H, d_a]
    new_mean = elites.mean(axis=0)               # [H, d_a]
    new_std = elites.std(axis=0)
    if mean is None:
        mean, std = new_mean, new_std
    else:
        alpha = self.cem_alpha
        mean = (1 - alpha) * mean + alpha * new_mean
        std = (1 - alpha) * std + alpha * new_std
    action_sequences = np.random.normal(mean, std, size=action_sequences.shape)
    action_sequences = np.clip(action_sequences,
                               self.env.action_space.low,
                               self.env.action_space.high)
return mean[0]
```

`axis=0`은 elite 후보를 평균하고 시점과 행동 축은 남긴다. `argpartition`의 결과가 점수순으로 정렬되어 있을 필요는 없으며 상위 $J$개 집합만 맞으면 된다. 마지막에는 최종 Gaussian의 평균 행동열에서 첫 행동을 반환한다. 그다음 실제 상태를 관측하면 후보를 다시 만들어 계획한다.

계획 길이 $H$를 늘리면 먼 보상을 볼 수 있지만, 모델 오차가 더 많이 누적되고 한 번의 의사결정 계산도 늘어난다. 후보 수 $K$를 늘리면 좋은 행동열을 발견할 가능성이 커지지만, 약 $N\times K\times H$번의 모델 전개가 필요하다. 제한된 제어 시간 안에서 예측 품질과 계산량을 함께 확인해야 한다. MPC는 실제 다음 상태를 관측한 뒤 다시 계획하여 처음의 먼 예측에 끝까지 묶이지 않는다.

## 4. 실행 결과에서 답할 질문

1. **모델만 학습:** `halfcheetah_0_iter.yaml`의 첫 반복 손실을 `itr_0_loss_curve.png`로 제시한다. 500번째 학습 단계에서 손실 0.2 미만은 구현 점검 기준이며, 이 설정에는 정책 평가가 없다.
2. **Random shooting과 CEM:** `halfcheetah_multi_iter.yaml`과 `halfcheetah_cem.yaml`의 평가 반환 평균·표준편차를 비교한다. 점검 기준은 각각 약 300 이상과 800 이상이다. 같은 환경 단계 수와 평가 episode 수를 확인한 뒤 CEM의 elite 재표본추출이 어느 구간에서 도움이 되었는지 설명한다.
3. **CEM의 예산 변경:** 기본 $H=15,K=1000$과 $H=1$ 및 $K=50$을 세 설정 표로 비교한다. $H=1$은 먼 보상을 보지 못하고, $K=50$은 후보 다양성이 줄어든다. 어느 쪽이 실제로 더 나빴는지는 학습한 모델과 실행 결과로 판단한다.

10회 평가의 표준편차는 **episode 간 변동**이지 여러 seed의 불확실성이 아니다. 평균·표준편차, 설정, 그래프를 보고서에 직접 채운다. 코드와 보고서 PDF를 한 압축 파일에 담고 **50 MB 미만**으로 제출한다.
