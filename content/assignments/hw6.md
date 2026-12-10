# 과제 6 · Dynamics model과 MPC

관측과 행동에서 다음 관측의 변화량을 예측하는 모델을 학습한다. MPC에서 이 모델을 쓰려면 예측을 환경의 단위로 되돌린 뒤, 후보 행동열마다 다음 상태를 이어 가며 보상을 합해야 한다. 코드의 앞부분은 변화량을 맞추는 법을, 뒷부분은 그 변화량으로 지금 실행할 행동을 고르는 법을 다룬다.

## 1. 파일과 데이터의 흐름

`run_hw6.py`는 첫 반복에 random policy로 `initial_batch_size` 이상의 전이를 모은다. 이후에는 `ModelBasedAgent`로 `batch_size` 이상을 수집해 replay에 추가한다. 전체 버퍼의 통계로 입력 $(s,a)$와 변화량 $s'-s$를 정규화하고, ensemble의 **각 모델에 별도 minibatch**를 주어 학습한다.

`model_based_agent.py`에서는 `get_loss`로 모델을 학습하고 `get_dynamics_predictions`로 다음 상태를 예측한다. `evaluate_action_sequences`가 이 예측을 반복해 행동열에 점수를 매기면, `get_action`이 현재 실행할 행동을 고른다.

`run_hw6.py`의 수집 TODO 두 곳은 호출할 함수가 같고 정책과 최소 단계 수만 다르다. `sample_trajectories`가 rollout을 하나씩 끝까지 모으므로 기록되는 환경 단계 수는 지정한 하한보다 클 수 있다.

```python
if itr == 0:
    trajs, envsteps_this_batch = utils.sample_trajectories(
        env, random_policy, config["initial_batch_size"], ep_len
    )
else:
    trajs, envsteps_this_batch = utils.sample_trajectories(
        env, actor_agent, config["batch_size"], ep_len
    )
```

버퍼에 새 전이를 넣고 정규화 통계를 갱신한 뒤, 안쪽 학습 루프의 TODO를 채운다.

```python
step_losses = []
for i in range(mb_agent.ensemble_size):
    batch = replay_buffer.sample(config["train_batch_size"])
    step_losses.append(mb_agent.get_loss(
        i, batch["observations"], batch["actions"], batch["next_observations"]
    ))
```

`sample`을 모델 루프 안에서 호출해 모델마다 독립적으로 minibatch를 뽑는다. 같은 버퍼에서 뽑으므로 전이가 일부 겹칠 수 있다. `get_loss`가 해당 모델의 forward와 optimizer step을 수행하고, 바깥 학습 루프는 모델별 손실을 평균해 기록한다.

## 2. Dynamics model의 손코딩

상태 차원을 $d_s$, 행동 차원을 $d_a$, batch 크기를 $B$라 하자. $i$번째 모델 $f_i$는 정규화한 상태·행동 `[B,d_s+d_a]`를 받아 정규화된 변화량 `[B,d_s]`을 출력한다.

입력을 이어 붙인 벡터는 $x=[s;a]$, 그 정규화는 $\operatorname{norm}(s,a)=(x-\mu_x)/\sigma_x$다. $\mu_x$는 입력 평균이고, $\sigma_x$는 표준편차에 작은 양수를 더해 0으로 나누는 것을 막은 값이다. 나눗셈은 원소별로 한다. 변화량 $\Delta s=s'-s$의 평균과 같은 방식으로 안정화한 표준편차를 $\mu_\Delta,\sigma_\Delta$라 두면

$$
\begin{aligned}
L_i&=\frac1{B d_s}\sum_{j=1}^B
 \left\|f_i(\operatorname{norm}(s_j,a_j))
 -\frac{s'_j-s_j-\mu_\Delta}{\sigma_\Delta}\right\|_2^2,\\
\hat s'&=s+\sigma_\Delta\odot f_i(\operatorname{norm}(s,a))+\mu_\Delta.
\end{aligned}
$$

첫 식의 $j$는 batch의 표본 번호다. `MSELoss`가 batch와 상태 차원의 모든 원소를 평균하므로 분모는 $Bd_s$다. 두 번째 식의 $\odot$는 원소별 곱이다. 모델이 예측한 변화량의 단위를 되돌리고 현재 상태를 더하면 다음 상태가 된다.

`get_loss`에는 `obs_acs_normalized`와 `obs_delta_normalized`를 만드는 코드가 이미 있다. TODO의 첫 줄에 선택한 모델의 예측을 넣고, 바로 아래에서 정규화된 변화량끼리 비교한다.

```python
obs_delta_normalized_hat = self.dynamics_models[i](obs_acs_normalized)
loss = self.loss_fn(obs_delta_normalized_hat, obs_delta_normalized)
```

이후 역전파와 optimizer step은 스타터에 있다. `get_dynamics_predictions`도 같은 입력 정규화를 사용한다. `obs_delta_normalized` 한 줄을 채우면 뒤의 역정규화가 그대로 이어진다. 이 함수는 이미 `@torch.no_grad()`로 선언되어 있다.

```python
obs_delta_normalized = self.dynamics_models[i](obs_acs_normalized)
obs_delta = obs_delta_normalized * self.obs_delta_std + self.obs_delta_mean
pred_next_obs = obs + obs_delta
return ptu.to_numpy(pred_next_obs)
```

예를 들어 한 상태 성분이 1.4이고 변화량 평균이 0.1, 표준편차가 0.2, 모델 출력이 1.5라면 다음 상태 예측은 $1.4+(0.2\times1.5+0.1)=1.8$이다. 모델 출력 1.5 자체를 다음 상태로 쓰면 단위가 맞지 않는다. 버퍼를 갱신한 뒤에는 학습과 계획에서 같은 정규화 통계를 사용해야 한다. 보상은 별도 모델 대신 환경의 `get_reward`로 계산한다.

## 3. 행동열 평가와 CEM

후보 행동열의 모양은 `[K,H,d_a]`다. $K$는 후보 수, $H$는 계획 지평이다. `evaluate_action_sequences`는 각 후보를 ensemble의 $N$개 모델로 전개해 `[N,K]`의 누적 할인 보상을 계산하고 **모델 축으로 평균**낸다.

후보 $k$를 모델 $i$로 전개한 시점 $t$의 보상을 $\hat r_t^{i,k}$라 하고, $\gamma$를 할인율로 두면 점수는 $\hat J_k=N^{-1}\sum_{i=1}^N\sum_{t=0}^{H-1}\gamma^t\hat r_t^{i,k}$다. 각 모델의 예측을 자기 rollout의 다음 입력으로 써야 이 식의 $i$별 경로가 유지된다. 모델의 상태를 먼저 평균하면 다른 미래들을 하나로 합쳐 버린다.

`evaluate_action_sequences`에는 시간축을 도는 `for step`과 그 시점의 행동 `acs`가 이미 주어져 있다. 주석 처리된 `next_obs = ...`를 아래의 `np.stack`으로 채운다. 각 모델에 붙은 `obs[i]`는 후보 $K$개의 현재 관측이다. 과제 환경의 보상은 행동을 실행한 뒤의 속도를 사용하므로, 이어지는 `get_reward`에는 `next_obs`를 넘긴다.

```python
N, K = self.ensemble_size, self.mpc_num_action_sequences
obs = np.tile(obs, (N, K, 1))                     # [N, K, d_s]
sum_of_rewards = np.zeros((N, K), dtype=np.float32)
for step in range(action_sequences.shape[1]):
    acs = action_sequences[:, step, :]            # [K, d_a]
    next_obs = np.stack([
        self.get_dynamics_predictions(i, obs[i], acs)
        for i in range(N)
    ], axis=0)
    flattened_next_obs = next_obs.reshape(N * K, -1)
    flattened_acs = np.repeat(acs[None], N, axis=0).reshape(N * K, -1)
    flattened_rewards, _, _ = self.env.get_reward(flattened_next_obs, flattened_acs)
    rewards = flattened_rewards.reshape(N, K)
    sum_of_rewards += self.discount ** step * rewards
    obs = next_obs
return sum_of_rewards.mean(axis=0)                # [K]
```

`reshape`한 배열의 $iK+k$번째 줄은 $i$번째 모델과 $k$번째 후보에 대응한다. 행동 배열도 `repeat`로 같은 순서에 놓아야 한다. 이후 `obs = next_obs`가 각 모델의 경로를 다음 단계로 넘긴다.

Random shooting은 균등하게 뽑은 $K$개 행동열 중 최고 점수의 첫 행동을 쓴다. CEM은 상위 $J$개 행동열에 다음 후보 분포를 맞춘다. 대각 Gaussian에서는 각 시점·행동 성분을 따로 맞출 수 있다. 한 성분의 elite 값들을 $x_1,\ldots,x_J$, 그 성분의 Gaussian 평균과 분산을 $\mu,v$라 하면 음의 로그우도에서 상수를 빼고 남는 항은 $\tfrac{J}{2}\log v+\tfrac{1}{2v}\sum_j(x_j-\mu)^2$다.

$\mu$로 미분하면 $\sum_j(\mu-x_j)/v$이므로 평균에서 0이다. 그 평균을 고정하고 $v$로 미분하면 $\tfrac{J}{2v}-\tfrac{\sum_j(x_j-\mu)^2}{2v^2}$이므로 분산에는 제곱 편차의 평균을 쓴다. 이 계산이 코드의 `mean(axis=0)`과 `std(axis=0)`이다. 값이 모두 같으면 분산 0으로 수축하므로 그 성분에서 같은 값만 다시 뽑힌다.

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

`axis=0`은 elite 후보를 평균하고 시점과 행동 축은 남긴다. `argpartition`에서 필요한 것은 상위 $J$개의 인덱스다. 마지막에는 최종 Gaussian 평균의 첫 행동을 반환하고, 실제 관측이 오면 다시 계획한다.

<details><summary>평균을 잘못된 축으로 내면 어떤 결과가 나올까?</summary><p>예를 들어 두 모델이 두 후보에 매긴 누적 점수가 `[[10, 0], [4, 8]]`이면 점수는 후보별로 `[7, 4]`가 되어 첫 후보를 고른다. 여기서는 모델 수와 후보 수가 모두 2라서 `axis=1`로 잘못 평균해도 배열 길이는 2다. 이때 결과는 모델별 평균 `[5, 6]`이고 잘못된 후보가 선택된다.</p></details>

계획 길이 $H$를 늘리면 먼 보상까지 고려하는 대신 모델 오차와 계산량이 늘어난다. 후보 수 $K$를 늘리면 좋은 행동열을 찾을 기회가 많아지지만, 한 번의 평가에는 약 $N\times K\times H$번의 모델 전개가 필요하다. 따라서 허용된 제어 시간 안에서 지평과 후보 수를 조절한다. MPC는 첫 행동 뒤 실제 상태에서 다시 계획해, 처음 예측한 먼 미래를 그대로 따르는 부담을 줄인다.

## 4. 실행 결과에서 답할 질문

1. **모델만 학습:** `halfcheetah_0_iter.yaml`의 첫 반복 손실을 `itr_0_loss_curve.png`로 제시한다. 500번째 학습 단계에서 손실 0.2 미만은 구현 점검 기준이며, 이 설정에는 정책 평가가 없다.
2. **Random shooting과 CEM:** `halfcheetah_multi_iter.yaml`과 `halfcheetah_cem.yaml`의 평가 반환 평균·표준편차를 비교한다. 점검 기준은 각각 약 300 이상과 800 이상이다. 같은 환경 단계 수와 평가 episode 수를 확인한 뒤 CEM의 elite 재표본추출이 어느 구간에서 도움이 되었는지 설명한다.
3. **CEM의 예산 변경:** 기본 $H=15,K=1000$과 $H=1$ 및 $K=50$을 세 설정 표로 비교한다. $H=1$은 먼 보상을 보지 못하고, $K=50$은 후보 다양성이 줄어든다. 어느 쪽이 실제로 더 나빴는지는 학습한 모델과 실행 결과로 판단한다.

10회 평가의 표준편차는 **episode 간 변동**이지 여러 seed의 불확실성이 아니다. 평균·표준편차, 설정, 그래프를 보고서에 직접 채운다. 코드와 보고서 PDF를 한 압축 파일에 담고 **50 MB 미만**으로 제출한다.
