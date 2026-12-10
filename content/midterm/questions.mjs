// Each row: lecture slide (optionally @homework); prompt; answer; explanation.
// Multiple choice rows: reference; prompt; choices separated by ~; zero-based answer; explanation.
// Homework references can add :code and a #suffix for revised questions.
const parse = (raw, type) => raw.trim().split('\n').map((line, index) => {
  const parts = line.split(';').map(part => part.trim());
  if (parts.length !== (type === 'mc' ? 5 : 4)) throw new Error(`Malformed ${type} row ${index + 1}: ${line}`);
  const [reference, prompt, rawAnswer, explanation] = type === 'mc'
    ? [parts[0], parts[1], parts[3], parts[4]] : parts;
  const [slide, homework, skill, revision] =
    reference.match(/^(\d{2}(?:-\d)?:\d{2})(?:@(hw[1-3]))?(?::(code))?(?:#([a-z-]+))?$/)?.slice(1) ?? [];
  if (!slide || (type === 'tf' && !['T', 'F'].includes(rawAnswer))) throw new Error('Invalid midterm row: ' + line);
  const answer = type === 'tf' ? rawAnswer === 'T' : type === 'mc' ? Number(rawAnswer)
    : skill === 'code' ? '~~~python\n' + rawAnswer.replaceAll('\\n', '\n') + '\n~~~' : rawAnswer;
  return {type, slide, homework: homework ?? null, skill: skill ?? null, revision, prompt, answer,
    choices: type === 'mc' ? parts[2].split('~').map(s => s.trim()) : null, explanation};
});

export const sets = [
  {
    id: 'a', title: '세트 A · 개념의 뼈대',
    tf: parse(String.raw`
01-1:07; 강화학습은 한 행동의 즉시 보상만 최대화하면 충분하다.; F; 현재 행동은 다음 상태를 바꾸므로 미래의 보상까지 함께 고려한다.
01-2:08@hw1; HW1의 <code>sample_random_data</code>에서 관측과 행동을 따로 뽑아도 시연의 짝은 유지된다.; F; 관측 7번에는 행동 7번이 대응한다. 관측·행동·보상·다음 관측·종료를 모두 같은 인덱스로 꺼낸다.
01-2:13@hw1; BC의 covariate shift는 학습 때와 실행 때의 상태 분포가 달라지는 현상이다.; T; 작은 행동 오차가 낯선 상태로 이어지고 이후 오차를 증폭할 수 있다.
01-2:19@hw1; DAgger는 현재 학습 정책이 방문한 상태에 대해 전문가의 행동 라벨을 요청한다.; T; 이 데이터 집계가 실행 분포의 빈틈을 줄인다.
02-1:20; Markov 성질은 현재 상태를 알고도 과거 전체가 다음 상태 예측에 추가 정보를 준다는 뜻이다.; F; 충분한 상태라면 다음 상태의 조건부 분포는 현재 상태와 행동으로 정해진다.
02-1:25; MDP에는 행동 선택과 행동에 따른 상태 전이가 포함된다.; T; Markov chain이나 MRP와 달리 행동 집합과 정책이 핵심이다.
02-1:35; 관측값이 항상 Markov 상태와 같다고 가정해도 된다.; F; 가려진 속도나 접촉 정보처럼 관측에서 빠진 변수가 미래에 영향을 줄 수 있다.
02-2:09; 로그미분 항등식은 확률밀도의 기울기를 로그확률 기울기와 확률밀도의 곱으로 바꾼다.; T; ∇p=p∇log p를 이용해 표본 평균으로 기울기를 추정한다.
02-2:10; 정책경사 유도에는 환경 전이확률의 매개변수 기울기를 반드시 알아야 한다.; F; 환경이 정책 매개변수에 직접 의존하지 않으면 로그 궤적확률의 기울기에서 전이 항은 사라진다.
03-1:13@hw2; HW2의 reward-to-go는 모든 시점에 같은 궤적 반환을 넣는다.; F; 시점 $t$의 반환에는 $r_t$부터의 보상만 들어간다. 보상이 $[1,2]$라면 앞 시점은 $1+2\gamma$, 뒤 시점은 2다.
03-1:25@hw2; 상태에만 의존하는 baseline을 정책경사 가중치에서 빼면 기댓값이 바뀐다.; F; 그 항의 기댓값은 상태별로 ∑ₐπ(a|s)∇logπ(a|s)=0이어서 사라진다.
03-2:09@hw2; GAE에서 λ=0이면 한 단계 TD residual만 남는다.; T; GAE는 δₜ+γλδₜ₊₁+…이므로 λ=0이면 δₜ다.
03-2:18@hw2; PPO에서 clipping을 쓰면 모든 표본의 행동 확률비가 $[1-\epsilon,1+\epsilon]$ 안에 머문다.; F; 확률비가 구간 밖에도 갈 수 있다. 예를 들어 양의 advantage와 $\epsilon=0.2$에서는 비율을 1.2에서 1.5로 더 높여도 그 표본의 목적값이 커지지 않는다.
04-1:09@hw3; Q-learning은 전이를 수집한 정책이 greedy가 아니어도 Bellman 최적성 목표를 만들 수 있다.; T; 현재 행동은 실제로 기록된 것을 쓰고, 다음 행동의 가치는 후보 Q 중 최댓값을 쓴다.
04-1:13@hw3; replay buffer는 연속 전이 간 상관을 약화하고 과거 샘플을 재사용한다.; T; 섞어 뽑은 전이로 업데이트를 안정화하고 표본 효율을 높인다.
04-1:16@hw3; HW3 update_critic에서 target 계산과 현재 Q 계산을 모두 torch.no_grad 안에 두어도 critic은 정상 학습된다.; F; target만 gradient를 끊고 현재 Q는 손실에서 critic 매개변수로 역전파되어야 한다.
04-1:27@hw3; Double DQN은 온라인 망으로 다음 행동을 고르고 target 망으로 그 행동을 평가한다.; T; 선택과 평가의 잡음 결합을 줄여 max 연산의 과대평가를 완화한다.
04-1:29; n-step 목표는 한 단계 목표보다 즉시 보상을 더 긴 구간 합산한 뒤 bootstrap한다.; T; 앞의 n개 보상과 n단계 뒤 Q 추정이 결합된다.
05-1:14; DDPG는 연속 행동의 argmax를 결정적 actor의 출력으로 근사한다.; T; critic의 행동 기울기를 actor로 역전파한다.
05-1:21; TD3의 target policy smoothing은 target 행동 주위의 작은 잡음을 넣는다.; T; 좁은 행동 영역에서 솟은 잘못된 Q 봉우리에 덜 민감해진다.
05-1:28; SAC는 기대 반환과 정책 엔트로피를 함께 높인다.; T; α가 엔트로피 보너스의 가중치를 조절한다.
05-2:02; 학습 후 최종 점수가 같으면 두 알고리즘의 표본 효율도 같다.; F; 같은 80점에도 한쪽이 10만 단계, 다른 쪽이 50만 단계에 도달할 수 있다. 목표 점수에 필요한 환경 상호작용 수를 비교한다.
06:06; offline RL에서는 새 행동의 실제 결과를 계속 환경에서 확인할 수 있다.; F; 고정 데이터 밖 행동의 Q 추정은 직접 검증할 수 없어 분포 이동에 취약하다.
06:15; CQL은 데이터 밖 행동의 Q가 과도하게 높아지는 것을 억제한다.; T; 데이터 행동의 가치와 대비해 다른 행동의 추정 가치를 낮추는 보수화 항을 둔다.
06:35; IQL은 학습 중 데이터에 없는 행동에 대한 직접적인 Q 최대화를 피한다.; T; 데이터 행동의 Q와 expectile V를 이용하고 advantage 가중 BC로 정책을 학습한다.
`, 'tf'),
    mc: parse(String.raw`
01-2:19@hw1; HW1 do_relabel_with_expert에서 traj의 action에 넣을 값은?; 학습 정책이 원래 실행한 action ~ expert_policy.get_action(traj["observation"]) ~ 이전 traj의 action ~ replay의 reward; 1; 학습 정책이 방문한 관측을 전문가에게 질의해 라벨을 바꾼다.
03-2:18@hw2; HW2 ppo_update의 ratio 계산으로 맞는 것은?; exp(old_logp-new_logp) ~ exp(new_logp-old_logp) ~ new_logp/old_logp ~ 새 로그확률의 평균; 1; 로그확률 차이를 지수화하며 분모는 데이터를 만든 옛 정책이다.
04-1:27@hw3; HW3 Double DQN 코드에서 next_action과 next_q를 만드는 조합은?; online.argmax 뒤 target.gather ~ target.argmax 뒤 online.gather ~ online.max만 사용 ~ 두 Q를 평균; 0; 온라인 망은 선택하고 target 망은 그 행동의 값을 읽는다.
06:35; IQL의 정책 추출 단계에 가장 가까운 것은?; 데이터 밖 모든 행동의 Q를 최대화 ~ advantage 가중 행동복제 ~ 환경 모델을 학습해 계획 ~ ε-greedy 평가; 1; 높은 advantage의 데이터 행동을 더 크게 가중해 복제한다.
`, 'mc'),
    short: parse(String.raw`
01-1:06; agent–environment 상호작용의 한 단계를 상태·행동·보상·다음 상태로 적어 보자.; (sₜ, aₜ, rₜ, sₜ₊₁); agent는 sₜ에서 aₜ를 고르고 환경은 rₜ와 sₜ₊₁을 돌려준다.
01-2:08@hw1:code; HW1 연속 행동 BC에서 <code>dist.log_prob(actions)</code>가 $[B,d_a]$일 때 스칼라 손실을 계산하라.; loss = -dist.log_prob(actions).sum(dim=-1).mean(); 독립적인 행동 성분의 로그밀도를 합치면 표본당 값 하나가 된다. 그 값을 배치에서 평균하고 음수를 취해 목적을 최소화한다.
01-2:13@hw1; BC에서 작은 단일 단계 오차가 긴 궤적에서 커지는 이유는?; 방문 상태 분포의 이동과 누적 오류; 잘못된 행동이 학습하지 않은 상태를 만들고 그곳의 추가 오류가 다시 상태를 바꾼다.
01-2:19@hw1; HW1의 trajs[i]["action"]을 DAgger에서 갱신할 때 expert에게 넘길 배열 키는?; <code>trajs[i]["observation"]</code>; 실행한 학습 정책의 방문 관측을 전문가가 재라벨링한다.
02-1:20; Markov 성질을 수식이나 말로 쓰자.; $P(s_{t+1}\mid s_0,a_0,\ldots,s_t,a_t)=P(s_{t+1}\mid s_t,a_t)$; 충분한 현재 상태와 행동을 알면 더 먼 과거가 다음 상태 분포에 필요 없다.
02-1:25; 이 강좌의 할인 MDP를 이루는 기본 요소와, 정책의 시작 성과를 평균내는 데 필요한 분포를 적자.; 상태 집합 $S$, 행동 집합 $A$, 전이 $P$, 보상 $r$, 할인율 $\gamma$. 시작 성과를 평균낼 때는 초기분포 $p_0$도 필요하다.; 유한 지평이라면 종료 시점 $T$를 정한다. 남은 길이에 따라 의사결정이 달라질 수 있다.
02-1:16; 마지막 보상이 $r_{T-1}$인 episode에서 시점 $t$의 할인 반환을 적자.; $G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k}$; 현재 보상 $r_t$의 가중치는 1이다. 한 단계 늦을 때마다 가중치에 $\gamma$가 더 곱해진다.
02-1:28; 확률적 정책 π(a|s)는 무엇을 나타내는가?; 상태 s에서 행동 a를 택할 조건부 확률; 정책은 환경 전이 P(s′|s,a)와 구분한다.
02-2:08; 보상 항을 생략한 궤적 $\tau=(s_0,a_0,\ldots,s_T)$의 확률을 분해하자.; $p_\theta(\tau)=p_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)$; 시작 상태를 $p_0$에서 한 번 뽑은 뒤, 매 단계마다 정책과 환경 전이를 차례로 적용한다.
02-2:09; 로그미분 항등식 ∇θpθ(τ)를 적어 보자.; $\nabla_\theta p_\theta(\tau)=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)$; 양변을 표본 기댓값으로 바꾸면 환경을 미분하지 않고 정책경사를 추정한다.
02-2:11; 궤적 하나의 비할인 전체 반환 $R(\tau)$를 쓰는 REINFORCE의 표본 기울기를 적자.; $R(\tau)\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)$; 기본형에서는 한 궤적의 모든 행동에 같은 전체 반환을 곱한다. Reward-to-go 변형은 행동 시점부터의 반환을 사용한다.
03-1:13@hw2; HW2 보상 [1,2,3]과 γ=0.9의 _discounted_reward_to_go 출력은?; <code>[5.23, 4.7, 3.0]</code>; 뒤에서 0을 시작해 running = reward[t] + gamma * running을 반복한다.
03-1:16; Vπ(s)와 Qπ(s,a)의 차이를 설명하자.; V는 상태에서 정책을 따를 때의 기대 반환, Q는 첫 행동 a를 고정한 기대 반환; Vπ(s)=E_{a∼π}[Qπ(s,a)]다.
03-1:29; Advantage Aπ(s,a)의 정의와 부호 해석은?; Aπ=Qπ−Vπ, 양수면 상태 평균보다 좋은 행동; actor는 양의 advantage 행동 확률을 높이는 방향으로 갱신한다.
03-2:09@hw2; 실제 종료 표시 $d_t$를 포함한 한 단계 TD 잔차 $\delta_t$를 적자.; $\delta_t=r_t+\gamma(1-d_t)V_\phi(s_{t+1})-V_\phi(s_t)$; $d_t=1$이면 뒤의 가치가 빠져 $r_t-V_\phi(s_t)$가 남는다. 시간 제한과 실제 종료는 구분한다.
03-2:09@hw2; 같은 rollout의 잔차가 $\delta_t,\ldots,\delta_{T-1}$일 때 GAE를 합으로 적자.; $\widehat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}$; 마지막 잔차 뒤에는 새 episode의 잔차를 이어 붙이지 않는다. $\lambda=0$이면 첫 잔차만 남는다.
03-1:13@hw2:code#discounted-return; HW2의 <code>_discounted_reward_to_go</code> 안에서 <code>rewards</code>와 <code>self.gamma</code>로 시점별 반환을 계산해 반환하라.; ret = np.empty_like(rewards, dtype=np.float32)\nrunning = 0.0\nfor t in range(len(rewards) - 1, -1, -1):\n    running = rewards[t] + self.gamma * running\n    ret[t] = running\nreturn ret; 마지막 시점 뒤의 반환은 0이다. 이 루프는 궤적 하나에 적용하므로 뒤 episode의 보상이 섞이지 않는다.
04-1:06; Bellman 최적성 식의 Q 버전을 쓰자.; $Q^*(s,a)=\mathbb E[r+\gamma\max_{a'}Q^*(s',a')\mid s,a]$; 다음 행동의 최대 가치를 한 단계 전으로 전파한다.
04-1:16@hw3:code; HW3에서 <code>qa_values</code>가 $[B,m]$, <code>action</code>이 $[B]$일 때 각 표본에서 실행한 행동의 Q를 $[B]$로 꺼내라.; q_values = qa_values.gather(1, action.long()[:, None]).squeeze(1); gather에 들어가는 정수 인덱스는 $[B,1]$이다. 끝에서 행동축만 없애므로 $B=1$이어도 배치축이 남는다.
04-1:18@hw3; 이산 행동 ε-greedy의 행동 선택 원칙은?; 확률 ε로 무작위, 나머지로 greedy 행동; 초기 탐색에 큰 ε를 두고 점차 낮추는 것이 일반적이다.
04-1:27@hw3; HW3 Double DQN의 next_action을 구하는 망과 next_q를 읽는 망은?; online critic의 argmax와 target critic의 gather; 선택과 평가의 잡음 결합을 줄인다.
04-1:29; 중간 종료 없이 $n$개 전이를 관측했다. $n$-step Q 목표는 어느 상태에서 bootstrap하며 어떤 할인을 붙이는가?; $s_{t+n}$의 목표 Q에 $\gamma^n$을 곱한다.; $r_t$부터 $r_{t+n-1}$까지는 관측 보상을 더한다. 마지막 전이가 실제 종료로 끝났다면 미래 Q는 더하지 않는다.
05-1:15; DDPG에서 고정한 상태 $s$와 critic $Q_\phi$에 대해 $Q_\phi(s,\mu_\theta(s))$를 $\theta$로 미분하자. 기울기는 열벡터로 둔다.; $(D_\theta\mu_\theta(s))^{\mathsf T}\nabla_aQ_\phi(s,a)\big|_{a=\mu_\theta(s)}$; 행동이 $m$차원이고 파라미터가 $p$개면 전치 Jacobian은 $p\times m$이다. 행동 기울기와 곱하면 $p$개 파라미터의 기울기가 된다.
05-1:21; TD3의 세 안정화 장치를 나열하자.; twin critics, delayed policy update, target policy smoothing; 각각 과대평가, actor의 불안정한 추종, 좁은 Q 봉우리를 다룬다.
05-1:28; SAC의 최대 엔트로피 목적에서 α의 역할은?; 엔트로피 보너스의 계수; 큰 α는 정책의 무작위성을 더 강하게 선호한다.
05-1:30; SAC의 soft value target에 일반적인 Q target과 달리 들어가는 항은?; −αlogπ(a′|s′); 높은 반환과 높은 엔트로피를 함께 반영한다.
05-2:02; 표본 효율을 비교할 때 그래프의 x축에는 무엇을 놓는가?; 환경 상호작용 횟수 또는 학습에 쓴 데이터 양; 같은 최종 점수라도 필요한 자료량이 다를 수 있다.
06:15; CQL이 데이터 밖 행동에 대해 주는 압력은?; Q를 상대적으로 낮추는 압력; 데이터가 지지하지 않는 행동의 과대평가를 억제한다.
06:33; IQL에서 expectile τ>0.5가 의미하는 V 추정의 방향은?; 데이터 행동 Q 분포의 상위 쪽으로 치우친 가치; 분포 밖 max를 하지 않고 데이터 내 좋은 행동 쪽을 추린다.
`, 'short')
  },
  {
    id: 'b', title: '세트 B · 수식과 구현',
    tf: parse(String.raw`
01-1:25; 칩 설계나 로봇 제어는 여러 행동의 연쇄 결과를 평가하는 순차 결정 사례다.; T; 한 단계의 좋은 선택이 전체 과업의 성과를 보장하지 않는다.
01-2:08@hw1; HW1의 Normal 정책에서 std = torch.exp(self.logstd)는 logstd를 양의 표준편차로 바꾼다.; T; 평균 출력 [B,d_a]와 std [d_a]가 broadcasting된다.
01-2:19@hw1; HW1 do_relabel_with_expert는 학습 정책의 action 배열을 그대로 전문가 라벨로 저장한다.; F; 학습 정책 방문 observation을 전문가에게 질의해 action을 교체한다.
01-2:35; diffusion policy는 여러 denoising 단계를 거쳐 행동을 생성한다.; T; 복잡한 다봉 행동 분포를 표현하는 데 유리하지만 추론 계산이 늘어난다.
02-1:23; MRP에는 보상 구조가 있지만 행동 선택은 없다.; T; MDP가 되면 행동과 행동 조건부 전이가 추가된다.
02-1:29; 초기 상태 분포 $p_0$가 바뀌어도 같은 정책의 평균 성능은 언제나 같다.; F; 쉬운 시작점에서만 성공하는 정책이라면, 쉬운 시작점의 비중이 높을수록 평균 성공률도 올라간다.
02-1:20; 화면 한 장에 속도가 보이지 않는다면 frame stack은 Markov성에 가까워지도록 도울 수 있다.; T; 연속 관측의 차이에서 움직임 정보를 일부 복원한다.
02-2:08; 로그 궤적확률은 인수의 곱을 합으로 바꾼다.; T; 따라서 각 시점의 정책 log probability 기울기를 합할 수 있다.
02-2:15; REINFORCE는 수집 정책과 다른 오래된 trajectory를 보정 없이 그대로 써도 정확한 on-policy gradient다.; F; 표본 분포가 바뀌면 기대값이 달라져 importance correction 등이 필요하다.
03-1:09; score function ∇θlogπθ(a|s)의 행동별 기대값은 0이다.; T; 확률합 1의 기울기가 0이기 때문이다.
03-1:26; baseline을 빼면 항상 gradient의 분산이 감소한다.; F; 기댓값은 보존되지만 잘못 고른 baseline은 분산을 키울 수도 있다.
03-2:09@hw2; HW2 스타터의 GAE는 rollout 경계에서 다음 value와 다음 advantage를 모두 제외한다.; T; 스타터는 rollout 끝을 <code>terminals[i]</code>에 기록한다. 이 과제의 코드에서는 <code>1.0 - terminals[i]</code>를 두 항에 모두 곱한다. 잘림을 별도로 처리하는 구현은 마지막 실제 관측에서 bootstrap할 수 있다.
03-2:14@hw2; HW2 PPO에서 <code>old_logp</code>를 매 minibatch마다 현재 정책으로 다시 계산해도 확률비의 의미는 같다.; F; 같은 정책으로 <code>logp</code>와 <code>old_logp</code>를 계산하면 두 값의 차가 0이라 비율이 1이다. 분모에 수집 정책의 로그확률을 저장해야 그때부터의 변화를 잴 수 있다.
04-1:24@hw3; critic이 예측한 Q값이 높아지면 실제 평가 반환도 반드시 높아진다.; F; Q는 학습된 예측이므로 과대평가나 발산이 있으면 실제 성과와 멀어질 수 있다.
04-1:18@hw3; HW3 get_action의 관측에 이미 [None] batch 축을 붙였다면 또 붙여도 critic 입력 모양은 같다.; F; 두 번 붙이면 [1,1,d_s]가 되어 일반적인 [B,d_s] 입력과 다르다.
04-1:27@hw3; 동일 잡음 추정치에서 max를 취하면 추정 오차가 양의 방향으로 선택되기 쉽다.; T; E[max X]≥max E[X]가 과대평가 직관이다.
04-1:32; PER는 큰 TD 오차 전이를 자주 뽑으며 생기는 sampling bias를 중요도 가중치로 보정할 수 있다.; T; 우선순위 sampling은 균등 replay와 다른 분포다.
04-1:38; C51은 연속적인 반환 분포를 고정된 지지점 위 확률로 근사한다.; T; Bellman으로 이동한 질량을 지지점으로 투영한다.
05-1:13; 유한한 이산 행동처럼 연속 행동 전체의 Q를 빠짐없이 열거할 수 있다.; F; 무한한 후보에 대한 명시적 max가 어렵다.
05-1:21; TD3의 delayed actor update는 critic보다 actor를 덜 자주 갱신한다.; T; 불안정한 critic 추정치를 매번 즉각 추종하는 것을 줄인다.
05-1:32; SAC의 온도 α는 고정만 가능하고 학습으로 조절할 수 없다.; F; 목표 엔트로피를 기준으로 α를 자동 조절할 수 있다.
05-2:05; Atari 점수를 비교할 때 frame skip과 총 환경 frame 예산을 확인해야 한다.; T; 업데이트 수만 같아도 실제 환경 상호작용량은 다를 수 있다.
06:12; TD3+BC는 actor 목표에 행동복제 항을 더해 데이터 행동에서 크게 벗어나지 않도록 한다.; T; 가치 개선과 데이터 근접성을 절충한다.
06:28; AWR은 advantage가 높은 데이터 행동의 log-likelihood에 더 큰 가중치를 준다.; T; exp(A/β) 형태의 가중치가 대표적이다.
06:33; expectile regression에서 $\tau=0.5$이면 상수 배를 제외하고 평균 제곱오차와 같다.; T; 양의 잔차에는 $\tau$, 음의 잔차에는 $1-\tau$를 곱한다. 둘 다 $0.5$이면 모든 제곱오차를 같은 비중으로 반영한다.
`, 'tf'),
    mc: parse(String.raw`
02-2:10; 정책경사 유도에서 θ에 무관한 환경 전이확률은 어떻게 되는가?; log에 남고 반드시 미분한다 ~ 로그 궤적확률의 θ 기울기에서 0이 된다 ~ 보상 함수와 합쳐진다 ~ 행동 분포의 분모로 간다; 1; 환경 전이는 궤적 확률에는 있지만 θ 미분 결과에는 나타나지 않는다.
03-2:09@hw2; GAE에서 λ를 0에 가깝게 하면 어떤 변화가 가장 직접적인가?; 더 긴 TD 오차를 같은 무게로 더함 ~ 한 단계 TD residual의 비중 증가 ~ importance ratio가 1로 고정 ~ entropy가 증가; 1; (γλ)^l 가중치가 빠르게 줄어 짧은 추정이 된다.
04-1:16@hw3; DQN의 moving target을 완화하는 장치는?; ε-greedy ~ target network ~ frame stack ~ reward clipping만 사용; 1; 일정 기간 고정한 별도 Q망으로 TD 목표를 만든다.
05-1:21; TD3에 속하지 않는 것은?; twin critics ~ delayed actor update ~ target policy smoothing ~ entropy temperature 자동 조절; 3; 자동 온도 조절은 SAC의 특징이다.
`, 'mc'),
    short: parse(String.raw`
01-1:07; 즉시 보상 최적화와 누적 반환 최적화의 차이를 한 문장으로 설명하자.; 누적 반환은 현재 행동이 미래 상태·보상에 주는 영향까지 본다.; 순차 결정에서는 탐색이나 준비 행동의 즉시 보상이 작아도 미래 성과가 클 수 있다.
01-2:08@hw1:code; HW1에서 <code>observation</code>, <code>self.mean_net</code>, <code>self.logstd</code>로 Normal 행동 분포를 반환하라.; mean = self.mean_net(observation)\nstd = torch.exp(self.logstd)\nreturn distributions.Normal(mean, std); 지수화한 표준편차는 양수다. 행동 차원별 표준편차는 배치의 각 관측에 공유된다.
01-2:19@hw1; HW1 DAgger의 trajs[i]["action"]에 넣을 전문가 호출 식은?; <code>expert_policy.get_action(trajs[i]["observation"])</code>; 학습 정책이 방문한 관측 전체를 전문가가 재라벨링한다.
01-2:35; diffusion policy의 생성 절차와 장점 하나를 말하자.; 잡음에서 반복 denoising해 행동을 만들며 다봉 분포를 표현한다.; 한 상태에서 여러 그럴듯한 행동 모드를 모형화하기 좋다.
02-1:23; Markov chain에 무엇을 더하면 MRP가 되는가?; 보상 함수와 보통 할인율.; 상태 전이만 가진 과정에 누적 보상의 개념을 더한다.
02-1:25; MRP에 무엇을 더하면 MDP가 되는가?; 행동 선택과 행동 조건부 전이·보상.; 정책이 선택할 수 있는 행동이 생긴다.
02-1:29; 목적함수 $J(\pi)$에서 초기분포 $p_0$의 역할은?; 시작 상태별 가치를 평균하는 가중치다.; $J(\pi)=\mathbb E_{s_0\sim p_0}[V^\pi(s_0)]$로 쓴다. 정책이 그대로여도 자주 만나는 시작점이 달라지면 평균 반환이 바뀔 수 있다.
02-1:35; partial observation을 Markov 상태로 착각하면 생기는 문제 하나는?; 같은 관측에서 미래가 과거 정보에 따라 달라질 수 있다.; 숨겨진 속도 때문에 같은 화면에서도 서로 다른 행동이 필요할 수 있다.
02-2:09; $\nabla_\theta\mathbb E_{\tau\sim p_\theta}[R(\tau)]$에 로그미분을 적용하자. 궤적을 고정하면 $R(\tau)$에는 $\theta$가 직접 들어가지 않는다.; $\mathbb E_{\tau\sim p_\theta}[R(\tau)\nabla_\theta\log p_\theta(\tau)]$; 미분과 적분을 바꾼 뒤 $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$를 대입한다. $p_\theta$가 다시 생겨 같은 분포에서 모은 궤적으로 평균할 수 있다.
02-2:10; 궤적의 환경 전이확률을 몰라도 policy gradient를 추정할 수 있는 가정은?; 환경 전이가 정책 매개변수 θ에 직접 의존하지 않는다.; 이때 ∇θlog P(s′|s,a)=0이다.
02-2:16; REINFORCE gradient의 분산이 긴 궤적에서 커지기 쉬운 이유는?; 확률적인 행동·전이·먼 미래 보상이 모두 표본 가중치에 들어가기 때문이다.; 같은 행동도 다른 궤적 반환을 가질 수 있다.
03-1:09; 고정한 상태 $s$에서 점수 함수의 기대값이 0인 이유를 확률합으로 보이자.; $\sum_a\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s)=\nabla_\theta\sum_a\pi_\theta(a\mid s)=0$; 로그를 미분하면 생기는 분모가 $\pi_\theta(a\mid s)$와 약분된다. 남은 것은 확률합 1의 미분이다.
03-1:25@hw2; 상태 baseline b(s)를 빼도 정책경사 기댓값이 보존되는 핵심 항등식은?; Eₐ[∇θlogπθ(a|s)b(s)]=0.; b(s)가 선택된 행동에 의존하지 않아 확률합의 기울기로 묶인다.
03-1:30; actor와 critic은 각각 무엇을 학습하는가?; actor는 정책, critic은 가치 또는 advantage 추정.; critic의 피드백이 actor의 업데이트 가중치를 제공한다.
03-2:09@hw2; HW2 GAE의 역순 반복에서 <code>delta</code>를 <code>values</code>, <code>rewards</code>, <code>terminals</code>, <code>gamma</code>로 적자. <code>values</code>에는 마지막 더미 값 0을 붙였다.; <code>delta = rewards[i] + gamma * (1.0 - terminals[i]) * values[i+1] - values[i]</code>; 마지막 더미 값은 배열 끝에서 인덱스를 안전하게 읽게 한다. 배열 중간의 rollout 경계에서는 마스크가 다음 궤적의 첫 value를 제거한다.
03-2:18@hw2:code; HW2 PPO에서 <code>logp</code>, <code>old_logp</code>, <code>advantages</code>, <code>ppo_cliprange</code>로 최소화할 actor 손실을 적어라.; ratio = torch.exp(logp - old_logp)\nclipped = ratio.clamp(1 - ppo_cliprange, 1 + ppo_cliprange)\nloss = -torch.minimum(ratio * advantages, clipped * advantages).mean(); 확률비에 advantage를 곱한 두 값을 표본별로 비교한다. 최솟값을 최대화하므로 손실에는 음수를 붙인다.
03-2:18@hw2; PPO에서 $\widehat A_t=-2$, $\epsilon=0.2$, 확률비 $\rho_t=0.6$일 때 표본 하나의 최대화 목적값은?; $\min(0.6\cdot(-2),0.8\cdot(-2))=-1.6$.; $\widehat A_t$가 음수라 더 작은 비율에 곱한 값이 오히려 더 크다. 0.8 아래에서 확률을 더 줄여도 목적값의 추가 이득은 없다.
04-1:13@hw3; DQN replay buffer에서 무작위 minibatch를 쓰는 이유 둘은?; 연속 샘플 상관 완화, 과거 경험 재사용.; 둘은 안정성과 표본 효율에 각각 기여한다.
04-1:18@hw3; 행동이 $m$개이고 greedy 분기에서 항상 같은 행동을 고른다. 균등 $\epsilon$-greedy에서 그 행동의 전체 선택확률은?; $1-\epsilon+\epsilon/m$.; 확률 $1-\epsilon$의 활용과 확률 $\epsilon$의 탐색에서 모두 그 행동이 나올 수 있다.
04-1:16@hw3:code; HW3에서 <code>next_qa_values</code>가 $[B,m]$, <code>next_action</code>이 $[B,1]$일 때 선택한 다음 행동의 Q를 $[B]$로 꺼내라.; next_q_values = next_qa_values.gather(1, next_action).squeeze(1); 행동 후보 차원에서 선택한 열 하나만 읽는다. 행동축만 지워 배치축을 유지한다.
04-1:27@hw3; 한 단계만 있는 동등 보상 m개 행동 toy 예제에서 max 추정은 왜 m이 커질수록 위로 치우치는가?; 더 큰 양의 잡음을 가진 행동이 선택될 기회가 늘기 때문이다.; true Q가 모두 같아도 E[max noisy Q]는 보통 0보다 크다.
04-1:32; PER에서 큰 TD 오차를 가진 전이를 더 자주 뽑는 목적과 그 부작용을 하나씩 적자.; 예측이 많이 어긋난 전이를 자주 학습한다. 균등 replay보다 그 전이가 손실에 더 많이 반영된다.; 이 표본분포 차이는 중요도 가중치로 보정할 수 있다. 큰 TD 오차가 보상 잡음에서 왔다면 자주 뽑는 이점은 작다.
05-1:14; DDPG에서 actor μθ(s)의 출력은 확률인가 행동인가?; 결정적 행동.; 탐색 중에는 행동에 외부 잡음을 더할 수 있다.
05-1:21; TD3의 clipped double Q target은 두 critic 중 무엇을 사용하는가?; 작은 Q값.; 과대평가된 critic 한쪽의 값을 그대로 따라가지 않도록 한다.
05-1:31; SAC actor가 증가시키는 두 항을 말하자.; critic이 평가한 Q와 정책 엔트로피.; 최대 엔트로피 RL의 목적과 일치한다.
05-1:32; SAC의 α가 커지면 정책에 어떤 압력이 커지는가?; 더 높은 엔트로피를 유지하는 압력.; 동일 Q라면 더 무작위적인 정책을 선호한다.
05-2:05; Atari의 입력 frame stack이 필요한 직관은?; 한 장의 화면에는 물체 이동 방향·속도가 드러나지 않을 수 있다.; 여러 프레임을 모으면 시간 정보를 일부 복원한다.
06:12; TD3+BC actor 목적의 두 구성요소는?; Q를 높이는 항과 데이터 행동에 맞추는 BC 항.; 데이터에서 벗어난 미검증 행동을 억제한다.
06:28; AWR에서 exp(A/β)의 β가 작아지면 어떤 변화가 생기는가?; 좋은 advantage 행동에 더 선택적으로 큰 가중치가 몰린다.; β는 데이터 행동 사이의 선호 강도를 조절한다.
`, 'short')
  },
  {
    id: 'c', title: '세트 C · 비교와 응용',
    tf: parse(String.raw`
01-1:26; 인간 선호 피드백을 이용한 정책 개선은 누적 보상에 기반한 강화학습 응용으로 해석할 수 있다.; T; 선호로부터 만든 보상이나 평가 신호를 정책 개선에 활용한다.
01-2:13@hw1; HW1 BC update에서 log_prob 결과가 [B,d_a]이면 sum(-1).mean()으로 scalar loss를 만들 수 있다.; T; 먼저 행동 차원을 합치고 나서 batch 평균을 취한다.
01-2:25; ACT의 action chunking은 매 시점 독립 행동만 예측하는 대신 짧은 행동 묶음을 예측한다.; T; 장기 조작에서 시간적 일관성을 줄 수 있다.
01-2:35; diffusion policy는 정책이 반드시 하나의 평균 행동만 출력하게 한다.; F; 복잡하고 여러 모드인 행동 분포를 표현할 수 있다.
02-1:16; 할인율 γ=0이면 반환에는 현재 즉시 보상만 남는다.; T; γ의 양의 거듭제곱이 붙은 미래 항이 모두 0이 된다.
02-1:20; Markov 성질은 어떤 관측 표현을 쓰는지와 무관하게 자동으로 성립한다.; F; 상태 표현이 미래 예측에 필요한 정보를 담아야 한다.
02-1:28; 확률적 정책의 행동확률은 각 상태에서 합이 1이다.; T; 이는 score function의 평균 0 증명에도 쓰인다.
02-2:09; 정책경사의 score function estimator는 환경의 미분 가능성을 요구한다.; F; 관측한 궤적과 정책의 log probability gradient를 사용한다.
02-2:11; REINFORCE는 표본 반환이 같은 행동에도 매번 달라질 수 있어 gradient 분산이 크다.; T; 환경과 정책의 난수가 반환에 영향을 준다.
03-1:16; Vπ(s)는 특정 행동 a를 첫 단계에 강제로 선택한 뒤의 기대 반환이다.; F; 그것은 Qπ(s,a)의 정의이고 Vπ(s)는 정책의 행동 평균이다.
03-1:29; advantage가 0이면 그 행동은 해당 상태에서 정책의 평균 수준이다.; T; Aπ(s,a)=Qπ(s,a)−Vπ(s)다.
03-2:09@hw2; λ가 커질수록 GAE는 일반적으로 더 긴 시간 범위의 TD residual을 이용한다.; T; bias–variance 절충에서 긴 반환에 가까워진다.
03-2:18@hw2; HW2에서 ptu.from_numpy로 변환된 이산 행동을 Categorical.log_prob에 그대로 float로 넣는 편이 안전하다.; F; 이산 행동 인덱스는 long tensor로 변환한다.
04-1:17@hw3; HW3 update_critic에서 현재 Q 계산을 torch.no_grad 안에 넣으면 critic으로 gradient가 흐르지 않는다.; T; target 계산만 no_grad로 묶는다.
04-1:27@hw3; Double DQN은 두 추정이 독립일수록 선택 오차와 평가 오차의 결합을 줄이기 쉽다.; T; 완전 독립은 아니더라도 온라인·target 분리가 편향을 줄인다.
04-1:29; n-step 목표에서 n을 늘리면 bootstrap 비중이 뒤로 밀린다.; T; 더 많은 관측 보상을 직접 합산한다.
04-1:37; C51의 51은 고정 지지점의 개수를 가리킨다.; T; 반환 분포를 51개 위치의 확률질량으로 나타낸다.
04-1:41; Rainbow는 DQN의 여러 개선을 결합한 알고리즘이다.; T; Double, PER, n-step, distributional 등 여러 장치를 함께 쓴다.
05-1:15; DDPG의 actor gradient는 critic의 행동 입력에 대한 gradient를 사용한다.; T; ∇ₐQ를 μθ의 매개변수 기울기와 연결한다.
05-1:21; TD3는 두 critic의 큰 값을 사용해 낙관적인 target을 만든다.; F; 작은 값을 사용해 과대평가를 완화한다.
05-1:28; SAC는 확률적 actor를 사용해 탐색과 엔트로피를 목적에 포함한다.; T; DDPG·TD3의 결정적 actor와 구별된다.
05-2:11; 실제 로봇 평가에는 성공률뿐 아니라 과업 분포와 반복 실험 조건이 중요하다.; T; 한 시연의 성공이 일반화 성능을 말해주지는 않는다.
06:06; offline RL에서 데이터 행동의 support 밖으로 정책이 가면 Q 추정 오차가 커질 수 있다.; T; 그 행동의 실제 전이·보상을 관찰하지 못했다.
06:15; CQL과 TD3+BC는 정확히 같은 위치에 BC penalty를 두는 방법이다.; F; TD3+BC는 actor를 데이터에 묶고 CQL은 critic의 가치 추정을 보수화한다.
06:35; IQL은 expectile V, 데이터 행동 Q, advantage 가중 BC로 구성된다.; T; 데이터 밖 행동에 대한 직접 max를 피하는 설계다.
`, 'tf'),
    mc: parse(String.raw`
01-2:25; 행동 묶음을 예측해 조작 동작의 시간적 일관성을 다루는 모델은?; ACT ~ CQL ~ DQN ~ PER; 0; ACT는 action chunk를 예측하는 모방학습 방법이다.
04-1:32; TD 오차가 큰 경험을 더 자주 뽑는 기법은?; target network ~ prioritized replay ~ GAE ~ target smoothing; 1; PER는 우선순위에 따라 replay sample 분포를 바꾼다.
05-1:28; 최대 엔트로피 목적을 명시적으로 사용하는 알고리즘은?; DDPG ~ TD3 ~ SAC ~ DQN; 2; SAC는 Q와 정책 엔트로피를 함께 최적화한다.
06:15; 데이터 밖 행동의 Q를 보수화하는 방법은?; CQL ~ DAgger ~ REINFORCE ~ ACT; 0; CQL은 보지 못한 행동의 높은 Q 추정을 억제한다.
`, 'mc'),
    short: parse(String.raw`
01-1:29; 로봇 보행을 RL로 모델링할 때 상태·행동·보상의 예를 각각 하나씩 들자.; 상태: 관절 자세, 행동: 모터 명령, 보상: 전진 속도.; 낙상 패널티나 에너지 비용을 더할 수 있다.
01-2:13@hw1:code#shared-indices; HW1 replay의 <code>idx</code>가 이미 뽑혔다. <code>self.obs</code>, <code>self.acs</code>, <code>self.rews</code>, <code>self.next_obs</code>, <code>self.terminals</code>에서 한 배치를 이 순서대로 반환하라.; return (self.obs[idx], self.acs[idx], self.rews[idx],\n        self.next_obs[idx], self.terminals[idx]); 같은 인덱스로 관측, 행동, 보상, 다음 관측, 종료를 꺼내 전이의 짝을 보존한다.
01-2:25; ACT가 단일 행동 대신 예측하는 단위는?; action chunk, 즉 짧은 연속 행동 묶음.; 조작 정책의 시간적 일관성을 높이는 설계다.
01-2:35; diffusion policy가 단일 평균 예측보다 유리한 행동 분포의 성질은?; 여러 행동 모드가 공존하는 다봉성.; 한 물체를 왼쪽 또는 오른쪽으로 우회하는 행동을 모두 표현할 수 있다.
02-1:16; γ가 0에 가까울 때와 1에 가까울 때 정책의 시간적 관점은?; 0에 가까우면 즉시 보상, 1에 가까우면 먼 미래도 크게 반영.; γ는 유효 시간 범위와 수렴 조건에도 관련된다.
02-1:20; 관측 한 장이 Markov가 아닐 수 있는 로봇 예를 들자.; 같은 위치 관측에도 속도가 다른 경우.; 속도에 따라 다음 상태와 필요한 제어가 달라진다.
02-1:28; 결정적 정책과 확률적 정책을 각각 기호로 적자.; 결정적 a=μ(s), 확률적 a∼π(·|s).; 확률적 정책은 상태마다 행동 분포를 정의한다.
02-1:29; 두 시작 상태의 비중이 각각 0.3, 0.7이면 J(π)는 어떻게 계산하는가?; 0.3Vπ(s₁)+0.7Vπ(s₂).; 초기분포에 대한 상태가치의 기대값이다.
02-2:08; 궤적 확률의 log를 취했을 때 정책 항은 어떤 형태가 되는가?; ∑ₜlogπθ(aₜ|sₜ).; 곱으로 연결된 시간별 정책확률이 합이 된다.
02-2:11; REINFORCE가 한 episode가 끝나기 전에는 정확한 Monte Carlo 반환을 모르는 이유는?; 미래 보상이 아직 관측되지 않았기 때문.; full return을 가중치로 쓰려면 이후 결과가 필요하다.
02-2:15; off-policy 궤적을 단순히 on-policy처럼 쓰면 무엇이 어긋나는가?; 샘플 분포가 현재 정책의 궤적 분포와 다르다.; importance ratio나 다른 off-policy 방법이 필요하다.
03-1:16; Vπ와 Qπ의 관계를 기대값으로 적자.; Vπ(s)=E_{a∼π(·|s)}[Qπ(s,a)].; 상태가치는 정책이 고를 첫 행동들의 행동가치 평균이다.
03-1:29; advantage가 음수인 행동의 log probability는 정책경사 ascent에서 어느 방향으로 변하는가?; 대체로 감소하는 방향.; 평균보다 못한 행동의 선택 가능성을 낮춘다.
03-1:26; baseline이 unbiased gradient를 보장해도 나쁜 baseline이 불리한 이유는?; gradient 추정 분산을 오히려 늘릴 수 있다.; 불편성과 작은 분산은 별개의 성질이다.
03-2:09@hw2; λ=0인 GAE와 λ≈1인 GAE의 일반적인 bias–variance 경향은?; λ=0은 짧고 분산이 낮지만 가치함수 편향에 민감, λ≈1은 긴 반환과 높은 분산.; 정확한 경향은 가치함수와 환경에도 의존한다.
03-2:09@hw2:code#advantage-backward; HW2에서 한 궤적의 TD 잔차 배열 <code>deltas</code>와 <code>gamma</code>, <code>gae_lambda</code>가 주어졌다. 종료 뒤 advantage를 0으로 두고 전체 advantage 배열을 계산하라.; advantages = np.empty_like(deltas)\nrunning = 0.0\nfor t in range(len(deltas) - 1, -1, -1):\n    running = deltas[t] + gamma * gae_lambda * running\n    advantages[t] = running; 매 단계의 누적값은 다음 시점의 advantage다. TD 잔차는 이미 계산됐으므로 여기서는 보상이나 가치를 다시 더할 필요가 없다.
03-2:13@hw2; importance ratio가 1이라는 것은 해당 (s,a)에서 무엇을 뜻하는가?; 새 정책과 수집 정책의 해당 행동확률이 같다.; 전체 정책이 동일하다는 뜻까지는 아니다.
04-1:16@hw3; DQN에서 온라인 망과 target 망이 맡는 역할을 각각 말하자.; 온라인 망은 학습할 Q, target 망은 TD 목표 계산.; target 망은 느리게 갱신해 목표를 안정화한다.
04-1:16@hw3; HW3 run_hw3.py는 truncated 전이를 replay에 넣는가?; 아니요. <code>if not truncated</code> 블록에서만 insert한다.; 저장된 terminated 전이는 done 마스크로 bootstrap을 끄며 시간 제한 전이는 이 runner에서 학습 표본에 없다.
04-1:27@hw3:code#double-target; HW3 Double DQN에서 <code>next_obs</code>, <code>reward</code>, <code>done</code>으로 <code>target_values</code>를 계산하라. 두 critic과 할인율은 과제의 속성을 사용한다.; with torch.no_grad():\n    next_action = self.critic(next_obs).argmax(dim=1, keepdim=True)\n    next_qa_values = self.target_critic(next_obs)\n    next_q_values = next_qa_values.gather(1, next_action).squeeze(1)\n    target_values = reward + self.discount * (1 - done.float()) * next_q_values; 온라인 망에서 열을 정하고 target 망에서 그 열을 읽는다. 실제 종료 전이에서는 보상만 남고, target 계산에는 경사가 흐르지 않는다.
04-1:29; $n>1$인 Q 목표에서 마지막을 greedy 값으로 채워도 수집 정책의 영향이 남는 부분은?; 중간 행동 $a_{t+1},\ldots,a_{t+n-1}$이 만든 보상과 상태다.; 처음 행동 $a_t$는 현재 Q의 조건이다. 마지막의 최댓값은 중간에 실제로 취한 행동을 바꾸지 못한다.
04-1:38; C51에서 Bellman으로 이동한 반환 질량이 지지점 사이에 놓이면 무엇을 하는가?; 인접한 고정 지지점들로 확률 질량을 투영한다.; 고정 범위와 간격을 유지하며 분포를 학습한다.
05-1:15; DDPG가 유한 이산 행동의 max 연산 대신 사용하는 것은?; 결정적 actor μθ(s)의 행동 출력.; critic의 Q(s,μθ(s))를 높이는 방향으로 actor를 학습한다.
05-1:21; TD3에서 critic을 두 개 두는 이유를 말하자.; 높은 Q 추정 한쪽을 그대로 믿지 않고 작은 값을 target에 쓰기 위해.; 과대평가를 완화하는 clipped double Q다.
05-1:28; SAC와 TD3의 actor가 출력하는 것을 대비하자.; SAC는 확률적 행동 분포, TD3는 결정적 행동.; SAC는 엔트로피를 목적에 포함한다.
05-1:30; soft Bellman backup이 일반 backup과 다른 핵심 항은?; 다음 정책의 −αlogπ(a′|s′) 엔트로피 보너스.; soft value는 보상과 엔트로피를 함께 누적한다.
05-2:02; 평균 return이 같은 두 실험의 안정성을 비교하려면 무엇을 함께 보고할까?; 여러 seed의 표준편차 또는 분산.; 우연한 seed 하나의 결과만으로 안정성을 판단하기 어렵다.
06:15; CQL이 손대는 학습 대상과 TD3+BC가 직접 제한하는 대상을 대비하자.; CQL은 critic의 Q, TD3+BC는 actor의 행동.; 둘 다 데이터 밖 행동의 낙관적 선택을 줄이려 한다.
06:35; IQL의 정책 학습에서 높은 advantage 행동은 어떻게 처리하는가?; 가중치를 높여 더 강하게 행동복제한다.; 데이터 안의 좋은 행동에 초점을 맞춘다.
`, 'short')
  }
];
