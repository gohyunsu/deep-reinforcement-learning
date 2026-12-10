<h2 id="midterm">중간고사 · Model-based RL 이전, HW1–3</h2>

한 세트는 **T/F 25문항, 객관식 4문항, 단답형 29문항**이다. 공식만 적기 전에 평균이 **어떤 정책의 표본**에 대한 것인지 확인한다. 같은 Q라도 정책 평가에서는 다음 행동을 정책으로 평균하고, 최적화에서는 가장 큰 값을 고른다.

### 보상에서 정책 갱신까지

$s_t,a_t$는 시점 $t$의 상태와 행동, $r_t$는 그 행동 직후의 보상이다. $\gamma$는 할인율이다. 현재부터의 반환을 $G_t$라 하면 $G_t=r_t+\gamma G_{t+1}$이다. 정책 $\pi$ 아래에서 상태만 고정하고 평균하면 $V^\pi(s)$, 첫 행동까지 고정하면 $Q^\pi(s,a)$를 얻는다. 둘의 차이 $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$는 그 행동이 정책의 평균 선택보다 얼마나 나은지 나타낸다. [MDP와 반환](../lecture/02-1.html#s16) · [행동가치와 advantage](../lecture/03-1.html#s17)

정책경사는 각 행동의 로그확률 기울기에 그 행동 이후의 성과를 곱한다. 시작 시점이 기준인 할인 목적을 정확히 미분하면 $\gamma^tG_t$가 곱해진다. 상태에만 의존하는 baseline은 상태를 고정했을 때 점수 함수의 평균이 0이므로 뺄 수 있다. GAE는 baseline을 뺀 여러 길이의 추정치를 TD 잔차의 합으로 계산한다. PPO에서는 그 advantage를 고정하고, 새 정책과 수집 정책의 로그확률 **차이를 지수화**해 비율을 만들고 목적의 추가 이득을 제한한다. [Reward-to-go](../lecture/03-1.html#s13) · [GAE](../lecture/03-2.html#s09) · [PPO-Clip](../lecture/03-2.html#s18)

### 가치 목표와 데이터 범위

DQN의 목표는 $y_t=r_t+\gamma(1-d_t)\max_b Q_{\mathrm{target}}(s_{t+1},b)$다. $d_t$는 실제 종료 표시, $b$는 다음 행동 후보다. Double DQN에서는 온라인 망이 다음 행동을 고르고 target 망이 그 한 행동을 평가한다. 온라인·오프라인 RL 모두 자료에 드문 행동의 Q가 잘못 클 수 있다. Offline RL에서는 그 행동을 실제로 다시 실행해 값을 바로잡기 어렵다. CQL은 기록 행동에 비해 다른 행동의 Q를 과하게 높이는 데 벌점을 주고, IQL은 데이터 행동의 가치로 다음 상태를 평가한다. [Double DQN](../lecture/04-1.html#s27) · [Offline RL의 coverage](../lecture/06.html#s08) · [전체 모델 비교](../midterm/models.html)

### HW1–3 손코딩

| 과제 | 직접 써 볼 코드 | 틀리기 쉬운 지점 |
| --- | --- | --- |
| [HW1 · BC와 DAgger](../assignments/hw1.html) | 독립 Normal의 행동축 로그밀도 합, 동일 인덱스로 replay 추출, 현재 정책 관측에 전문가 행동 다시 붙이기 | 관측과 행동의 짝, 행동축과 배치축 |
| [HW2 · 정책경사와 PPO](../assignments/hw2.html) | 뒤에서부터 반환과 GAE를 갱신하는 루프, 이전·현재 로그확률로 PPO 손실 계산 | 궤적 경계, 이전 로그확률과 advantage 고정 |
| [HW3 · DQN](../assignments/hw3.html) | 현재 행동 Q를 gather, 다음 행동 선택·평가, 실제 종료 마스크로 목표 계산 | 다음 Q의 shape이 $[B]$인지, target에만 경사를 끊는지 |

[중간고사 연습 세트](../midterm/index.html)

<h2 id="final">기말고사 · Model-based RL 이후, HW4–7</h2>

연습은 **세트마다 T/F 20문항, 객관식 10문항, 단답형 30문항**이다. 모형이 어디에서 추정한 값을 쓰는지 먼저 읽는다. Q, 미래 상태, 학습한 보상은 모두 잘못 추정될 수 있다. 예측값을 더 크게 만드는 행동이 실제로도 좋은지 확인할 신호가 필요하다.

### 어떤 결과를 예측하고 어디에 쓸까

| 방법 | 학습하거나 계산하는 것 | 시험에서 비교할 지점 |
| --- | --- | --- |
| [MPC·CEM](../lecture/07-1.html#s22) | 후보 행동열을 예측 모델에서 평가 | 첫 행동만 실행하고 실제 다음 관측에서 다시 계획한다. |
| [Dyna·MBPO](../lecture/07-1.html#s26) | 실제 replay 상태에서 시작한 가상 전이 | 가상 rollout은 정책 학습용 자료다. 길게 생성할수록 모델 오차에 더 많이 노출된다. |
| [Dreamer](../lecture/07-2.html#s14) · [TD-MPC](../lecture/07-2.html#s26) | 잠재공간에서 보상과 미래를 예측 | Dreamer는 상상으로 정책을 학습한다. TD-MPC는 실행 시 짧게 계획하고 끝 가치를 더한다. |
| [AlphaGo·AlphaGo Zero](../lecture/09-1.html#s37) | 규칙 모델로 수를 전개하고 트리 통계를 계산 | AlphaGo는 가치망과 rollout을 섞고, Zero는 가치망으로 잎을 평가한다. Zero의 정책은 self-play에서 얻은 방문 분포를 맞춘다. |
| [Decision Transformer](../lecture/14-2.html#s11) · [World Action Models](../lecture/14-2.html#s34) | 기록된 반환 조건으로 행동을 예측하거나, 행동과 미래 관측을 함께 학습 | 기록에서 본 높은 반환과 행동의 높은 기대 반환을 구별한다. 미래 관측을 함께 학습해도 실행 시 생성 여부는 모델 설계에 달려 있다. |

MCTS는 선택, 확장, 평가, backup 순으로 한 번 탐색한다. $N$회 방문한 간선의 평균이 $Q$이고 새 결과가 $u$라면 새 평균은 $(NQ+u)/(N+1)$이다. $u$는 그 간선에서 둘 차례인 선수 관점의 값이다. 백 차례인 잎의 가치가 $+0.6$이면 바로 앞 흑의 간선에는 $-0.6$이 들어간다. 탐색 중에는 가치와 탐색 보너스를 함께 보고, AlphaGo Zero의 정책 학습에는 루트의 방문 횟수 분포를 쓴다. [Backup 계산](../lecture/09-1.html#s12) · [탐색 우선순위](../lecture/09-1.html#s18)

### 보상, 표현, 시간에서 놓치기 쉬운 조건

- **보상과 선호.** $\tau_j$를 $j$번째 궤적, $U_j=R_\phi(\tau_j)$를 학습한 보상의 합이라 하자. Bradley–Terry에서 두 번째를 선호할 확률은 $\sigma(U_2-U_1)$이고, $\sigma(x)=1/(1+e^{-x})$다. 길이가 같으면 매 단계에 더한 상수가 점수 차이에서 빠진다. DPO에서는 같은 prompt의 두 응답을 비교할 때 정책의 정규화 상수가 빠진다. [선호 손실](../lecture/09-2.html#s26) · [DPO의 KL과 로그비](../lecture/10-1.html#s38)
- **Skill discovery와 계층 제어.** DIAYN은 상태에서 skill을 구별할 수 있게 하고, 거리 기반 방법은 움직일 수 있는 방향과 범위를 표현에 담으려 한다. 상위 정책이 고른 skill이 원시 행동을 $H$번 실행했다면 종료 뒤 가치에는 한 단계 할인율 $\gamma$를 $H$번 곱한다. 종료 상태가 다음 skill의 시작 분포에 들어가는지도 확인한다. [DIAYN의 정보량](../lecture/10-2.html#s20) · [Skill 단위 Bellman 식](../lecture/12-1.html#s21)
- **Sim-to-real과 전신 제어.** 같은 발 위치가 조명 때문에 다르게 보이면 관측 격차, 같은 발을 디뎠는데 마찰 때문에 미끄러지면 동역학 격차다. 동작을 닮는 보상과 실제 과제를 마치는 보상도 따로 확인한다. [현실 격차](../lecture/13-1.html#s06) · [RMA의 제어와 적응 주기](../lecture/13-2.html#s36) · [동작 추종과 과제 보상](../lecture/14-1.html#s19)
- **픽셀과 로봇 제어.** CURL의 positive는 같은 replay 관측의 두 변형이다. SADA에서는 강한 증강을 입력에 적용하면서 TD 비교 기준을 공유한다. 로봇은 카메라를 옮겨 관측 가능성을 바꿀 수 있으며, 시연 한 번의 실행 시간과 반복 실험에서 얻은 성공률은 각각 따로 집계한다. [CURL](../lecture/15-1.html#s03) · [SADA](../lecture/15-1.html#s10) · [능동 관측](../lecture/15-2.html#s07)

### HW4–7 손코딩

| 과제 | 직접 써 볼 코드 | 틀리기 쉬운 지점 |
| --- | --- | --- |
| [HW4 · SAC](../assignments/hw4.html) | score-function actor와 reparameterized actor, 두 critic의 backup, target 갱신 | score-function은 표본 행동을 고정하고, reparameterization에서는 행동을 통해서도 미분한다. |
| [HW5 · CQL](../assignments/hw5.html) | 기록 행동 Q를 꺼내고 전체 행동의 log-sum-exp에서 뺀 뒤 TD 손실에 더하기 | 두 배열의 shape은 $[B]$다. 고정할 값은 TD 목표다. |
| [HW6 · 모델과 MPC](../assignments/hw6.html) | 정규화한 상태 변화량 예측·복원, 모델별 rollout, CEM elite 갱신 | 모델·후보·시간축을 구별한다. 후보 점수는 모델별 반환을 다 계산한 뒤 평균한다. |
| [HW7 · 선호 보상](../assignments/hw7.html) | 시간축 보상 합, 두 logits의 soft-target cross entropy, rollout 보상 교체 | 라벨 $m$은 두 번째 궤적의 비중이므로 목표 분포는 $(1-m,m)$이다. |

[기말고사 연습 세트](../final/index.html)
