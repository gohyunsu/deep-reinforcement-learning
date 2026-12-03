export const groups = [
  {
    title: '모방학습', intro: 'BC는 모아 둔 시연을 따르고, DAgger는 현재 정책이 실제로 방문한 곳에서 새 교정 행동을 얻는다.',
    rows: [
      ['BC', '전문가 상태·행동 쌍', '지도학습으로 $\\pi(a\\mid s)$를 맞춤', '환경을 새로 실행하지 않고 지도학습 가능', '실행 중의 낯선 상태에 취약', '01-2:08', 'hw1'],
      ['DAgger', '학습 정책의 방문 상태 + 전문가 라벨', '방문한 관측에 전문가 행동을 붙여 기존 자료에 합침', '실행 중 이탈한 상태의 복구를 배울 수 있음', '반복적인 전문가 질의 비용', '01-2:19', 'hw1'],
      ['ACT', '로봇 시연 궤적', '짧은 action chunk를 한 번에 예측', '시간적으로 일관된 조작', 'chunk 경계와 긴 작업의 오류 누적', '01-2:25', null],
      ['Diffusion Policy', '로봇 시연 궤적', '잡음에서 반복 denoising으로 행동 생성', '다봉 행동 분포 표현', '반복 추론의 계산 비용', '01-2:35', null]
    ]
  },
  {
    title: 'On-policy 정책경사', intro: 'REINFORCE와 actor–critic은 행동에 곱할 성과 신호를 다르게 만든다. GAE는 그 성과를 추정하고, PPO는 같은 rollout으로 정책을 여러 번 갱신할 때 이득을 제한한다.',
    rows: [
      ['REINFORCE', '현재 정책의 완성된 궤적', '$\\nabla_\\theta\\log\\pi_\\theta(a_t\\mid s_t)$에 반환을 곱함', '환경 전이 미분 없이 직접 정책 개선', '높은 분산과 rollout 비용', '02-2:11', 'hw2'],
      ['Actor–Critic', '현재 정책 rollout', 'critic으로 advantage를 추정해 정책경사의 가중치로 사용', 'baseline과 bootstrap으로 분산 감소', 'critic 편향이 actor에 전파', '03-1:30', 'hw2'],
      ['GAE', 'rollout + 학습된 가치함수', 'TD 잔차를 $(\\gamma\\lambda)^l$로 가중해 미래 잔차까지 합산', 'advantage의 편향·분산 조절', '$\\lambda$와 가치함수 품질에 민감', '03-2:09', 'hw2'],
      ['PPO-Clip', '이전 정책의 rollout batch', '$\\min(\\rho_t\\widehat A_t,\\bar\\rho_t\\widehat A_t)$ 최대화', '같은 rollout으로 여러 번 갱신', '확률비 자체는 clip 구간 밖으로 갈 수 있음', '03-2:18', 'hw2']
    ]
  },
  {
    title: '가치 기반 RL과 연속 행동', intro: '이산 행동을 다루는 DQN은 한 상태의 행동별 Q를 비교한다. 연속 행동을 다루는 DDPG·TD3·SAC는 actor에서 후보 행동을 얻어 critic으로 평가한다.',
    rows: [
      ['Q-learning', '수집 정책이 기록한 전이', '$r+\\gamma(1-d)\\max_{a\\prime}Q(s\\prime,a\\prime)$로 회귀 목표 계산', 'off-policy 가치 개선', '함수 근사·bootstrap·off-policy 결합의 불안정성', '04-1:06', 'hw3'],
      ['DQN', 'replay buffer의 이산 행동 전이', 'Q-network + target network + replay', '픽셀 입력에도 확장', 'moving target·상관·탐색 관리 필요', '04-1:10', 'hw3'],
      ['Double DQN', 'DQN replay', '온라인 망으로 선택, target 망으로 평가', 'max 과대평가 완화', '편향 완전 제거는 아님', '04-1:27', 'hw3'],
      ['n-step Q', '연속된 $n$개 전이', '$n$개 보상 후 bootstrap', '더 먼 보상 신호의 빠른 전파', 'off-policy 중간 행동에 주의', '04-1:29', null],
      ['PER', '우선순위가 있는 replay', '큰 TD 오차 전이를 자주 추출', '예측 오차가 큰 경험에 학습 집중', 'sampling bias와 보정 필요', '04-1:32', null],
      ['C51', '이산 행동 전이', '고정 지지점 위 반환 분포 예측', '평균 밖 반환 분포 정보', '지지 범위·투영의 선택', '04-1:37', null],
      ['Rainbow', 'Atari 등 이산 행동 전이', 'Double·PER·n-step·분포학습 등 결합', '여러 DQN 개선을 한 정책에 적용', '개별 장치의 기여 분리 필요', '04-1:41', null],
      ['DDPG', 'replay의 연속 행동 전이', '결정적 actor로 $\\arg\\max_a Q$ 근사', '연속 행동 off-policy 학습', 'critic 과대평가·정책 불안정', '05-1:15', null],
      ['TD3', 'replay의 연속 행동 전이', 'twin critics + delayed actor + target smoothing', 'DDPG의 불안정성 완화', '탐색 잡음과 하이퍼파라미터 의존', '05-1:21', null],
      ['SAC', 'replay의 연속 행동 전이', '확률적 actor + 최대 엔트로피 목적', '다양한 행동을 유지하며 전이를 재사용', '온도·엔트로피 목표의 설정', '05-1:28', null]
    ]
  },
  {
    title: '고정 데이터의 Offline RL', intro: '고정 데이터에서 어떤 행동을 실제로 해 봤는지부터 확인한다. TD3+BC는 정책을 기록된 행동 근처에 두고, CQL은 critic의 추정을 조절한다.',
    rows: [
      ['Filtered BC', '성공 또는 고반환 데이터', '좋은 사례만 골라 BC', '단순한 보상 활용', '필터 기준·데이터 커버리지에 민감', '06:27', null],
      ['AWR', '고정된 행동 데이터', '$e^{A(s,a)/\\beta}$ 가중 BC', '좋은 데이터 행동을 연속적으로 선호', '가치·advantage 오차에 민감', '06:28', null],
      ['TD3+BC', '고정된 연속 행동 데이터', 'TD3 actor에 BC penalty 추가', '정책이 데이터 행동을 크게 벗어나는 것 억제', 'Q 개선과 BC 강도의 절충', '06:12', null],
      ['CQL', '고정된 전이 데이터', '같은 상태에서 기록 행동에 비해 다른 행동의 Q를 낮추는 벌점', 'critic의 OOD 낙관 억제', '보수성 과하면 좋은 행동도 놓침', '06:15', null],
      ['IQL', '고정된 전이 데이터', 'expectile $V$ + 데이터 내 $Q$ + 가중 BC', '데이터 밖 행동의 직접 max 회피', '드물게 기록된 행동이나 Q 추정 오류에 민감', '06:35', null]
    ]
  }
];
