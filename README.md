# Deep Reinforcement Learning

[학습 사이트](https://gohyunsu.github.io/deep-reinforcement-learning/)

순차 의사결정에서 출발해 정책과 가치함수를 학습하고, 게임과 로봇 제어에 적용하는 한국어 가이드입니다. 24개 장의 슬라이드 875장에 이미지와 해설을 함께 배치했습니다. 수식은 기호와 가정을 먼저 소개하고, 유도 과정과 실제 사례를 연결합니다.

## 구성

| 장 | 주제 |
| --- | --- |
| 01-1 · 01-2 | 강화학습의 응용과 모방학습 |
| 02-1 · 02-2 | MDP와 정책경사 |
| 03-1 · 03-2 | Actor–Critic, GAE, PPO |
| 04-1 | Q-learning, DQN, Rainbow |
| 05-1 · 05-2 | DDPG, TD3, SAC와 벤치마크 |
| 06 | 오프라인 강화학습 |
| 07-1 · 07-2 | 환경 모델, MPC, Dreamer, TD-MPC |
| 09-1 · 09-2 | AlphaGo·MCTS와 보상학습 |
| 10-1 · 10-2 | RLHF·DPO와 skill discovery |
| 12-1 · 12-2 | 계층적 RL, skill 연결과 계획 |
| 13-1 · 13-2 | Sim-to-real, 로봇 조작과 보행 |
| 14-1 | 휴머노이드 보행, 모션 추종, 전신 조작 |
| 14-2 | Decision Transformer, 영상 계획과 World Action Models |
| 15-1 | 시각 표현, CURL, RAD와 SADA |
| 15-2 | 범용 모델의 로봇 제어, 능동 관측과 시스템 평가 |

[과제 1](https://gohyunsu.github.io/deep-reinforcement-learning/assignments/hw1.html)은 BC와 DAgger, [과제 2](https://gohyunsu.github.io/deep-reinforcement-learning/assignments/hw2.html)는 정책경사와 PPO, [과제 3](https://gohyunsu.github.io/deep-reinforcement-learning/assignments/hw3.html)은 DQN을 다룹니다. [과제 4](https://gohyunsu.github.io/deep-reinforcement-learning/assignments/hw4.html)는 SAC, [과제 5](https://gohyunsu.github.io/deep-reinforcement-learning/assignments/hw5.html)는 CQL, [과제 6](https://gohyunsu.github.io/deep-reinforcement-learning/assignments/hw6.html)는 dynamics model과 MPC, [과제 7](https://gohyunsu.github.io/deep-reinforcement-learning/assignments/hw7.html)은 사람의 선호로 보상을 학습하는 RLHF를 다룹니다. 각 페이지는 구현할 함수와 데이터 흐름, 실험 질문을 함께 다루며 관련 슬라이드에서도 연결됩니다.

## 시험 대비

[시험 범위와 핵심 정리](https://gohyunsu.github.io/deep-reinforcement-learning/review/)에서 주요 유도와 모델 비교, 과제별로 직접 작성할 코드를 한 번에 확인할 수 있습니다.

- [중간고사 연습](https://gohyunsu.github.io/deep-reinforcement-learning/midterm/)은 Model-based RL 이전 강의와 HW1–3을 다룹니다. 3세트에 각 58문항(T/F 25, 객관식 4, 단답형 29)이 있습니다. [주요 모델 비교](https://gohyunsu.github.io/deep-reinforcement-learning/midterm/models.html)에서 학습 자료, 업데이트, 강점과 한계를 확인할 수 있습니다.
- [기말고사 연습](https://gohyunsu.github.io/deep-reinforcement-learning/final/)은 Model-based RL 이후 강의와 HW4–7을 다룹니다. 2세트에 각 60문항(T/F 20, 객관식 10, 단답형 30)이 있으며 영어 문제와 한국어 해설을 제공합니다.

두 연습 페이지에서 선택형은 바로 채점하고, 단답형은 예시 답안을 펼칠 수 있습니다. 해설과 관련 강의·과제 링크가 함께 나오며, 진도는 현재 브라우저에 저장됩니다.

## 프로젝트 구조

- content/: 슬라이드별 본문, 장 목록, 과제 가이드, 중간·기말고사 문항과 모델 비교 자료
- docs/: 정적 사이트와 개별 슬라이드 이미지
- tools/build.mjs: 사이트 생성
- tools/check.mjs: 이미지·페이지·내부 링크와 시험 문항 수·범위 검증

GitHub Actions는 사이트를 생성해 GitHub Pages에 게시합니다. 로컬에서 사이트를 생성할 때는 Node.js 24 이상에서 `npm install`과 `npm run build`를 실행합니다.
