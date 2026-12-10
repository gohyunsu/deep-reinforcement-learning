import fs from 'node:fs';
import path from 'node:path';
import { marked } from 'marked';
import { sets as midtermSets } from '../content/midterm/questions.mjs';
import { sets as finalSets } from '../content/final/questions.mjs';
import { groups } from '../content/midterm/models.mjs';

const root = path.resolve(import.meta.dirname, '..');
const docs = path.join(root, 'docs');
const title = 'Deep Reinforcement Learning';
const manifest = JSON.parse(fs.readFileSync(path.join(root, 'content/manifest.json'), 'utf8'));
const assignments = JSON.parse(fs.readFileSync(path.join(root, 'content/assignments.json'), 'utf8'));
const figures = {
  '02-1:25': ['mdp-loop.svg', '정책의 행동과 환경의 전이가 만드는 MDP의 한 단계'],
  '03-2:18': ['ppo-clip.svg', 'Advantage 부호에 따라 달라지는 PPO clipping'],
  '06:08': ['offline-support.svg', '기록된 행동 범위 밖의 가치 추정은 검증되지 않는다']
};
const escapeHtml = value => String(value).replace(/[&<>"']/g, char => ({
  '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'
})[char]);

function parseLecture(meta) {
  const source = fs.readFileSync(path.join(root, 'content', meta.id + '.md'), 'utf8').replaceAll('\r\n', '\n');
  const heading = source.match(/^# (.+)$/m);
  const matches = [...source.matchAll(/^## 슬라이드 (\d{2}) · (.+)$/gm)];
  if (!heading || matches.length !== meta.pages) throw new Error(meta.id + ': slide count or heading mismatch');
  const slides = matches.map((match, index) => ({
    number: match[1],
    title: match[2].trim(),
    markdown: source.slice(match.index + match[0].length, matches[index + 1]?.index ?? source.length).trim()
  }));
  slides.forEach((slide, index) => {
    if (Number(slide.number) !== index + 1 || slide.markdown.length < 10)
      throw new Error(meta.id + ': empty or misnumbered slide ' + slide.number);
    const image = path.join(docs, 'assets/slides', meta.id, slide.number + '.webp');
    if (!fs.existsSync(image)) throw new Error('Missing image: ' + image);
  });
  return {
    ...meta,
    chapterTitle: heading[1].replace(/^[\d-]+\.\s*/, ''),
    intro: source.slice(heading.index + heading[0].length, matches[0].index).trim(),
    slides
  };
}
const chapters = manifest.map(parseLecture);
const refs = new Set(chapters.flatMap(chapter => chapter.slides.map(slide => chapter.id + ':' + slide.number)));
for (const assignment of assignments) {
  if (!fs.existsSync(path.join(root, 'content/assignments', assignment.file)))
    throw new Error('Missing assignment: ' + assignment.id);
  for (const ref of assignment.slides) if (!refs.has(ref)) throw new Error('Unknown assignment reference: ' + ref);
}

function withMath(markdown) {
  const tokens = [];
  let prepared = markdown.replace(/\$\$\s*([\s\S]*?)\s*\$\$/g, (_, formula) => {
    const index = tokens.push({display: true, formula}) - 1;
    return '\n\n@@MATHBLOCK' + index + '@@\n\n';
  });
  prepared = prepared.replace(/(?<!\\)\$((?:\\\$|[^$\n])+?)\$/g, (_, formula) => {
    const index = tokens.push({display: false, formula}) - 1;
    return '@@MATHINLINE' + index + '@@';
  });
  let html = marked.parse(prepared, {gfm: true, breaks: false});
  html = html.replace(/<p>@@MATHBLOCK(\d+)@@<\/p>/g, (_, index) =>
    '<div class="equation">\\[' + escapeHtml(tokens[Number(index)].formula) + '\\]</div>');
  html = html.replace(/@@MATHINLINE(\d+)@@/g, (_, index) =>
    '<span class="math-inline">\\(' + escapeHtml(tokens[Number(index)].formula) + '\\)</span>');
  html = html.replace(/<table>[\s\S]*?<\/table>/g, table => '<div class="table-scroll">' + table + '</div>');
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  if (/@@MATH(?:BLOCK|INLINE)\d+@@/.test(html)) throw new Error('Unreplaced math token');
  return html;
}
function inlineMath(markdown) {
  return withMath(markdown).trim().replace(/^<p>/, '').replace(/<\/p>$/, '');
}

function chapterCards(prefix) {
  return chapters.map(chapter =>
    '<a class="overview-card card-' + chapter.color + '" href="' + prefix + 'lecture/' + chapter.id + '.html">' +
    '<div class="overview-card-top"><span>' + chapter.id + '</span><span>' + chapter.pages + '개 슬라이드</span></div>' +
    '<h3>' + escapeHtml(chapter.title) + '</h3><p>' + escapeHtml(chapter.short) + '</p>' +
    '<div class="card-arrow">학습하기 <span>↗</span></div></a>').join('');
}
function chapterNav(current) {
  return chapters.map(chapter =>
    '<a class="chapter-link ' + (chapter.id === current ? 'is-current' : '') + '" href="../lecture/' + chapter.id + '.html">' +
    '<span class="chapter-num">' + chapter.id + '</span><span><strong>' + escapeHtml(chapter.title) + '</strong>' +
    '<small>' + escapeHtml(chapter.short) + '</small></span><span class="chapter-count">' + chapter.pages + '</span></a>').join('');
}
function assignmentNav(current) {
  return assignments.map(assignment =>
    '<a class="chapter-link ' + (assignment.id === current ? 'is-current' : '') + '" href="../assignments/' + assignment.id + '.html">' +
    '<span class="chapter-num">' + assignment.id.toUpperCase() + '</span><span><strong>' + escapeHtml(assignment.title) +
    '</strong><small>' + escapeHtml(assignment.short) + '</small></span></a>').join('');
}
function shell(pageTitle, body, prefix) {
  return '<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
    '<meta name="description" content="Deep Reinforcement Learning — 슬라이드별 한국어 학습 가이드">' +
    '<title>' + escapeHtml(pageTitle) + ' · ' + title + '</title>' +
    '<link rel="stylesheet" href="' + prefix + 'assets/site.css?v=2">' +
    '<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script></head>' +
    '<body data-prefix="' + prefix + '"><div class="reading-progress" aria-hidden="true"></div>' +
    '<header class="site-header"><a class="brand" href="' + prefix + 'index.html"><span class="brand-mark">π</span>' +
    '<span class="brand-title">' + title + '</span></a>' +
    '<button type="button" class="search-trigger" data-search-trigger aria-label="전체 검색 열기"><span>⌕</span> 검색 <kbd>/</kbd></button></header>' +
    body +
    '<dialog id="slide-dialog" class="slide-dialog"><button type="button" class="dialog-close" data-dialog-close aria-label="이미지 닫기">×</button><img alt="확대한 슬라이드"><p></p></dialog>' +
    '<dialog id="search-dialog" class="search-dialog"><div class="search-panel"><div class="search-input-row"><span>⌕</span>' +
    '<input type="search" id="search-input" placeholder="개념, 사례, 수식 검색" aria-label="전체 내용 검색">' +
    '<button type="button" data-search-close aria-label="검색 닫기">×</button></div>' +
    '<div id="search-results" class="search-results"></div><p class="search-hint">슬라이드 제목과 설명을 함께 검색합니다. Esc로 닫기</p></div></dialog>' +
    '<script src="' + prefix + 'assets/search-index.js"></script><script src="' + prefix + 'assets/site.js"></script></body></html>';
}
function sidebar(current, slideList = '') {
  return '<aside class="sidebar"><a class="sidebar-home" href="../index.html">← 전체 목차</a>' +
    (slideList ? '<div class="sidebar-label sidebar-label-slides">이 장의 슬라이드</div><nav aria-label="슬라이드 목차" class="slide-nav">' + slideList + '</nav>' : '') +
    '<div class="sidebar-label">강의</div><nav aria-label="강의 목록" class="chapter-nav">' + chapterNav(current) + '</nav>' +
    '<div class="sidebar-label">과제</div><nav aria-label="과제 목록" class="chapter-nav">' + assignmentNav(current) + '</nav>' +
    '</aside>';
}
function writeIndex() {
  const assignmentCards = assignments.map(assignment =>
    '<a class="overview-card card-teal" href="assignments/' + assignment.id + '.html">' +
    '<div class="overview-card-top"><span>' + assignment.id.toUpperCase() + '</span><span>과제 가이드</span></div>' +
    '<h3>' + escapeHtml(assignment.title) + '</h3><p>' + escapeHtml(assignment.short) + '</p>' +
    '<div class="card-arrow">과제 살펴보기 <span>↗</span></div></a>').join('');
  const body = '<main class="home-main"><section class="home-hero"><div class="eyebrow">' + title + '</div>' +
    '<h1>상태와 행동에서<br><em>정책 학습의 직관</em>까지</h1>' +
    '<p>지금 고른 행동이 다음에 마주할 상황을 바꾼다면, 무엇을 기준으로 선택해야 할까? 이 질문에서 출발해 정책을 학습하고, 배운 정책으로 게임과 로봇 제어 문제를 푸는 과정을 따라간다.</p>' +
    '<div class="hero-actions"><a class="primary-button" href="lecture/01-1.html">처음부터 읽기 <span>→</span></a>' +
    '<a href="#lectures">강의 목차</a><a href="#exam-practice">시험 대비</a><a href="#assignments">과제</a></div>' +
    '<figure class="hero-formula">\\[\\pi^*\\in\\arg\\max_\\pi\\;\\mathbb E_\\pi[G_0]\\]' +
    '<figcaption>' + inlineMath('정책 $\\pi$를 실행해 얻는 [반환 $G_0$](lecture/02-1.html#s16)의 평균을 가장 크게 하는 정책이 $\\pi^*$다.') +
    '</figcaption></figure></section>' +
    '<section id="lectures" class="learning-path"><h2>강의 목차</h2>' +
    '<div class="path-line"><span>순차 결정</span><b>→</b><span>모방학습</span><b>→</b><span>정책경사</span><b>→</b><span>가치학습</span><b>→</b><span>Model-based RL</span><b>→</b><span>보상학습</span><b>→</b><span>Skill·HRL</span><b>→</b><span>Sim-to-real</span></div>' +
    '<div class="overview-grid">' + chapterCards('') + '</div></section>' +
    '<section id="exam-practice" class="learning-path midterm-home"><h2>시험 대비</h2>' +
    '<p class="midterm-home-intro">범위별 연습 문제를 풀고, 답과 해설에서 관련 강의와 과제로 돌아갈 수 있다.</p>' +
    '<div class="overview-grid">' +
    '<a class="overview-card card-blue" href="midterm/index.html"><div class="overview-card-top"><span>3 SETS</span><span>174문항</span></div><h3>중간고사 연습</h3><p>Model-based RL 이전 강의와 HW1–3</p><div class="card-arrow">연습 시작 <span>↗</span></div></a>' +
    '<a class="overview-card card-blue" href="final/index.html"><div class="overview-card-top"><span>FINAL PRACTICE</span><span>' + finalSets.reduce((total, set) => total + set.tf.length + set.mc.length + set.short.length, 0) + '문항</span></div><h3>기말고사 연습</h3><p>Model-based RL부터 범용 모델의 로봇 제어까지 · HW4–7</p><div class="card-arrow">연습 시작 <span>↗</span></div></a>' +
    '<a class="overview-card card-teal" href="midterm/models.html"><div class="overview-card-top"><span>MODEL MAP</span><span>4개 계열</span></div><h3>주요 모델 비교</h3><p>학습 데이터, 업데이트 방식, 강점과 한계를 한눈에 정리</p><div class="card-arrow">비교표 보기 <span>↗</span></div></a>' +
    '</div></section>' +
    '<section id="assignments" class="learning-path"><h2>과제 가이드</h2>' +
    '<div class="overview-grid">' + assignmentCards + '</div></section>' +
    '<section class="home-note"><h2>읽는 방법</h2><p>각 슬라이드 이미지 옆에 기본 설명이 바로 보인다. 추가 의문과 예외는 필요한 곳에서만 펼쳐 읽을 수 있다. 이미지를 눌러 수식과 그림을 확대하고, 관련 과제는 슬라이드 하단에서 이어서 볼 수 있다.</p></section>' +
    '<footer class="site-footer">' + title + '</footer></main>';
  fs.writeFileSync(path.join(docs, 'index.html'), shell('전체 목차', body, ''));
}
function writeLecture(chapter, index) {
  const slideList = chapter.slides.map(slide =>
    '<a href="#s' + slide.number + '" data-slide-link="' + slide.number + '"><span>' + slide.number + '</span>' +
    inlineMath(slide.title) + '</a>').join('');
  const sections = chapter.slides.map(slide => {
    const image = '../assets/slides/' + chapter.id + '/' + slide.number + '.webp';
    const figure = figures[chapter.id + ':' + slide.number];
    const figureHtml = figure ? '<figure class="concept-figure"><img src="../assets/figures/' + figure[0] +
      '" alt="' + escapeHtml(figure[1]) + '" loading="lazy"><figcaption>' + escapeHtml(figure[1]) + '</figcaption></figure>' : '';
    const related = assignments.filter(assignment => assignment.slides.includes(chapter.id + ':' + slide.number));
    const footer = related.length ? '<div class="slide-assignment"><span>이 개념을 적용하는 과제</span>' +
      related.map(assignment => '<a href="../assignments/' + assignment.id + '.html">' +
        escapeHtml(assignment.title) + ' ↗</a>').join('') + '</div>' : '';
    return '<section class="slide" id="s' + slide.number + '" data-slide="' + slide.number + '">' +
      '<div class="slide-heading"><span class="slide-index">' + chapter.id + ' / ' + slide.number + '</span>' +
      '<h2>' + inlineMath(slide.title) + '</h2></div><div class="slide-grid">' +
      '<figure class="slide-figure"><button type="button" class="slide-image-button" data-zoom-src="' + image +
      '" data-zoom-label="' + escapeHtml(chapter.id + '장 슬라이드 ' + slide.number + ': ' + slide.title) +
      '" aria-label="슬라이드 ' + slide.number + ' 이미지 확대"><img src="' + image + '" alt="' +
      escapeHtml(chapter.id + '장 슬라이드 ' + slide.number + ': ' + slide.title) +
      '" width="1600" height="900" loading="lazy" decoding="async"><span class="zoom-hint">확대해서 보기 ↗</span></button></figure>' +
      '<div class="explanation">' + withMath(slide.markdown) + figureHtml + '</div></div>' + footer + '</section>';
  }).join('');
  const previous = chapters[index - 1], next = chapters[index + 1];
  const pager = '<nav class="chapter-pager" aria-label="이전·다음 장">' +
    (previous ? '<a href="' + previous.id + '.html"><small>이전 장</small><strong>← ' + escapeHtml(previous.title) + '</strong></a>' : '<span></span>') +
    (next ? '<a href="' + next.id + '.html"><small>다음 장</small><strong>' + escapeHtml(next.title) + ' →</strong></a>' : '<span></span>') + '</nav>';
  const body = '<div class="layout">' + sidebar(chapter.id, slideList) + '<main class="lecture-main">' +
    '<section class="lecture-hero"><div class="eyebrow">' + chapter.id + '장 · ' + chapter.pages + '개 슬라이드</div>' +
    '<h1>' + escapeHtml(chapter.title) + '</h1><div class="lecture-intro">' + withMath(chapter.intro) + '</div>' +
    '<div class="lecture-start"><a href="#s01">첫 슬라이드로 내려가기 ↓</a><span>' + (index + 1) +
    ' / ' + chapters.length + '</span></div></section>' + sections + pager +
    '<footer class="site-footer">' + title + '</footer></main></div>';
  fs.writeFileSync(path.join(docs, 'lecture', chapter.id + '.html'), shell(chapter.title, body, '../'));
}
function writeAssignment(assignment) {
  const source = fs.readFileSync(path.join(root, 'content/assignments', assignment.file), 'utf8');
  const content = source.replace(/^# .+\r?\n/, '').trim();
  const sections = [];
  const article = withMath(content).replace(/<h2>([\s\S]*?)<\/h2>/g, (_, heading) => {
    const id = 'part-' + (sections.length + 1);
    sections.push('<a href="#' + id + '">' + heading + '</a>');
    return '<h2 id="' + id + '">' + heading + '</h2>';
  });
  const related = assignment.slides.map(ref => {
    const [id, number] = ref.split(':');
    const chapter = chapters.find(item => item.id === id);
    const slide = chapter.slides[Number(number) - 1];
    return '<a href="../lecture/' + id + '.html#s' + number + '">' + id + ' / ' + number +
      ' · ' + escapeHtml(slide.title) + ' ↗</a>';
  }).join('');
  const body = '<div class="layout">' + sidebar(assignment.id) + '<main class="lecture-main">' +
    '<section class="lecture-hero assignment-hero"><h1>' + escapeHtml(assignment.title) + '</h1>' +
    '<nav class="reading-links" aria-label="과제 목차">' + sections.join('') +
    '<a href="#related-slides">연결되는 슬라이드</a></nav></section>' +
    '<article class="assignment-content explanation">' + article +
    '</article><nav id="related-slides" class="assignment-related"><h2>연결되는 슬라이드</h2><div>' + related +
    '</div></nav><footer class="site-footer">' + title + '</footer></main></div>';
  fs.writeFileSync(path.join(docs, 'assignments', assignment.id + '.html'), shell(assignment.title, body, '../'));
}

const topicNames = {
  '01-1':'강화학습의 문제', '01-2':'모방학습', '02-1':'MDP 기초',
  '02-2':'정책경사', '03-1':'Actor–Critic', '03-2':'GAE·PPO',
  '04-1':'Q-learning·DQN', '05-1':'연속 행동 RL',
  '05-2':'벤치마크', '06':'Offline RL', '07-1':'Model-based RL', '07-2':'Dreamer · TD-MPC',
  '09-1':'AlphaGo · MCTS', '09-2':'보상학습', '10-1':'RLHF · DPO', '10-2':'Skill Discovery',
  '12-1':'계층적 RL I', '12-2':'계층적 RL II', '13-1':'Sim-to-Real I', '13-2':'Sim-to-Real II',
  '14-1':'휴머노이드 제어', '14-2':'강화학습을 위한 생성 모델',
  '15-1':'시각 표현 학습', '15-2':'범용 모델과 로봇 제어'
};
function refHtml(slide, homework) {
  const [id, number] = slide.split(':');
  return '<a href="../lecture/' + id + '.html#s' + number.padStart(2, '0') + '">' +
    id + ' / ' + number.padStart(2, '0') + ' ↗</a>' +
    (homework ? '<a href="../assignments/' + homework + '.html">' + homework.toUpperCase() + ' ↗</a>' : '');
}
function midtermNav(current) {
  return '<nav class="midterm-nav" aria-label="중간고사 학습 메뉴">' +
    '<a href="../index.html">← 전체 목차</a>' +
    '<a class="' + (current === 'practice' ? 'is-current' : '') + '" href="index.html">문제 풀기</a>' +
    '<a class="' + (current === 'models' ? 'is-current' : '') + '" href="models.html">주요 모델 비교</a></nav>';
}
function renderQuestion(question, setId, index, number, english) {
  const lang = english ? ' lang="en"' : '';
  const id = setId + '-' + question.type + '-' + String(index + 1).padStart(2, '0');
  const progressId = question.revision ? id + '-' + question.revision : id;
  const topic = topicNames[question.slide.split(':')[0]];
  const meta = '<div class="question-meta"><span>' + String(number).padStart(2, '0') + '</span>' +
    '<span>' + escapeHtml(topic) + '</span>' +
    (question.homework ? '<span>' + question.homework.toUpperCase() + '</span>' : '') +
    (question.skill ? '<span>' + (question.skill === 'code' ? '손코딩' : '수식 유도') + '</span>' : '') + '</div>';
  const choices = question.type === 'short'
    ? '<button type="button" class="reveal-button" data-reveal>답 확인하기</button>'
    : '<div class="answer-options"' + lang + '>' + (question.type === 'tf'
      ? (english ? ['True', 'False'] : ['참 (T)', '거짓 (F)']) : question.choices)
      .map((choice, n) => '<button type="button" data-choice="' + n + '">' +
        (question.type === 'mc' ? '<span class="option-letter">' + String.fromCharCode(65 + n) + '</span>' : '') +
        inlineMath(choice) + '</button>').join('') + '</div>';
  const answerHtml = question.type === 'short'
    ? '<strong>예시 답안</strong><div' + lang + '>' + withMath(question.answer) + '</div>'
    : '<strong data-result></strong>';
  const feedback = '<div class="question-feedback" data-feedback tabindex="-1" hidden></div>' +
    '<template data-feedback-template>' + answerHtml +
    '<p>' + inlineMath(question.explanation) + '</p></template>';
  const answer = question.type === 'tf' ? (question.answer ? 0 : 1) : question.answer;
  return '<article class="question-card" id="' + id + '" data-question-id="' + progressId +
    '" data-type="' + question.type + (question.type === 'short' ? '' : '" data-answer="' + answer) + '" data-slide="' + question.slide +
    '" data-homework="' + (question.homework || '') + '">' + meta +
    '<h3' + lang + '>' + inlineMath(question.prompt) + '</h3>' + choices + feedback +
    '<div class="question-ref"><span>다시 읽기</span>' + refHtml(question.slide, question.homework) +
    '</div></article>';
}
function writePractice(exam, sets) {
  const english = exam === 'final';
  const titleText = english ? '기말고사 연습' : '중간고사 연습';
  const parts = [
    ['tf', 'T/F', '참 또는 거짓을 고르면 바로 채점한다.'],
    ['mc', '객관식', '가장 적절한 답을 하나 고른다.'],
    ['short', '단답형', '종이에 먼저 답을 써 본 뒤 예시 답안과 비교한다.']
  ];
  const setHtml = sets.map((set, setIndex) => {
    const total = parts.reduce((count, [type]) => count + set[type].length, 0);
    const objectiveTotal = set.tf.length + set.mc.length;
    let number = 0;
    return '<div class="practice-set" data-set="' + set.id + '"' + (setIndex ? ' hidden inert' : '') + '>' +
      '<div class="set-heading"><h2>' + escapeHtml(set.title) + '</h2>' +
      '<button type="button" class="reset-button" data-reset="' + set.id + '">이 세트 다시 풀기</button></div>' +
      '<div class="set-progress"><div class="progress-copy"><strong data-progress-label>0 / ' + total + ' 확인</strong>' +
      '<span data-score-label>T/F·객관식 정답 0 / ' + objectiveTotal + '</span></div>' +
      '<div class="progress-track"><span data-progress-bar></span></div></div>' +
      '<nav class="type-jump" aria-label="문항 유형">' + parts.map(([type, label]) =>
        '<a href="#' + set.id + '-' + type + '">' + label + ' ' + set[type].length + '</a>').join('') + '</nav>' +
      parts.map(([type, label, intro]) =>
        '<section class="question-group" id="' + set.id + '-' + type + '"><div class="group-heading"><h2>' + label +
        ' <span>' + set[type].length + '문항</span></h2><p>' + intro + '</p></div>' +
        set[type].map((question, index) => renderQuestion(question, set.id, index, ++number, english)).join('') +
        '</section>').join('') + '</div>';
  }).join('');
  const navigation = english
    ? '<nav class="midterm-nav" aria-label="시험 대비 메뉴"><a href="../index.html">← 전체 목차</a>' +
      '<a href="../midterm/index.html">중간고사 연습</a><a class="is-current" href="index.html" aria-current="page">기말고사 연습</a></nav>'
    : midtermNav('practice');
  const intro = english
    ? 'Model-based RL부터 범용 모델의 로봇 제어까지의 강의와 HW4–7을 연습한다. 문제는 영어로, 해설은 한국어로 제공한다.'
    : 'Model-based RL 이전 강의와 HW1–3을 다룬다. 개념 확인부터 수식과 코드까지 세 세트로 연습한다.';
  const notices = english
    ? '<details class="exam-notice"><summary>12월 12일 기말고사 안내</summary>' +
      '<p><strong>12월 12일(토) 10:05–12:00 · 302-209</strong></p>' +
      '<p>10:05 전에 입실하고, 필기구를 가져와 옆자리를 비워 앉는다. 시험 시작 전에 휴대전화와 스마트워치 등 전자기기의 전원을 끄고 가방에 넣는다. Closed book으로 진행하며 전자기기, AI, 책, 추가 용지는 사용할 수 없다.</p></details>'
    : '<div class="midterm-hero-link"><a href="models.html">주요 모델 비교표 보기 →</a></div>';
  const body = '<main class="midterm-main" data-exam="' + exam + '">' + navigation +
    '<section class="midterm-hero"><h1>' + titleText + '</h1><p>' + intro + '</p>' +
    '<div class="coverage-strip"><span>세트별 T/F ' + sets[0].tf.length + ' · 객관식 ' + sets[0].mc.length +
    ' · 단답형 ' + sets[0].short.length + '</span><span>총 ' + sets.length + '세트</span>' +
    (english ? '<span>수식 유도와 과제 TODO 포함</span>' : '') + '</div>' + notices + '</section>' +
    '<div class="set-tabs" role="tablist" aria-label="연습 세트">' +
    sets.map((set, index) => '<button type="button" role="tab" data-set-button="' + set.id +
      '" aria-selected="' + (index === 0) + '">' + escapeHtml(set.title) + '</button>').join('') +
    '</div><div id="practice-sets">' + setHtml + '</div>' +
    '<footer class="site-footer">' + title + '</footer></main>';
  fs.writeFileSync(path.join(docs, exam + '/index.html'),
    shell(titleText, body, '../').replace('</body>',
      '<script defer src="../assets/midterm.js?v=2"></script></body>'));
}
function writeMidtermModels() {
  const tableHtml = groups.map((group, index) => '<section class="model-group" id="group-' + (index + 1) + '">' +
    '<div class="section-kicker">0' + (index + 1) + ' / 04</div><h2>' + escapeHtml(group.title) + '</h2>' +
    '<p>' + escapeHtml(group.intro) + '</p><div class="model-table-scroll"><table class="model-table">' +
    '<thead><tr><th scope="col">모델·추정량</th><th scope="col">학습 자료</th><th scope="col">핵심 업데이트</th>' +
    '<th scope="col">강점</th><th scope="col">주의할 점</th><th scope="col">연결</th></tr></thead><tbody>' +
    group.rows.map(row => '<tr><th scope="row">' + escapeHtml(row[0]) + '</th>' +
      row.slice(1, 5).map(cell => '<td>' + inlineMath(cell) + '</td>').join('') +
      '<td class="model-links">' + refHtml(row[5], row[6]) + '</td></tr>').join('') +
    '</tbody></table></div></section>').join('');
  const body = '<main class="midterm-main">' + midtermNav('models') +
    '<section class="midterm-hero"><div class="eyebrow">MODEL COMPARISON</div><h1>주요 모델 비교</h1>' +
    '<div class="midterm-notation">' + withMath('각 방법이 어떤 자료를 모으고, 어느 값을 바꾸는지 비교한다. ' +
    '$s$는 상태, $a$는 행동, $r$은 보상, $d$는 실제 종료 표시, $\\gamma$는 할인율이다. ' +
    '$\\pi$는 정책이고 $Q$와 $V$는 각각 행동가치와 상태가치다. ' +
    '$\\widehat A_t$는 advantage 추정치, $\\delta$는 TD 잔차다. ' +
    'PPO의 $\\rho_t$는 수집 정책 대비 새 정책의 행동 확률비이며, $\\bar\\rho_t$는 이를 clip한 값이다.') + '</div>' +
    '<div class="coverage-strip"><span>Model-based RL 이전 범위</span><span>HW1–3 연결</span>' +
    '<span>4계열 · ' + groups.reduce((sum, group) => sum + group.rows.length, 0) + '개 항목</span></div>' +
    '<div class="midterm-hero-link"><a href="index.html">연습 문제로 돌아가기 →</a></div></section>' +
    '<nav class="type-jump" aria-label="모델 계열">' +
    groups.map((group, index) => '<a href="#group-' + (index + 1) + '">' + escapeHtml(group.title) + '</a>').join('') +
    '</nav>' + tableHtml +
    '<section class="model-reading"><h2>같은 자료라도 갱신은 어떻게 달라질까?</h2><ol>' +
    '<li>' + inlineMath('**DQN과 Double DQN.** 다음 상태에서 온라인 Q가 [7, 6], target Q가 [4, 5]라면 DQN은 5를, Double DQN은 온라인 망이 고른 첫 행동의 값 4를 쓴다. 둘 다 target 망을 유지하지만 선택을 맡는 망이 다르다.') + '</li>' +
    '<li>' + inlineMath('**GAE와 PPO.** 미래 TD 잔차를 얼마나 더할지는 GAE의 $\\lambda$가 정한다. 이미 계산한 $\\widehat A_t$를 가지고 행동 확률을 얼마나 더 밀어 줄지는 PPO의 clipping이 정한다.') + '</li>' +
    '<li>' + inlineMath('**TD3+BC, CQL, IQL.** 고정 자료에서 로봇의 오른쪽 회전을 관측하지 못했다면 TD3+BC는 actor를 기록된 동작 쪽으로 당기고, CQL은 과도한 회전 Q에 벌점을 준다. IQL은 기록된 행동의 Q로 다음 상태가치를 추정한다.') + '</li>' +
    '</ol></section><footer class="site-footer">' + title + '</footer></main>';
  fs.writeFileSync(path.join(docs, 'midterm/models.html'), shell('주요 모델 비교', body, '../'));
}

fs.mkdirSync(path.join(docs, 'lecture'), {recursive: true});
fs.mkdirSync(path.join(docs, 'assignments'), {recursive: true});
fs.mkdirSync(path.join(docs, 'midterm'), {recursive: true});
fs.mkdirSync(path.join(docs, 'final'), {recursive: true});
fs.mkdirSync(path.join(docs, 'assets'), {recursive: true});
writeIndex();
chapters.forEach(writeLecture);
assignments.forEach(writeAssignment);
writePractice('midterm', midtermSets);
writePractice('final', finalSets);
writeMidtermModels();
const search = chapters.flatMap(chapter => chapter.slides.map(slide => ({
  chapter: chapter.id, chapterTitle: chapter.title, slide: slide.number, title: slide.title,
  text: slide.markdown.replace(/<[^>]+>|\$\$?/g, ' ').replace(/[*_#|\\]/g, ' ').replace(/\s+/g, ' ')
})));
fs.writeFileSync(path.join(docs, 'assets/search-index.js'), 'window.GUIDE_SEARCH=' + JSON.stringify(search) + ';\n');
console.log('Built ' + chapters.length + ' chapters, ' + search.length + ' slides, ' + assignments.length +
  ' assignments, ' + midtermSets.length + ' midterm sets, ' + finalSets.length + ' final sets.');
