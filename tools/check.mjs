import fs from 'node:fs';
import path from 'node:path';
import { sets as midtermSets } from '../content/midterm/questions.mjs';
import { sets as finalSets } from '../content/final/questions.mjs';
import { groups } from '../content/midterm/models.mjs';

const root = path.resolve(import.meta.dirname, '..');
const docs = path.join(root, 'docs');
const manifest = JSON.parse(fs.readFileSync(path.join(root, 'content/manifest.json'), 'utf8'));
const assignments = JSON.parse(fs.readFileSync(path.join(root, 'content/assignments.json'), 'utf8'));
const fail = message => { throw new Error(message); };
const files = [];
function walk(folder) {
  for (const entry of fs.readdirSync(folder, {withFileTypes: true})) {
    const full = path.join(folder, entry.name);
    if (entry.isDirectory()) walk(full);
    else files.push(full);
  }
}
walk(docs);
const allowed = new Set(['.html', '.css', '.js', '.svg', '.webp', '']);
for (const file of files) {
  const ext = path.extname(file).toLowerCase();
  if (!allowed.has(ext)) fail('Unexpected public file: ' + file);
}
const htmlFiles = files.filter(file => file.endsWith('.html'));
if (htmlFiles.length !== manifest.length + assignments.length + 5)
  fail('Unexpected HTML page count: ' + htmlFiles.length);
let slides = 0;
for (const chapter of manifest) {
  const file = path.join(docs, 'lecture', chapter.id + '.html');
  const html = fs.readFileSync(file, 'utf8');
  const count = [...html.matchAll(/<section class="slide" id="s\d{2}"/g)].length;
  if (count !== chapter.pages) fail(chapter.id + ': expected ' + chapter.pages + ' slides, found ' + count);
  for (let number = 1; number <= chapter.pages; number++) {
    const pad = String(number).padStart(2, '0');
    const image = path.join(docs, 'assets/slides', chapter.id, pad + '.webp');
    if (!fs.existsSync(image) || fs.statSync(image).size < 1000) fail('Missing/empty slide image: ' + image);
    if (!html.includes('id="s' + pad + '"')) fail('Missing slide anchor: ' + chapter.id + ':' + pad);
  }
  slides += count;
}
for (const assignment of assignments) {
  const page = path.join(docs, 'assignments', assignment.id + '.html');
  if (!fs.existsSync(page)) fail('Missing assignment page: ' + assignment.id);
  const pageHtml = fs.readFileSync(page, 'utf8');
  const questionCoverage = {
    hw1: ['환경 튜토리얼의 세 질문', 'Ant-v4', '네 가지 이상의 값', 'BC와 DAgger 비교'],
    hw2: ['CartPole의 네 질문', 'HalfCheetah-v4', 'HumanoidStandup-v5', 'Reacher-v4'],
    hw3: ['먼저 확인하는 DQN T/F', 'Toy 실험의 두 질문', 'Asterix-v5', '0.001', '0.05']
  };
  for (const term of questionCoverage[assignment.id] || []) {
    if (!pageHtml.includes(term)) fail('Missing assignment question coverage: ' + assignment.id + ' / ' + term);
  }
  for (const ref of assignment.slides) {
    const [id, number] = ref.split(':');
    const chapterPage = fs.readFileSync(path.join(docs, 'lecture', id + '.html'), 'utf8');
    if (!chapterPage.includes('href="../assignments/' + assignment.id + '.html"'))
      fail('Missing assignment backlink: ' + ref);
    if (!fs.readFileSync(page, 'utf8').includes('href="../lecture/' + id + '.html#s' + number + '"'))
      fail('Missing assignment slide link: ' + ref);
  }
}
function checkExam(name, sets, counts, scope, homeworkIds) {
  const chapters = manifest.filter(scope);
  const sectionTypes = ['tf', 'mc', 'short'];
  for (const set of sets) {
    const covered = new Set();
    const seenHomework = new Set();
    const codeHomework = new Set();
    let derivations = 0;
    for (const [index, type] of sectionTypes.entries()) {
      if (set[type].length !== counts[index]) fail('Wrong exam format: ' + name + '/' + set.id);
      for (const question of set[type]) {
        const [chapterId, number] = question.slide.split(':');
        const chapter = manifest.find(item => item.id === chapterId);
        if (!chapter || !/^\d{2}$/.test(number) || Number(number) < 1 || Number(number) > chapter.pages)
          fail('Invalid slide: ' + question.slide);
        const assignment = assignments.find(item => item.id === question.homework);
        if (question.homework && (!assignment || !homeworkIds.includes(assignment.id)))
          fail('Assignment outside exam scope: ' + question.homework);
        if (!scope(chapter) && !assignment?.slides.some(ref => ref.startsWith(chapterId + ':')))
          fail('Question outside exam scope: ' + question.slide);
        if (scope(chapter)) covered.add(chapterId);
        if (assignment) seenHomework.add(assignment.id);
        if (!question.prompt || !question.explanation) fail('Missing prompt/explanation in ' + set.id);
        if (type === 'tf' && typeof question.answer !== 'boolean') fail('Bad T/F answer in ' + set.id);
        if (type === 'mc' &&
          (question.choices?.length !== 4 || !question.choices.every(Boolean) ||
          !Number.isInteger(question.answer) || question.answer < 0 || question.answer > 3))
          fail('Bad multiple choice in ' + set.id);
        if (type === 'short' && !question.answer) fail('Missing short answer in ' + set.id);
        if (name === 'final' && (/[가-힣]/.test(question.prompt + (question.choices ?? []).join('')) ||
          !/[가-힣]/.test(question.explanation)))
          fail('Final question language mismatch: ' + question.prompt);
        if (question.skill === 'code') {
          if (type !== 'short' || !assignment || !question.answer.startsWith('~~~python\n'))
            fail('Missing coding answer: ' + question.prompt);
          codeHomework.add(assignment.id);
        }
        if (question.skill === 'derive') derivations++;
      }
    }
    for (const chapter of chapters) if (!covered.has(chapter.id))
      fail('Missing lecture in set ' + set.id + ': ' + chapter.id);
    for (const id of homeworkIds) {
      if (!seenHomework.has(id)) fail('Missing homework in set ' + set.id + ': ' + id);
      if (!codeHomework.has(id)) fail('Missing hand-coding coverage in ' + name + '/' + set.id + ': ' + id);
    }
    if (name === 'final' && !derivations) fail('Missing final derivations');
  }
  const page = fs.readFileSync(path.join(docs, name, 'index.html'), 'utf8');
  const expectedQuestions = sets.length * counts.reduce((a, b) => a + b);
  if ([...page.matchAll(/class="question-card"/g)].length !== expectedQuestions ||
    !page.includes('T/F ' + counts[0]) || !page.includes('객관식 ' + counts[1]) ||
    !page.includes('단답형 ' + counts[2])) fail('Exam practice page missing questions/format: ' + name);
  if ([...page.matchAll(/data-feedback tabindex="-1" hidden><\/div><template data-feedback-template>/g)].length !==
    expectedQuestions) fail('Exam feedback must stay out of the rendered page until revealed: ' + name);
  if (!page.includes('href="../review/index.html#' + name + '"')) fail('Missing exam review link: ' + name);
}
if (midtermSets.length !== 3 || finalSets.length !== 2) fail('Wrong number of exam practice sets');
const afterMidterm = chapter => Number(chapter.id.slice(0, 2)) >= 7;
checkExam('midterm', midtermSets, [25, 4, 29], chapter => !afterMidterm(chapter), ['hw1', 'hw2', 'hw3']);
checkExam('final', finalSets, [20, 10, 30], afterMidterm, ['hw4', 'hw5', 'hw6', 'hw7']);
const home = fs.readFileSync(path.join(docs, 'index.html'), 'utf8');
if (!['midterm/index.html', 'midterm/models.html', 'final/index.html', 'review/index.html']
  .every(page => home.includes('href="' + page + '"')))
  fail('Exam pages missing from home');
const review = fs.readFileSync(path.join(docs, 'review/index.html'), 'utf8');
for (const assignment of assignments) {
  if (!review.includes('href="../assignments/' + assignment.id + '.html"'))
    fail('Exam review missing assignment: ' + assignment.id);
}
const models = fs.readFileSync(path.join(docs, 'midterm/models.html'), 'utf8');
if ([...models.matchAll(/class="model-group"/g)].length !== groups.length ||
  !models.includes('Double DQN') || !models.includes('IQL')) fail('Model comparison incomplete');
for (const file of htmlFiles) {
  const html = fs.readFileSync(file, 'utf8');
  if (!html.includes('Deep Reinforcement Learning')) fail('Wrong site title: ' + file);
  if (html.includes('Deep RL Guide') || html.includes('개념 전개 펼치기')) fail('Old layout text: ' + file);
  for (const match of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
    const url = match[1];
    if (/^(?:https?:|mailto:|data:)/.test(url)) continue;
    const [resource, hash] = url.split('#');
    const relative = resource.split('?')[0];
    const target = relative ? path.resolve(path.dirname(file), relative) : file;
    if (!target.startsWith(docs + path.sep) || !fs.existsSync(target)) fail('Broken local link: ' + file + ' -> ' + url);
    if (hash && target.endsWith('.html')) {
      const linked = fs.readFileSync(target, 'utf8');
      if (!linked.includes('id="' + hash + '"')) fail('Broken anchor: ' + file + ' -> ' + url);
    }
  }
}
const expectedSlides = manifest.reduce((total, chapter) => total + chapter.pages, 0);
if (slides !== expectedSlides) fail('Slide total mismatch: ' + slides + ' expected ' + expectedSlides);
console.log('Checked ' + slides + ' slides, ' + assignments.length + ' assignments, ' + htmlFiles.length +
  ' pages, ' + (midtermSets.length * 58) + ' midterm and ' + (finalSets.length * 60) +
  ' final questions, lecture/HW coverage and local links.');
