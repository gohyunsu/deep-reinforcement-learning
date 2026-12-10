const exam=document.querySelector('[data-exam]');
const isFinal=exam?.dataset.exam==='final';
const storageKey=isFinal?'drl-final-practice-v1':'drl-midterm-practice-v1';
let saved={};
try{saved=JSON.parse(localStorage.getItem(storageKey)||'{}')||{}}catch{saved={}}
const persist=()=>{try{localStorage.setItem(storageKey,JSON.stringify(saved))}catch{}};
const setPanels=[...document.querySelectorAll('.practice-set')];
const setTabs=[...document.querySelectorAll('[data-set-button]')];
let mathQueue=Promise.resolve();
function typesetFeedback(feedback){
  const math=window.MathJax;
  if(!math?.startup?.promise||!feedback.querySelector('.equation,.math-inline'))return;
  mathQueue=mathQueue.then(()=>math.startup.promise).then(()=>{
    if(!feedback.hidden)return math.typesetPromise([feedback]);
  }).catch(error=>console.warn('Could not render practice feedback math',error));
}
function updateProgress(panel){
  const cards=[...panel.querySelectorAll('.question-card')];
  const done=cards.filter(card=>saved[card.dataset.questionId]!==undefined);
  const objective=cards.filter(card=>card.dataset.type!=='short');
  const correct=objective.filter(card=>Number(saved[card.dataset.questionId])===Number(card.dataset.answer)).length;
  panel.querySelector('[data-progress-label]').textContent=done.length+' / '+cards.length+' 확인';
  panel.querySelector('[data-score-label]').textContent='T/F·객관식 정답 '+correct+' / '+objective.length;
  panel.querySelector('[data-progress-bar]').style.width=(done.length/cards.length*100)+'%';
}
function showResponse(card,value,moveFocus=false){
  const feedback=card.querySelector('[data-feedback]');
  feedback.append(card.querySelector('[data-feedback-template]').content.cloneNode(true));
  feedback.hidden=false;
  card.classList.add('is-answered');
  if(card.dataset.type==='short'){
    card.querySelector('[data-reveal]').hidden=true;
  }else{
    const chosen=Number(value),answer=Number(card.dataset.answer);
    const buttons=[...card.querySelectorAll('[data-choice]')];
    buttons.forEach(button=>{
      const option=Number(button.dataset.choice);
      button.disabled=true;
      button.classList.toggle('is-selected',option===chosen);
      button.classList.toggle('is-correct',option===answer);
      button.classList.toggle('is-wrong',option===chosen&&chosen!==answer);
    });
    const correct=chosen===answer;
    feedback.classList.toggle('is-wrong',!correct);
    feedback.querySelector('[data-result]').textContent=correct
      ? '정답입니다'
      : '다시 확인하기 · 정답 '+(card.dataset.type==='tf'?buttons[answer].textContent:String.fromCharCode(65+answer));
  }
  if(moveFocus)feedback.focus({preventScroll:true});
  typesetFeedback(feedback);
}
document.querySelectorAll('.question-card').forEach(card=>{
  const id=card.dataset.questionId;
  if(saved[id]!==undefined)showResponse(card,saved[id]);
  if(card.dataset.type==='short'){
    card.querySelector('[data-reveal]').addEventListener('click',()=>{
      if(saved[id]!==undefined)return;
      saved[id]=true;persist();showResponse(card,true,true);updateProgress(card.closest('.practice-set'));
    });
  }else{
    card.querySelectorAll('[data-choice]').forEach(button=>button.addEventListener('click',()=>{
      if(saved[id]!==undefined)return;
      saved[id]=Number(button.dataset.choice);persist();showResponse(card,saved[id],true);
      updateProgress(card.closest('.practice-set'));
    }));
  }
});
setPanels.forEach(updateProgress);
function activateSet(id){
  setPanels.forEach(panel=>{panel.inert=panel.hidden=panel.dataset.set!==id});
  setTabs.forEach(button=>{
    const selected=button.dataset.setButton===id;
    button.setAttribute('aria-selected',String(selected));
    button.tabIndex=selected?0:-1;
  });
}
setTabs.forEach((button,index)=>{
  button.addEventListener('click',()=>activateSet(button.dataset.setButton));
  button.addEventListener('keydown',event=>{
    const last=setTabs.length-1;
    const navigation={ArrowLeft:index===0?last:index-1,ArrowRight:index===last?0:index+1,Home:0,End:last};
    if(!Object.hasOwn(navigation,event.key))return;
    event.preventDefault();
    const nextTab=setTabs[navigation[event.key]];
    activateSet(nextTab.dataset.setButton);
    nextTab.focus();
  });
});
document.querySelectorAll('[data-reset]').forEach(button=>button.addEventListener('click',()=>{
  const panel=document.querySelector('.practice-set[data-set="'+button.dataset.reset+'"]');
  panel.querySelectorAll('.question-card').forEach(card=>{
    delete saved[card.dataset.questionId];
    card.classList.remove('is-answered');
    const feedback=card.querySelector('[data-feedback]');
    if(!feedback.hidden){
      feedback.hidden=true;
      window.MathJax?.typesetClear?.([feedback]);
      feedback.replaceChildren();
      feedback.classList.remove('is-wrong');
    }
    if(card.dataset.type==='short')card.querySelector('[data-reveal]').hidden=false;
    else card.querySelectorAll('[data-choice]').forEach(option=>{
      option.disabled=false;
      option.classList.remove('is-selected','is-correct','is-wrong');
    });
  });
  persist();updateProgress(panel);
}));
function openLinkedSet(){
  const target=document.getElementById(location.hash.slice(1));
  const panel=target?.closest('.practice-set');
  if(!panel)return;
  const wasHidden=panel.hidden;
  activateSet(panel.dataset.set);
  if(wasHidden)target.scrollIntoView();
}
window.addEventListener('hashchange',openLinkedSet);
openLinkedSet();
