import {setupRuns} from './runs.js';
import {makeCourts} from './court.js';

const $=s=>document.querySelector(s);
const paths={
 play:'<path fill="currentColor" stroke="none" d="M6 4.6Q6 2.7 7.8 3.7L20 11Q21.5 12 20 13L7.8 20.3Q6 21.3 6 19.4Z"/>',
 pause:'<path stroke-width="4" d="M8 5v14M16 5v14"/>',
 sound:'<path d="M3 9v6h4l5 4V5L7 9H3ZM16 8.5q3 3.5 0 7M19 5.5q5.5 6.5 0 13"/>',
 mute:'<path d="M3 9v6h4l5 4V5L7 9H3ZM16 10l5 5m0-5-5 5"/>',
 full:'<path d="M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5"/>',
 down:'<path d="m6 9 6 6 6-6"/>',
 reset:'<path d="M4 4v5h5M4.3 9A8 8 0 1 1 5 16"/>',
 rotate:'<path d="M7 7C4 8 2 9 2 12c0 4 7 6 13 5m-3-3 3 3-3 3m5-4c3-1 5-2 5-5s-5-5-10-5H9m3-3L9 6l3 3"/>',
 stop:'<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/>',
 racket_hits:'<ellipse cx="14.5" cy="9" rx="6" ry="7.8" transform="rotate(42 14.5 9)"/><path d="m3 21 6-6m-2.8-3 .1 5.7 5.7-.2M2 20l2 2"/>',
 bounces:'<circle cx="8" cy="7" r="4.2"/><path d="M8 13v2q0 5 4 5 3 0 5-6l3-7m-5 2 5-2 1 5"/>',
 shoe_squeaks:'<path d="M3 17V9l4-2 4 4 4 2 5 1q2 .4 2 3v2H4q-1 0-1-2Zm0-1h19M10 10l2-2m1 4 2-2"/>',
 player_grunts:'<path d="M3 11v3M7.5 7v10M12 3v18m4.5-13v8M21 10v4"/>',
 crowd:'<circle cx="12" cy="7.5" r="3"/><path d="M6.5 20v-1.5a5.5 5.5 0 0 1 11 0V20M5.4 6a3 3 0 0 0 0 6M2 19v-1a4 4 0 0 1 3-4m13.6-8a3 3 0 0 1 0 6M22 19v-1a4 4 0 0 0-3-4"/>',
 commentary:'<rect x="8.5" y="2" width="7" height="13" rx="3.5"/><path d="M5 11a7 7 0 0 0 14 0m-7 7v4m-3 0h6"/>'
};
function icon(name){
  return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75">'+paths[name]+'</svg>';
}
document.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
const video=$('#film'), seek=$('#seek'), plot=$('#plot'),tip=$('#tip');
const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
const types=[
 ['racket_hits','Racket hits','#c9f76a'],['bounces','Bounces','#64b5ff'],
 ['shoe_squeaks','Shoe squeaks','#ffb45d'],['player_grunts','Player grunts','#c29aff'],
 ['crowd','Crowd','#48dcbf'],['commentary','Commentary','#ff829a']
];
function error(message){$('#error').textContent=message;$('#error').hidden=false}
async function init(){
  document.querySelectorAll("#sources button,#open,#live").forEach(b=>b.disabled=true);
  const response=await fetch('./detections.json');
  if(!response.ok)throw Error('Could not load detections.json');
  const reference=await response.json();
  let data=reference, duration=data.video.duration;
  video.onerror=()=>error('The video could not be loaded. Check that '+data.video.file+' is available.');
  // A local blob stays seekable even on static servers without HTTP byte ranges.
  const media=await fetch(data.video.file);
  if(!media.ok)throw Error('Could not load '+data.video.file);
  video.src=URL.createObjectURL(await media.blob());
  seek.max=duration;$('#total').textContent=clock(duration);
  let showPath=true,active=null,frame,paint;
  const percent=t=>100*t/duration+'%';
  const buttons=[];
  function update(){
    const t=video.currentTime;
    seek.value=t;seek.style.setProperty('--pct',percent(t));
    $('#head').style.left=percent(t);
    $('#now').textContent=clock(t);
    buttons.forEach((btn,i)=>{
      const enabled=t>=data.chapters[i].t&&t<(data.chapters[i+1]?.t??Infinity);
      if(enabled!==btn.hasAttribute('aria-current')){
        if(enabled)btn.setAttribute('aria-current','true');else btn.removeAttribute('aria-current');
      }
    });
    paint?.(t,showPath,data);
  }
  paint=makeCourts(data,update);
  function cancel(){
    active?.button.classList.remove('replaying');active=null;
    $('#stop').hidden=true;
  }
  function loop(){
    cancelAnimationFrame(frame);
    if(active&&video.currentTime>=active.end){video.pause();cancel()}
    update();
    if(!video.paused)frame=requestAnimationFrame(loop);
  }
  function play(){
    video.play().catch(err=>{if(err.name!=='AbortError')error(err.message)});
  }
  function toggle(){
    cancel();
    if(video.paused)play();else video.pause();
  }
  function jump(t,resume=false){
    cancel();video.currentTime=Math.max(0,Math.min(t,duration));update();
    if(resume)play();
  }
  function replay(event,button){
    jump(event.t-.16);
    active={button,end:Math.min(duration,(event.end??event.t+.32)+.2)};
    button.classList.add('replaying');$('#stop').hidden=false;
    play();
  }
  $('#stop').onclick=()=>{cancel();video.pause()};
  function state(){
    const name=video.paused?'Play':'Pause';
    $('#play').innerHTML=icon(name.toLowerCase());$('#play').title=name+' (Space)';
    $('#play').setAttribute('aria-label',name);loop();
  }
  for(const event of ['play','pause','ended'])video.addEventListener(event,state);
  for(const event of ['loadedmetadata','seeked','timeupdate'])video.addEventListener(event,update);
  video.addEventListener('ended',cancel);
  $('#play').onclick=video.onclick=toggle;
  $('#speed').onchange=e=>video.playbackRate=Number(e.target.value);
  $('#sound').onclick=()=>video.muted=!video.muted;
  video.onvolumechange=()=>{
    $('#sound').setAttribute('aria-pressed',String(!video.muted));
    $('#sound span').innerHTML=icon(video.muted?'mute':'sound');
    $('#sound span:last-child').textContent=video.muted?'Off':'On';
  };
  $('#path').onclick=()=>{
    showPath=!showPath;$('#path').setAttribute('aria-checked',String(showPath));update();
  };
  $('#full').onclick=async()=>{
    if(video.requestFullscreen)await video.requestFullscreen();
    else video.webkitEnterFullscreen?.();
  };
  document.onfullscreenchange=()=>video.controls=!!document.fullscreenElement;
  seek.oninput=()=>jump(Number(seek.value));
  document.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.target.matches('select,input[type=checkbox]')||$('dialog').open)return;
    if(e.code==='Space'&&!e.target.matches('button')){e.preventDefault();toggle()}
    if(e.code==='KeyM')$('#sound').click();
    if(e.key==='Escape'&&active)$('#stop').click();
    if(['ArrowRight','ArrowLeft'].includes(e.key)){
      e.preventDefault();jump(video.currentTime+(e.key==='ArrowRight'?1:-1)*(e.shiftKey ? 0.1 : 1));
    }
  });
  plot.onclick=e=>{
    const box=plot.getBoundingClientRect();jump(duration*(e.clientX-box.left)/box.width);
  };
  // Separate neighbouring marks vertically when there is little space for them.
  const spaceMarks=()=>{
    for(const lane of document.querySelectorAll('.lane')){
      const marks=[...lane.querySelectorAll('button')];
      marks.forEach(m=>{m.style.top='';m.style.height=''});
      const bounds=marks.map(m=>m.getBoundingClientRect());
      let offset=-1;
      marks.forEach((m,i)=>{
        const closeBefore=i>0&&bounds[i].left<bounds[i-1].right+1;
        const closeAfter=i+1<marks.length&&bounds[i+1].left<bounds[i].right+1;
        if(!closeBefore&&!closeAfter)return;
        offset=closeBefore?-offset:-1;
        m.style.height='14px';
        m.style.top=offset<0?'calc(50% - 14px)':'50%';
      });
    }
  };
  new ResizeObserver(spaceMarks).observe(plot);
  function fill(next,clear=false){
    cancel();
    tip.hidden=true;
    data=next;
    buttons.length=0;
    for(const id of ['#labels','#lanes','#ticks','#chapters']) $(id).replaceChildren();
    duration=data.video.duration;
    seek.max=duration;$('#total').textContent=clock(duration);
    const tickInterval=Math.max(1,Math.ceil(duration/8));
    for(let t=0;t<=duration;t+=tickInterval){
      const tick=document.createElement('div');
      tick.className='tick';tick.style.left=percent(t);tick.innerHTML='<span>'+clock(t)+'</span>';
      $('#ticks').append(tick);
    }
    function describe(label,evt){
      let detail=evt.shot||evt.position||evt.text||'';
      if(evt.player)detail=(evt.player==='red'?'Near player':'Far player')+(detail?' · '+detail:'');
      if(evt.audible===false)detail+=' · Visual estimate only';
      if(evt.confidence==='low')detail+=(detail?' · ':'')+'Uncertain';
      return label+' · '+evt.t.toFixed(2)+(evt.end?'–'+evt.end.toFixed(2):'')+' s'+(detail?'\n'+detail:'');
    }
    for(const [key,label,color] of types){
      const title=document.createElement('div');title.className='label';
      title.style.setProperty('--color',color);title.innerHTML=icon(key)+label;$('#labels').append(title);
      const lane=document.createElement('div');lane.className='lane';
      lane.style.setProperty('--color',color);$('#lanes').append(lane);
      if(clear)continue;
      if(data!==reference && data.video.file===reference.video.file && $('#ghost').checked){
        for(const evt of reference[key]){
          const ghost=document.createElement('i');
          ghost.style.left=percent(evt.t);
          lane.append(ghost);
        }
      }
      for(const evt of data[key]){
        const button=document.createElement('button'),description=describe(label,evt);
        const range=evt.end-evt.t>=.2;
        button.className='mark'+(range?' range':'')+(evt.audible===false?' quiet':'');
        button.style.left=percent(evt.t);
        if(range)button.style.setProperty('--len',percent(evt.end-evt.t));
        button.setAttribute('aria-label','Replay '+description);
        button.onclick=e=>{e.stopPropagation();replay(evt,button)};
        function show(){
          tip.textContent=description;tip.hidden=false;
          const rect=plot.getBoundingClientRect(),b=button.getBoundingClientRect();
          const x=b.left-rect.left+b.width/2-tip.offsetWidth/2;
          tip.style.left=Math.max(0,Math.min(x,rect.width-tip.offsetWidth))+'px';
          tip.style.top=b.top-rect.top-4+'px';
        }
        button.onfocus=button.onpointerenter=show;
        button.onblur=button.onpointerleave=()=>tip.hidden=true;
        lane.append(button);
      }
    }
    for(const chapter of clear?[]:data.chapters){
      const button=document.createElement('button');
      const stamp=document.createElement('span');stamp.textContent=clock(chapter.t);
      button.append(stamp,chapter.label);button.onclick=()=>jump(chapter.t,true);
      buttons.push(button);$('#chapters').append(button);
    }
    spaceMarks();
    update();
  }
  $('#ghost').onchange=()=>fill(data);
  fill(reference);
  const original=video.src;
  let custom;
  function swap(next,blob){
    video.pause();
    if(custom)URL.revokeObjectURL(custom);
    custom=blob?URL.createObjectURL(blob):null;
    if(video.src!==(custom||original))video.src=custom||original;
    fill(next);
  }
  await setupRuns({reference,swap,fill,error,clear:()=>{
    video.pause();
    if(custom) swap(reference);
    fill({...reference,players:[],ball_path:[]},true);
  }});
  $('#live').disabled=false;
}
init().catch(err=>error('Unable to start the replay. '+err.message));
