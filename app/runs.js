const $=id=>document.getElementById(id);
const groups={baseline:'Baseline', precise:'Precise', fast:'--fast'};
const lanes=['racket_hits','bounces'];
const title=key=>key==='astra'?'Astra · recorded':groups[key.split('-')[0]]+
  (key.endsWith('-plain')?' · algorithms':' · models');
const format=n=>Math.round(n).toLocaleString('en-US');
const seconds=n=>n.toFixed(2)+' s';
const speed=n=>n.toFixed(n<1?3:1)+'×';
const pair=a=>a.matches+'/'+a.total+(a.extra?' +'+a.extra:'')+(a.ms===null?'':' · '+a.ms+' ms');
const report=r=>seconds(r.seconds)+'   '+speed(r.speed)+' realtime   /   Hits '+pair(r.agreement.racket_hits)+
  '   /   Bounces '+pair(r.agreement.bounces);
const callName=c=>c.tool+(c.start==null?'':'   '+c.start+'–'+c.end+' s   ·   '+c.modalities.join(' + '));

function animate(duration,draw){
  return new Promise(resolve=>{
    const start=performance.now();
    function step(now){
      const t=Math.min(duration,Math.max(0,(now-start)/1000));
      draw(t);
      if(t<duration)requestAnimationFrame(step);
      else resolve();
    }
    step(start);
  });
}

async function measure(key){
  $('source').textContent=title(key);
  let start=null;
  $('metrics').textContent='';
  const timer=setInterval(()=>{
    if(start!==null)$('metrics').textContent=seconds((performance.now()-start)/1000);
  },50);
  try{
    const response=await fetch('/run/'+key,{method:'POST',headers:{'X-Rally':'local'}});
    if(!response.ok)throw Error('Local server unavailable');
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer='';
    while(true){
      const {value,done}=await reader.read();
      if(done)throw Error('Run ended without a result');
      buffer+=value;
      const lines=buffer.split('\n');
      buffer=lines.pop();
      for(const line of lines){
        const message=JSON.parse(line);
        if(message.error)throw Error(message.error);
        if(message.result)return message.result;
        if(message.stage==='Starting Python')start=performance.now();
        $('stage').textContent=message.stage;
      }
    }
  }finally{clearInterval(timer)}
}

export async function setupRuns({reference,swap,fill,clear,error}){
  const stats=await (await fetch('/run-stats.json')).json();
  const {calls,progress_notes:notes,wall_seconds:wall,usage,cost_usd:cost}=stats;
  const keys=[];
  const professor={key:'astra',seconds:wall,speed:reference.video.duration/wall};
  const price=f=>'$'+(cost*f).toFixed(2)+' API-equivalent';
  const idle=()=>{ $('metrics').textContent=wall+' s   /   '+format(usage.input_tokens)+' input tokens   /   '+price(1) };
  idle();
  for(const [mode,label] of Object.entries(groups)){
    const group=document.createElement('div');
    group.className='group';
    const name=document.createElement('span');
    name.textContent=label;
    group.append(name);
    for(const suffix of ['', '-plain']){
      const key=mode+suffix;
      keys.push(key);
      const button=document.createElement('button');
      button.id=key;
      button.textContent=suffix?'Algorithms':'Models';
      button.title=title(key)+(suffix?' only':' · YOLO + Whisper');
      button.setAttribute('aria-label',button.title);
      button.onclick=()=>execute(key);
      group.append(button);
    }
    $('sources').insertBefore(group,$('race'));
  }
  function busy(value){
    $('sources').setAttribute('aria-busy',value);
    document.querySelectorAll('#sources button,#open,#ghost,#again,#close').forEach(b=>b.disabled=value);
  }
  function selected(key){
    document.querySelectorAll('#sources button').forEach(b=>b.setAttribute('aria-pressed',b.id===key));
  }
  function show(result){
    $('source').textContent=title(result.key);
    $('stage').textContent='vs Astra ±0.15 s';
    $('metrics').textContent=report(result);
    fill(result.data);
    selected(result.key);
  }
  async function replay(){
    $('source').textContent='Astra · time-lapse';
    $('stage').textContent='Calls evenly spaced · usage interpolated';
    $('trace').hidden=false;
    $('log').replaceChildren();
    $('log').parentNode.open=false;
    let count=0,note=0;
    function add(line){
      const li=document.createElement('li');
      li.textContent=line;
      $('log').append(li);
      $('log').scrollTop=$('log').scrollHeight;
    }
    function annotate(){
      while(note<notes.length && notes[note].after_call<=count){
        $('note').textContent=notes[note++].text.replace(/\[([^\]]+)\]\([^)]+\)/g,'$1').replaceAll('`','');
        add('Astra   /   '+$('note').textContent);
      }
    }
    annotate();
    await animate(15,t=>{
      const f=t/15;
      $('metrics').textContent=(wall*f).toFixed(1)+' s   /   '+format(usage.input_tokens*f)+
        ' in · '+format(usage.output_tokens*f)+' out   /   '+price(f);
      while(count<Math.min(calls.length,1+Math.floor(f*calls.length))){
        const name=callName(calls[count++]);
        $('call').textContent=count+' / '+calls.length+'     '+name;
        add($('call').textContent);
        annotate();
      }
    });
    fill(reference);
  }

  function row(key){
    const tr=document.querySelector('tbody').insertRow();
    tr.dataset.key=key;
    for(let i=0;i<8;i++)tr.insertCell().textContent='—';
    tr.cells[0].textContent=title(key);
    tr.cells[1].innerHTML='<div class="track"><i></i></div>';
    return tr;
  }
  const find=key=>document.querySelector('tr[data-key="'+key+'"]');
  function finish(r){
    const tr=find(r.key), a=r.key==='astra';
    const fields=[seconds(r.seconds),speed(r.speed),a?'$'+cost.toFixed(2):'$0',
      a?format(usage.input_tokens):'0',...lanes.map(k=>a?'Reference':pair(r.agreement[k]))];
    fields.forEach((text,i)=>tr.cells[i+2].textContent=text);
    tr.className='done';
    tr.querySelector('i').style.width='100%';
  }
  async function race(results){
    busy(true);
    $('close').hidden=$('again').hidden=true;
    $('source').textContent='Race replay';
    $('stage').textContent='One clock · measured times';
    $('metrics').textContent='The professor wrote every opponent.';
    const field=[...results,professor].sort((a,b)=>a.seconds-b.seconds);
    const winner=results.reduce((a,b)=>a.seconds<b.seconds?a:b);
    const last=Math.max(...results.map(r=>r.seconds));
    document.querySelector('tbody').replaceChildren();
    const rows=field.map(r=>row(r.key));
    const end=Math.max(last,wall);
    const cut=Math.min(last,end);
    const duration=cut+(end-cut)/100;
    await animate(duration,t=>{
      const accelerated=t>cut;
      const elapsed=t===duration?end:accelerated?cut+(t-cut)*100:t;
      $('raceClock').textContent=seconds(elapsed)+(accelerated?' · Astra fast-forward 100×':' · real time');
      field.forEach((r,i)=>{
        if(rows[i].className)return;
        if(r.seconds<=elapsed)finish(r);
        else{
          rows[i].cells[2].textContent=seconds(elapsed);
          rows[i].querySelector('i').style.width=elapsed/r.seconds*100+'%';
        }
      });
    });
    $('stage').textContent='Winner';
    $('metrics').textContent=title(field[0].key)+'   /   '+seconds(field[0].seconds)+'   /   '+speed(field[0].speed)+' realtime';
    $('close').textContent='View fastest local run ↓';
    $('again').hidden=$('close').hidden=false;
    $('again').onclick=()=>race(results);
    $('close').onclick=()=>{ $('board').hidden=true;show(winner) };
    busy(false);
  }
  async function tournament(){
    $('board').hidden=false;
    $('again').hidden=$('close').hidden=true;
    $('raceClock').textContent='Measuring one at a time';
    document.querySelector('tbody').replaceChildren();
    row('astra');finish(professor);
    keys.forEach(row);
    const results=[];
    for(const key of keys){
      find(key).className='running';
      const result=await measure(key);
      results.push(result);finish(result);
    }
    await race(results);
    fill(results.reduce((a,b)=>a.seconds<b.seconds?a:b).data);
  }
  async function execute(key){
    busy(true);selected(key);clear();
    $('error').hidden=$('board').hidden=$('trace').hidden=true;
    try{
      if(key==='astra')await replay();
      else if(key==='race')await tournament();
      else show(await measure(key));
    }catch(e){
      $('board').hidden=$('trace').hidden=true;
      $('source').textContent='Astra · recorded';
      $('stage').textContent='Reference restored';
      idle();selected('astra');fill(reference);
      error(e.message);
    }finally{busy(false)}
  }
  $('race').onclick=()=>execute('race');
  $('astra').onclick=()=>execute('astra');
  $('live').onclick=()=>$('warning').showModal();
  $('open').title='Select the video and its validated JSON together, or just a demo JSON';
  $('open').onclick=()=>$('files').click();
  $('files').onchange=async e=>{
    try{
      const files=[...e.target.files];
      const json=files.find(f=>f.name.endsWith('.json'));
      if(!json)throw Error('Select a validated JSON with its video.');
      const data=JSON.parse(await json.text());
      const file=files.find(f=>f!==json && f.name===data.video?.file);
      if(!file && data.video?.file!==reference.video.file)throw Error('Select the JSON and matching video together.');
      if(!data.players?.length||!data.ball_path?.length||!data.court||
         ![...lanes,'shoe_squeaks','player_grunts','crowd','commentary','chapters'].every(k=>Array.isArray(data[k])))
        throw Error('Validate the detections with schema.py first.');
      $('error').hidden=$('trace').hidden=$('board').hidden=true;
      selected('');
      swap(data,file);
      $('source').textContent=json.name;
      $('stage').textContent='Local file · Run buttons use the demo clip';
      $('metrics').textContent=data.video.file;
    }catch(err){error(err.message)}
    finally{e.target.value=''}
  };
  busy(false);
}
