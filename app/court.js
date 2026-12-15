// The same world coordinates feed a pinhole camera and an orthographic one.
const mix=(a,b,u)=>a+(b-a)*u;
const tau=Math.PI*2;
function between(series,t){
  const i=series.findIndex(p=>p.t>=t);
  if(i===0||i===-1){const p=i===0?series[0]:series.at(-1);return [p,p,0]}
  const a=series[i-1],b=series[i];
  return [a,b,(t-a.t)/(b.t-a.t)];
}
function at(segment,t){
  const [a,b,u]=between(segment.points,t);
  return [mix(a.x,b.x,u),mix(a.y,b.y,u),mix(a.z,b.z,u)];
}
export function makeCourts(data,refresh){
  const {length:L,width:W,singlesWidth,serviceDistance}=data.court;
  const half=L/2, side=W/2, single=singlesWidth/2;
  let path=data.ball_path;
  const canvases=['perspective','overhead'].map(id=>document.getElementById(id));
  const [perspective]=canvases;
  const home=1.14;
  let angle=home,elevation=.56,drag=null,rotation=0;
  function turn(target){
    cancelAnimationFrame(rotation);
    const start=performance.now(),initial=angle;
    function step(now){
      const f=Math.min(1,(now-start)/370);
      angle=mix(initial,target,1-(1-f)**3);
      refresh();
      if(f<1)rotation=requestAnimationFrame(step);
    }
    rotation=requestAnimationFrame(step);
  }
  document.querySelector('#rotate').onclick=()=>turn(angle+tau/8);
  document.querySelector('#reset').onclick=()=>{
    elevation=.56;
    turn(home+Math.round((angle-home)/tau)*tau);
  };
  perspective.onpointerdown=e=>{
    cancelAnimationFrame(rotation);
    perspective.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,angle,elevation};
  };
  perspective.onpointermove=e=>{
    if(!drag)return;
    angle=drag.angle+(e.clientX-drag.x)*.012;
    elevation=Math.max(.28,Math.min(1.29,drag.elevation+(e.clientY-drag.y)*.009));
    refresh();
  };
  perspective.onlostpointercapture=()=>drag=null;
  perspective.onkeydown=e=>{
    if(['ArrowLeft','ArrowRight'].includes(e.key)){
      e.preventDefault();e.stopPropagation();turn(angle+(e.key==='ArrowLeft'?-1:1)*tau/8)
    }
  };
  const observer=new ResizeObserver(refresh);
  canvases.forEach(c=>observer.observe(c));

  function render(canvas,t,showPath,over){
    const ctx=canvas.getContext('2d'),w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const ratio=Math.min(3,Math.max(2,window.devicePixelRatio||1));
    if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
      canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    const c=Math.cos(angle),s=Math.sin(angle),sn=Math.sin(elevation),cs=Math.cos(elevation);
    function project(x,y,z=0){
      const v=y-half;
      if(over)return [v,x];
      const depth=v*c-x*s;
      const f=42/(42+depth*cs-z*sn);
      return [(x*c+v*s)*f,(-depth*sn-z*cs)*f];
    }
    function rect(a,b,p,q){return [[a,p],[b,p],[b,q],[a,q]]}
    // Open up the run-off as the last backhand takes White beyond both lines.
    const finish=path.find(p=>p.kind==='deflection');
    const f=finish?Math.max(0,Math.min(1,(t-finish.from+1.15)/2.45)):0;
    const ease=f*f*(3-2*f);
    const slab=rect(-side-1.24,side+1.24+3.25*ease,-2.68,L+2.68+3.55*ease);
    const extent=slab.map(p=>project(...p));
    const xs=extent.map(p=>p[0]),ys=extent.map(p=>p[1]);
    const top=Math.min(...ys),bottom=Math.max(...ys),left=Math.min(...xs),right=Math.max(...xs);
    const pad=h<220?31:38;
    const scale=Math.min((w-28)/(right-left),(h-pad-14)/(bottom-top));
    const ox=w/2-(left+right)*scale/2,oy=(h+pad-11)/2-(top+bottom)*scale/2;
    function pixel(p){const [x,y]=project(...p);return [ox+x*scale,oy+y*scale]}
    function draw(pts,fill,stroke,width=1,dash=[]){
      ctx.beginPath();
      pts.forEach((p,i)=>{const [x,y]=pixel(p);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)});
      if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
      if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke()}
    }
    const line=(a,b,color,width)=>draw([a,b],null,color,width);
    const disk=([x,y],r,color,outline=null,weight=1,stretch=1)=>{
      ctx.beginPath();ctx.ellipse(x,y,r,r*stretch,0,0,tau);
      ctx.fillStyle=color;ctx.fill();
      if(outline){ctx.setLineDash([]);ctx.strokeStyle=outline;ctx.lineWidth=weight;ctx.stroke()}
    };
    // A thin edge and a soft under-shadow keep the court readable when tilted.
    ctx.save();
    ctx.shadowColor='#000b';ctx.shadowBlur=13;ctx.shadowOffsetY=6;
    draw(slab.map(([x,y])=>[x,y,-.23]),'#183155');
    ctx.restore();
    const surface=ctx.createLinearGradient(0,pad,w,h);
    surface.addColorStop(0,'#264976');surface.addColorStop(1,'#2d5688');
    draw(slab,surface,'#5580b5',.85);
    const blue=ctx.createLinearGradient(0,pad,0,h);
    blue.addColorStop(0,'#3265a4');blue.addColorStop(1,'#397bc3');
    const white='rgba(223,241,255,.93)';
    draw(rect(-side,side,0,L),blue,white,1.25);
    for(const sign of [-1,1]){
      line([sign*single,0],[sign*single,L],white,1.1);
      const y=half+sign*serviceDistance;
      line([-single,y],[single,y],white,1.08);
      line([0,y],[0,half],white,1.08);
      const end=sign===1?L:0;
      line([0,end],[0,end-sign*.26],white,1.2);
    }
    const post=side+.46;
    if(!over){
      draw([[-post,half],[post,half],[post+.17,half-.57],[-post+.17,half-.57]],'#0d1b3855');
      draw([[-post,half],[post,half],[post,half,1.07],[0,half,.92],[-post,half,1.07]],'#0c182ab0');
      for(let x=-post;x<post;x+=.17)line([x,half],[x,half,.92+.15*Math.abs(x/post)],'#101a2999',.65);
      for(let z=.1;z<.92;z+=.13)line([-post,half,z],[post,half,z],'#18233e99',.65);
      for(const x of [-post,post])line([x,half],[x,half,1.13],'#0d1729',2.7);
      draw([[-post,half,1.07],[0,half,.92],[post,half,1.07]],null,'#f4f8ff',1.55);
      line([0,half],[0,half,.92],'#d9e4ff',1.2)
    }else{
      line([-post,half],[post,half],'#112740',3.5);
      line([-post,half],[post,half],'#e2edff',1.35);
      for(const x of [-post,post])disk(pixel([x,half]),2.1,'#101a29');
    }
    if(!data.players.length || !path.length)return;
    const [a,b,u]=between(data.players,t);
    for(const name of ['red','white']){
      const [x,y]=a[name].map((v,i)=>mix(v,b[name][i],u));
      const p=pixel([x,y,.23]),r=Math.max(4.4,Math.min(scale*.41,7));
      disk(pixel([x,y,0]),r*1.45,'#08172950',null,1,over?1:.56);
      disk(p,r+1.8,'#16243c99');
      disk(p,r,name==='red'?'#ff555b':'#f7faff',name==='red'?'#ffadb1':'#fff',1.2);
    }
    const seg=path.find(p=>t<=p.to)||path.at(-1);
    const ball=at(seg,t);
    const lime='#dcff53';
    ctx.lineJoin='round';ctx.lineCap='round';
    if(showPath && path.some(p=>p.kind==='shot')){
      // Preview one flight and rebound. The solid portion follows the ball.
      const shots=path.filter(p=>p.kind==='shot');
      const flight=shots.filter(p=>p.from<=t).at(-1)||shots[0];
      const idx=path.indexOf(flight);
      const sequence=path.slice(idx,idx+2);
      const tailStart=t<shots[0].from?0:Math.max(0,t-1.52);
      ctx.save();
      for(const part of sequence){
        if(part.to<=t)continue;
        const points=[at(part,Math.max(t,part.from)),...part.points.filter(p=>p.t>t).map(p=>[p.x,p.y,p.z])];
        draw(points,null,'rgba(230,255,132,.87)',1.65,[4,5]);
      }
      const landing=flight.points.at(-1);
      if(t<flight.to+.32)disk(pixel([landing.x,landing.y]),4.2,'#d7ff5630',lime,1.5,over?1:.58);
      for(const part of path){
        if(part.from>t||part.to<tailStart||part.kind==='rest')continue;
        const keys=part.points;
        for(let i=1;i<keys.length;i++){
          const lo=Math.max(tailStart,keys[i-1].t),hi=Math.min(t,keys[i].t);
          if(hi<=lo)continue;
          ctx.globalAlpha=Math.max(.04,1-(t-hi)/1.55);
          const p=at(part,lo),q=at(part,hi);
          line(p,q,'#3b521b55',4);line(p,q,lime,2.2);
        }
      }
      ctx.restore();
    }
    const [bx,by,bz]=ball;
    const pos=pixel(ball),ground=pixel([bx,by]);
    if(!over){
      disk(ground,4.3,'#091b3490',null,1,.5);
      if(showPath&&bz>.2)draw([[bx,by,0],ball],null,'#efffa767',1,[2,3]);
    }
    const r=over?4.7+.24*bz:5.4;
    ctx.save();
    ctx.shadowColor='#ddff41aa';ctx.shadowBlur=9;
    disk(pos,r,'#d9fc36','#f8ffc3',1.1);
    ctx.restore();
    disk([pos[0]-1.6,pos[1]-1.8],1.5,'#fbffc7');
  }
  return (t,show,current)=>{
    data=current;path=data.ball_path;
    canvases.forEach((c,i)=>render(c,t,show,i===1));
  };
}
