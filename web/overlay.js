/* Draws what the server returned over the whole camera picture. No inference and no state. */
(function(root){
  // The picture uses object-fit: contain, so this one transform covers scaling and letterboxing.
  function fit(frame,view){
    const scale=Math.min(view.w/frame.w,view.h/frame.h);
    return {scale,x:(view.w-frame.w*scale)/2,y:(view.h-frame.h*scale)/2,w:frame.w*scale,h:frame.h*scale};
  }
  const point=(f,[x,y])=>[f.x+x*f.scale,f.y+y*f.scale];
  const side=d=>/left/.test(d||'')?'LEFT':/right/.test(d||'')?'RIGHT':'CENTER';
  const short=label=>/cannot reliably tell/.test(label)?'stairs (direction unverified)':String(label);
  const STYLE={object:{color:'#8cc8ff',width:2},text:{color:'#ffd60a',width:3},hazard:{color:'#ff6258',width:4,double:true},
    target:{color:'#fff',width:5,halo:'#ffd60a'}};
  function caption(it,role){
    const steps=it.kind!=='text'&&it.steps?(it.steps>30?' far':` ~${it.steps} st`):'',candidate=it.confirmed===false;
    const head=role==='target'?(candidate?'TARGET? ':'TARGET '):role==='hazard'?(it.critical?'!! ':'! '):role==='text'?'TEXT ':'';
    return `${head}${short(it.label).slice(0,24)}${candidate&&role!=='target'?'?':''} · ${side(it.direction)}${steps}`;
  }
  // A label stays inside the canvas and moves the shortest way, up first, to clear the labels already placed.
  function place(wanted,size,taken,view){
    const x=Math.max(0,Math.min(view.w-size.w,wanted.x));let y=Math.max(0,Math.min(view.h-size.h,wanted.y));
    const clash=at=>taken.some(r=>x<r.x+r.w&&r.x<x+size.w&&at<r.y+r.h&&r.y<at+size.h),start=y;
    for(let i=1;i<=24&&clash(y);i++)y=Math.max(0,Math.min(view.h-size.h,start+(i%2?-1:1)*Math.ceil(i/2)*(size.h+2)));
    const box={x,y,w:size.w,h:size.h};taken.push(box);return box;
  }
  function paint(canvas,data,{width,height,dpr=1}){
    const W=Math.round(width*dpr),H=Math.round(height*dpr);
    if(canvas.width!==W)canvas.width=W;
    if(canvas.height!==H)canvas.height=H;
    const ctx=canvas.getContext('2d');
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
    if(!data)return;
    const f=fit(data.frame,{w:width,h:height});
    ctx.strokeStyle='rgba(255,255,255,.22)';ctx.lineWidth=1;ctx.setLineDash([3,7]);
    for(const third of [1,2]){ctx.beginPath();ctx.moveTo(f.x+f.w*third/3,f.y);ctx.lineTo(f.x+f.w*third/3,f.y+f.h);ctx.stroke();}
    ctx.setLineDash([]);
    const outline=it=>{
      const corners=it.quad||[[it.box[0],it.box[1]],[it.box[2],it.box[1]],[it.box[2],it.box[3]],[it.box[0],it.box[3]]];
      const pts=corners.map(p=>point(f,p));
      ctx.beginPath();pts.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();return pts;
    };
    for(const region of data.regions||[]){
      outline(region);ctx.strokeStyle='#d6d6d6';ctx.lineWidth=1.5;ctx.setLineDash([2,4]);ctx.stroke();ctx.setLineDash([]);
    }
    const order={object:0,text:1,hazard:2,target:3},labels=[];
    for(const {it,role} of [...data.items].sort((a,b)=>order[a.role]-order[b.role])){
      const s=STYLE[role],pts=outline(it);
      ctx.globalAlpha=it.outdated?.45:1;ctx.setLineDash(it.confirmed===false||it.outdated?[8,6]:[]);
      if(s.halo||s.double){ctx.strokeStyle=s.halo||'#000';ctx.lineWidth=s.width+5;ctx.stroke();}
      ctx.strokeStyle=s.color;ctx.lineWidth=s.width;ctx.stroke();
      if(s.double){ctx.strokeStyle='#000';ctx.lineWidth=1;ctx.stroke();}
      labels.push({it,role,x:Math.min(...pts.map(p=>p[0])),y:Math.min(...pts.map(p=>p[1]))});
    }
    ctx.setLineDash([]);
    const taken=[];
    for(const {it,role,x,y} of labels.reverse()){
      const size=role==='target'?15:13,text=caption(it,role)+(it.outdated?' · older':'');
      ctx.globalAlpha=it.outdated?.6:1;ctx.font=`700 ${size}px system-ui,sans-serif`;
      const box=place({x,y:y-size-10},{w:Math.min(width,ctx.measureText(text).width+12),h:size+8},taken,{w:width,h:height});
      ctx.fillStyle=role==='target'?'#ffd60a':STYLE[role].color;ctx.fillRect(box.x,box.y,box.w,box.h);
      ctx.fillStyle='#000';ctx.fillText(text,box.x+6,box.y+size+2,Math.max(1,box.w-10));
    }
    ctx.globalAlpha=1;
  }
  // The straightened crop, redrawn in the browser from the corners the server cropped with (TL, TR, BR, BL).
  function straighten(doc,source,quad,frame){
    const scale=source.width/frame.w,[a,b,,d]=quad.map(p=>p.map(v=>v*scale));
    const across=Math.hypot(b[0]-a[0],b[1]-a[1]),down=Math.hypot(d[0]-a[0],d[1]-a[1]);
    if(across<4||down<4)return null;
    const ux=(b[0]-a[0])/across,uy=(b[1]-a[1])/across,vx=(d[0]-a[0])/down,vy=(d[1]-a[1])/down,det=ux*vy-uy*vx;
    if(Math.abs(det)<.1)return null;
    const out=doc.createElement('canvas');out.width=Math.round(across);out.height=Math.round(down);
    const ctx=out.getContext('2d');
    ctx.setTransform(vy/det,-uy/det,-vx/det,ux/det,-(vy*a[0]-vx*a[1])/det,-(ux*a[1]-uy*a[0])/det);
    ctx.drawImage(source,0,0);return out;
  }
  root.AssistiveOverlay={fit,point,side,short,caption,place,paint,straighten};
  if(typeof module!=='undefined')module.exports=root.AssistiveOverlay;
})(typeof window!=='undefined'?window:globalThis);
