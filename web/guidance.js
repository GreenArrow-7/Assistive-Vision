/* Turn-by-turn progress along a walking route. Pure logic: positions in, sentences out. */
(function(root){
  const rad=d=>d*Math.PI/180;
  function metres(a,b){
    const h=Math.sin(rad(b[0]-a[0])/2)**2+Math.cos(rad(a[0]))*Math.cos(rad(b[0]))*Math.sin(rad(b[1]-a[1])/2)**2;
    return 12742000*Math.asin(Math.sqrt(h));
  }
  // Distance from p to the segment ab on a local flat grid; exact enough over the tens of metres that matter here.
  function toSegment(p,a,b){
    const kx=Math.cos(rad(p[0]))*111320,ky=110540;
    const ax=(a[1]-p[1])*kx,ay=(a[0]-p[0])*ky,dx=(b[1]-a[1])*kx,dy=(b[0]-a[0])*ky,len=dx*dx+dy*dy;
    const t=len?Math.max(0,Math.min(1,-(ax*dx+ay*dy)/len)):0;
    return Math.hypot(ax+t*dx,ay+t*dy);
  }
  function offPath(p,path){
    if(path.length<2)return 0;
    let best=Infinity;for(let i=1;i<path.length;i++)best=Math.min(best,toSegment(p,path[i-1],path[i]));
    return best;
  }
  const round10=m=>Math.max(10,Math.round(m/10)*10);
  function spokenDistance(m){return m<950?`${round10(m)} metres`:`${(m/1000).toFixed(1)} kilometres`;}
  class RouteGuide{
    // approach: when a turn is announced ahead. arrive: how close counts as "at" it. off: how far from the
    // route line counts as a wrong turn, and only after `strikes` fixes in a row, because one bad fix is GPS drift.
    constructor({steps=[],path=[],name='the destination'}={},{approach=35,arrive=15,off=45,strikes=3,weak=40}={}){
      Object.assign(this,{steps,path,name,approach,arrive,off,strikes,weak});
      this.next=1;this.announced=new Set();this.misses=0;this.done=false;this.weakSaid=false;
    }
    start(){
      const s=this.steps[0];if(!s)return '';
      return s.instruction+(s.distance_m>=20?` for about ${spokenDistance(s.distance_m)}`:'')+'.';
    }
    remaining(p){
      const step=this.steps[this.next];if(!step)return 0;
      // To the next turn in a straight line, then along the route's own step lengths.
      return metres(p,[step.lat,step.lon])+this.steps.slice(this.next).reduce((sum,s)=>sum+(s.distance_m||0),0);
    }
    update({latitude,longitude,accuracy=0}){
      const events=[];if(this.done||!Number.isFinite(latitude)||!Number.isFinite(longitude))return events;
      if(accuracy>this.weak){
        // A fix this vague cannot place the user on a street: say so once and wait, never guess a turn.
        if(!this.weakSaid){this.weakSaid=true;events.push({type:'weak',text:'GPS signal is weak. Directions may lag behind where you are.'});}
        return events;
      }
      this.weakSaid=false;
      const p=[latitude,longitude],slack=Math.max(this.arrive,Math.min(accuracy,30));
      if(offPath(p,this.path)>Math.max(this.off,2*accuracy)){
        if(++this.misses>=this.strikes){this.misses=0;events.push({type:'offroute',text:'You seem to be off the route. Recalculating.'});return events;}
      }else this.misses=0;
      // A jumpy fix can skip a turn: accept the furthest of the next few steps that is within reach.
      let reached=-1;
      for(let i=this.next;i<Math.min(this.steps.length,this.next+3);i++)if(metres(p,[this.steps[i].lat,this.steps[i].lon])<=slack)reached=i;
      if(reached>=0){
        const step=this.steps[reached];this.next=reached+1;
        if(step.type==='arrive'||reached===this.steps.length-1){
          this.done=true;events.push({type:'arrive',text:`You are near ${this.name}. I cannot confirm the exact entrance.`});
        }else events.push({type:'turn',text:step.instruction+' now.'});
        return events;
      }
      const step=this.steps[this.next];if(!step)return events;
      const d=metres(p,[step.lat,step.lon]);
      if(d<=this.approach+slack&&step.type!=='arrive'&&!this.announced.has(this.next)){
        this.announced.add(this.next);
        events.push({type:'approach',text:`In about ${spokenDistance(d)}, ${step.instruction[0].toLowerCase()+step.instruction.slice(1)}.`});
      }
      return events;
    }
  }
  root.AssistiveGuidance={RouteGuide,metres,offPath,spokenDistance};
  if(typeof module!=='undefined')module.exports=root.AssistiveGuidance;
})(typeof window!=='undefined'?window:globalThis);
