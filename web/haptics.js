/* Optional vibration cues. Never the only channel: every cue accompanies speech or screen-reader text. */
(function(root){
  // Distinct by rhythm, not only by length, so they can be told apart in a pocket.
  const PATTERNS={tap:[15],command:[25,40,25],found:[60,50,60,50,60],warning:[200,80,200,80,200],turn:[120,80,40],error:[400]};
  // Shortest allowed gap between two cues of the same kind (ms): a hazard that stays in view must not buzz continuously.
  const GAPS={tap:80,command:400,found:1500,warning:2500,turn:3000,error:2000};
  class Haptics{
    constructor({vibrate=null,now=()=>Date.now(),enabled=true}={}){
      // Browsers reject an unbound navigator.vibrate, so the caller passes a bound function or nothing (iOS Safari has none).
      Object.assign(this,{vibrate,now,enabled});this.last={};
    }
    get supported(){return typeof this.vibrate==='function';}
    fire(kind){
      if(!this.enabled||!this.supported||!PATTERNS[kind])return false;
      const t=this.now();if(t-(this.last[kind]??-Infinity)<GAPS[kind])return false;
      this.last[kind]=t;
      try{return this.vibrate(PATTERNS[kind])!==false;}catch(e){return false;}
    }
  }
  root.AssistiveHaptics={Haptics,PATTERNS,GAPS};
  if(typeof module!=='undefined')module.exports=root.AssistiveHaptics;
})(typeof window!=='undefined'?window:globalThis);
