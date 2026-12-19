/* One recognizer, one utterance, and one restart timer. No UI-specific logic. */
(function(root){
  // A browser lists voices by name and language only; it never says how a voice sounds. These are name
  // fragments of voices known to be female on the common platforms, best first. Nothing here is required
  // to exist: with no match the language rule applies, and after that the browser's own default voice.
  const FEMALE_VOICE_HINTS=['Aria','Jenny','Google UK English Female','Google US English','Samantha','Victoria','Zira',
    'Neerja','Heera','Sonia','Libby','Karen','Moira','Tessa','Female'];
  function pickVoice(voices,language,hints=FEMALE_VOICE_HINTS,saved=''){
    const base=String(language||'en').split('-')[0].toLowerCase();
    const usable=(voices||[]).filter(v=>String(v.lang||'').toLowerCase().startsWith(base));
    const kept=saved&&usable.find(v=>v.name===saved);
    if(kept)return kept;
    for(const hint of hints){
      const named=usable.filter(v=>String(v.name).toLowerCase().includes(hint.toLowerCase()));
      // Within one name: the app's own accent first, then the higher-quality online variant.
      if(named.length)return named.find(v=>v.lang===language)||named.find(v=>/natural|online/i.test(v.name))||named[0];
    }
    return usable.find(v=>v.lang===language&&v.localService)||usable.find(v=>v.lang===language)||null;
  }
  class SpeechManager {
    constructor({Recognition, synthesis, Utterance, onCommand=()=>{}, onState=()=>{},
      onError=()=>{}, onText=()=>{}, onEvent=()=>{}, now=()=>Date.now(), setTimer=setTimeout,
      clearTimer=clearTimeout, cooldown=650, language='en-IN', rate=1.05,
      voiceHints=FEMALE_VOICE_HINTS, voiceName='', onVoice=()=>{}, onVoices=()=>{}}={}) {
      Object.assign(this,{synthesis,Utterance,onCommand,onState,onError,onText,onEvent,now,setTimer,clearTimer,cooldown,language,rate,voiceHints,voiceName,onVoice,onVoices});
      // Browser timer functions reject an arbitrary class instance as their receiver.
      this.setTimer=(fn,ms)=>setTimer(fn,ms);this.clearTimer=id=>clearTimer(id);
      this.enabled=false; this.phase='off'; this.active=null; this.queue=[];
      this.recState='stopped'; this.resumeAt=0; this.lastText=''; this.lastEnd=-Infinity;
      this.restartTimer=null; this.stopTimer=null; this.speechTimer=null; this.serial=0;
      this.run=0; this.heard=''; this.heardAt=-Infinity;
      this.rec=Recognition?new Recognition():null;
      // Browsers fill the voice list asynchronously and fire this when they do.
      // Without it the first sentence is spoken before any voice is known, and
      // the device default (often male) is used for it.
      if(this.synthesis&&'onvoiceschanged' in this.synthesis)
        this.synthesis.onvoiceschanged=()=>{this.onVoices(this.voices());};
      if(this.rec){
        this.rec.continuous=true; this.rec.interimResults=false;
        this.rec.onstart=()=>{
          this.recState='listening';
          if(!this.enabled||this.active||this.now()<this.resumeAt) this._stopRecognition();
          else this._state();
        };
        this.rec.onresult=e=>{
          if(!this.enabled||this.recState!=='listening'||this.active||this.now()<this.resumeAt)return;
          this.netDown=false;
          // Ignore events captured before this listening session and delayed echo.
          if(e.timeStamp && this.listenStamp && e.timeStamp<this.listenStamp)return;
          for(let i=e.resultIndex??0;i<e.results.length;i++){
            if(e.results[i].isFinal===false)continue;
            const text=e.results[i][0].transcript.trim();
            if(!text)continue;
            if(this.now()-this.lastEnd<3000 && this._normal(text)===this._normal(this.lastText))continue;
            // Some Android engines deliver one final result twice.
            if(this._normal(text)===this.heard&&this.now()-this.heardAt<1000)continue;
            this.heard=this._normal(text);this.heardAt=this.now();this.run=0;
            // A command can synchronously start TTS. Never process further results then.
            this.onCommand(text);
            if(this.active||!this.enabled)break;
          }
        };
        this.rec.onend=()=>{
          this.clearTimer(this.stopTimer);this.stopTimer=null;this.recState='stopped';
          if(this.active&&!this.active.started)this._begin(this.active);
          else this._resume();
        };
        this.rec.onerror=e=>{
          if(e.error==='aborted')return;
          if(['not-allowed','service-not-allowed','audio-capture'].includes(e.error)){
            this.enabled=false;this.onError('Microphone unavailable. Enable microphone access or use the controls.','recognition');
          }else if(e.error==='network'){
            // Announced once per outage; the retry every 3 s stays silent until recognition works again.
            if(!this.netDown)this.onError('Voice recognition is unavailable online. You can use the controls.','recognition');
            this.netDown=true;this.resumeAt=this.now()+3000;
          }
          this._stopRecognition();
        };
      }
    }
    _normal(text){return text.toLowerCase().replace(/[^\p{L}\p{N} ]/gu,'').replace(/\s+/g,' ').trim();}
    _state(){
      this.phase=this.active?'speaking':!this.rec?'unavailable':!this.enabled?'off':
        this.recState==='listening'?'listening':this.recState==='faulted'?'error':'waiting';
      this.onState({microphone:!this.rec?'unavailable':!this.enabled?'off':this.active?'paused during speech':this.phase,
        tts:this.active?'speaking':'idle',enabled:this.enabled});
    }
    listen(enabled=true){
      if(enabled)this.netDown=false;
      this.enabled=!!enabled&&!!this.rec;
      if(!enabled){this.clearTimer(this.restartTimer);this.restartTimer=null;this._stopRecognition();}
      else this._resume();
      this._state();
    }
    _resume(){
      this.clearTimer(this.restartTimer);this.restartTimer=null;
      this._state();
      // Our utterance completion and cooldown own this transition. Native speaking
      // can remain true inside onend and would strand the session without a timer.
      if(!this.enabled||!this.rec||this.active||this.recState!=='stopped')return;
      const delay=Math.max(0,this.resumeAt-this.now());
      if(delay){this.restartTimer=this.setTimer(()=>{this.restartTimer=null;this._resume();},delay);return;}
      try{
        this.recState='starting'; this.rec.lang=this.language;
        this.listenStamp=typeof performance!=='undefined'?performance.now():0;
        this.rec.start();
      }catch(e){
        this.recState='stopped';
        if(e.name==='InvalidStateError'){
          // Some engines dispatch end before releasing their previous session.
          this.resumeAt=this.now()+500;
          this.restartTimer=this.setTimer(()=>this._resume(),500);
        }else{
          this.enabled=false;
          this.onError('Voice activation needs a tap in this browser. Use Enable voice or Start scanning.','recognition');
        }
      }
      this._state();
    }
    _stopRecognition(){
      this.clearTimer(this.restartTimer);this.restartTimer=null;
      if(!this.rec||['stopped','stopping','faulted'].includes(this.recState))return;
      this.clearTimer(this.stopTimer);
      this.recState='stopping';
      // Watchdog is recovery only; normal sequencing waits for recognition.onend.
      this.stopTimer=this.setTimer(()=>{
        if(this.recState!=='stopping')return;
        this.recState='faulted';
        this.onError('Waiting for the microphone to finish stopping. You can use the controls.','recognition');
        if(this.active&&!this.active.started)this._begin(this.active);
        this._state();
      },2000);
      try{this.rec.abort();}catch(e){this.recState='stopped';this.clearTimer(this.stopTimer);}
    }
    cancel(){
      for(const waiting of this.queue)this.onEvent(waiting,'discarded');
      this.queue=[];const old=this.active;this.active=null;this.serial++;
      if(old)this.onEvent(old,'interrupted');
      this.clearTimer(this.speechTimer);this.speechTimer=null;
      if(old?.utterance){old.utterance.onend=null;old.utterance.onerror=null;}
      this.synthesis?.cancel();
      if(old){this.lastEnd=this.now();this.resumeAt=this.now()+this.cooldown;old.onDone?.(false);}
      this._resume();
    }
    // A change of task drops what was waiting; a critical warning being spoken finishes first.
    clear(){
      if(this.active?.priority!==0){this.cancel();return;}
      const dropped=this.queue.filter(x=>x.priority>0);this.queue=this.queue.filter(x=>x.priority===0);
      for(const x of dropped){this.onEvent(x,'discarded');x.onDone?.(false);}
    }
    // The microphone is paused during speech. After four items without a break, routine detections wait
    // long enough for the user to say Stop. Critical warnings and requested answers never wait.
    needsGap(){return this.enabled&&!this.netDown&&this.run>=4&&!this.active&&this.now()<this.lastEnd+this.cooldown+1800;}
    say(text,options={}){
      if(this.active?.priority===0){
        // A response never cuts a critical warning: it waits behind it and replaces older queued responses.
        const dropped=this.queue.filter(x=>x.priority>0);this.queue=this.queue.filter(x=>x.priority===0);
        dropped.forEach(x=>x.onDone?.(false));
      }else this.cancel();
      return this.enqueue({text,priority:1,expiresAt:Infinity,...options});
    }
    enqueue(item){
      if(!item.text)return false;
      item={priority:3,key:item.text,expiresAt:this.now()+5000,...item};
      if(!this.active&&this.now()>=this.lastEnd+this.cooldown+1800)this.run=0;
      if(this.active?.key===item.key||this.queue.some(x=>x.key===item.key))return false;
      if(this.active&&item.priority<this.active.priority){
        this.cancel();
      }
      // Keep only the newest normal observation. Critical/search can coexist briefly.
      if(item.priority>=3)this.queue=this.queue.filter(x=>x.priority<3);
      this.queue.push(item);this.queue.sort((a,b)=>a.priority-b.priority);
      for(const dropped of this.queue.splice(3))dropped.onDone?.(false);
      this._drain();return true;
    }
    prune(){
      this.queue=this.queue.filter(x=>{
        const why=x.expiresAt<this.now()?'discarded as stale':x.valid&&!x.valid()?'discarded, no longer current':'';
        if(why)this.onEvent(x,why);
        return !why;
      });
      // A sentence already being spoken finishes; mode changes and Stop call cancel() directly.
      if(this.active?.priority>0&&!this.active.started&&this.active.valid&&!this.active.valid())this.cancel();
    }
    _drain(){
      if(this.active)return;
      this.prune();const item=this.queue.shift();if(!item){this._resume();return;}
      item.id=++this.serial;this.active=item;
      this._stopRecognition();this._state();
      if(this.recState==='stopped'||this.recState==='faulted'||!this.rec)this._begin(item);
    }
    allVoices(){return this.synthesis?.getVoices?.()||[];}
    voices(){
      const base=String(this.language||'en').split('-')[0].toLowerCase();
      return (this.synthesis?.getVoices?.()||[]).filter(v=>String(v.lang||'').toLowerCase().startsWith(base));
    }
    _begin(item){
      if(this.active!==item||item.started)return;
      if(item.valid&&!item.valid()){item.outcome='discarded, no longer current';this._finish(item,false);return;}
      item.started=true;this.onText(item.text);this.lastText=item.text;
      if(!this.synthesis||!this.Utterance){item.outcome='shown on screen only';item.onStart?.();this._finish(item,true);return;}
      try{
        const u=new this.Utterance(item.text);item.utterance=u;u.rate=this.rate;u.lang=this.language;
        // Chosen again for each utterance: browsers fill the voice list late, and a remembered voice can be uninstalled.
        u.voice=pickVoice(this.synthesis.getVoices?.()||[],this.language,this.voiceHints,this.voiceName);
        if(u.voice&&u.voice.name!==this.voiceName){this.voiceName=u.voice.name;this.onVoice(u.voice.name);}
        u.onstart=()=>{if(this.active!==item)return;this.onEvent(item,'announcing');item.onStart?.();};
        u.onend=()=>this._finish(item,true);
        u.onerror=()=>{if(this.active===item)this.onError('Speech output unavailable. The message is shown on screen.');this._finish(item,false);};
        this.speechTimer=this.setTimer(()=>{
          if(this.active!==item)return;
          u.onend=null;u.onerror=null;this.synthesis.cancel();
          this.onError('Speech output timed out.');this._finish(item,false);
        },Math.max(8000,Math.min(45000,item.text.length*110)));
        this.synthesis.speak(u);
      }catch(e){this.onError('Speech output unavailable.');this._finish(item,false);}
    }
    _finish(item,completed){
      if(this.active!==item)return;
      this.clearTimer(this.speechTimer);this.speechTimer=null;
      this.active=null;this.lastEnd=this.now();this.resumeAt=this.now()+this.cooldown;
      if(completed)this.run++;
      this.onEvent(item,item.outcome||(completed?'announced':'failed'));
      item.onDone?.(completed);this._state();this._drain();
    }
    stop(){this.listen(false);this.cancel();}
  }
  root.AssistiveSpeech={SpeechManager,pickVoice,FEMALE_VOICE_HINTS};
  if(typeof module!=='undefined')module.exports=root.AssistiveSpeech;
})(typeof window!=='undefined'?window:globalThis);
