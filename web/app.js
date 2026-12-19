'use strict';
const $=id=>document.getElementById(id);
const video=$('video'),overlay=$('overlay'),resultsEl=$('results');
const workflow=new AssistiveWorkflow.Workflow();
const {DetectionMemory,LatestLane,describe,textIsImportant,mapsUrl,locate,framePosition}=AssistiveRealtime;
const {RouteGuide,spokenDistance}=AssistiveGuidance;
const Assist=AssistiveAssist,Overlay=AssistiveOverlay,trace=new AssistiveDiagnostics.Trace();
// Preferences live on this device only: nothing about the user is sent to the server.
const prefs=(()=>{try{return JSON.parse(localStorage.getItem('nx_prefs'))||{};}catch{return {};}})();
const savePrefs=()=>{try{localStorage.setItem('nx_prefs',JSON.stringify(prefs));}catch{}};
// Chrome refuses (and logs) a vibration requested before the first touch, so none is attempted until then.
const haptics=new AssistiveHaptics.Haptics({enabled:prefs.haptics!==false,
  vibrate:navigator.vibrate?pattern=>navigator.userActivation&&!navigator.userActivation.hasBeenActive?false:navigator.vibrate(pattern):null});
const options={frame_interval:350,ocr_interval_ms:2000,tts_cooldown_ms:650,detection_ttl_ms:6500,
  max_missed_frames:3,max_result_age_ms:4500,location_timeout_ms:8000,tts_rate:1.05,language:'en-IN'};
const state={phase:'IDLE',camera:'off',audio:{microphone:'off',tts:'idle',enabled:false},
  ready:false,live:false,muted:false,hazOnly:false,objectStatus:'idle',textStatus:'idle',
  lastSpeech:'',cache:{objects:null,text:null},searchStarted:0,searchMissSpoken:false,searchFound:false,speechFailed:false,
  summary:null,routeSpeech:'',mapUrl:null,mapsAsked:0,waiting:false,closed:false,
  // searchName: what a fuzzy or meaning-based search is called aloud. searchHint: the other way to look for it.
  searchName:'',searchHint:'',interpreting:false,reading:null,
  route:null,guide:null,guideWatch:null,lastFix:null,fixAt:0,rerouteAt:0,guideText:'',navSeq:0,nav:{status:'',name:''},askDest:false,
  // What the last answers were about: used by repeat, "where is it" and the panels. Kept in memory only.
  readMode:false,readView:null,lastReading:'',lastScene:'',lastAnswer:null,ambient:false,referents:[],choice:null,
  introducing:false,technical:false,limits:'',limitsSaid:'',interrupted:null,answers:0,alert:null,
  // Connection health, per lane.
  lost:false,failures:{objects:0,text:0},lastOk:{objects:0,text:0},late:0,busy:0,
  // Demo mode (server DEMO_MODE=true): recorded scenes replace the camera and are always labelled.
  demo:false,scenes:[],demoStarted:0,sceneShown:-1};
let session='',devicePitch=0,viewShape='',cameraPromise=null,healthPromise=null;
let VFOV=Number((()=>{try{return localStorage.getItem('av_vfov');}catch{return 0;}})())||0;
const memory=new DetectionMemory();
const notices=new Map();
const speech=new AssistiveSpeech.SpeechManager({
  Recognition:window.SpeechRecognition||window.webkitSpeechRecognition,
  synthesis:window.speechSynthesis,Utterance:window.SpeechSynthesisUtterance,
  onCommand:handleCommand,
  // The voice that was picked is remembered, so it stays the same voice from visit to visit.
  voiceName:prefs.voicePick||prefs.voice||'',
  // prefs.voicePick is the user's own choice and is never overwritten; prefs.voice only
  // remembers what the automatic rule picked, so the voice stays the same between visits.
  onVoice:name=>{if(!prefs.voicePick){prefs.voice=name;savePrefs();}},
  onVoices:()=>fillVoices(),
  onState:value=>{state.audio=value;updateStatus();},
  onText:text=>{state.lastSpeech=text;state.ambient=/^(track|notice)-/.test(speech.active?.key||'');show(text,false);},
  onEvent:(item,outcome)=>trace.output(item,outcome),
  // When speech output fails, the message itself (not the error) goes to the screen-reader region.
  // A microphone problem is voiced by the app, so it is not sent to the screen reader as well unless muted.
  onError:(text,source)=>{const mic=source==='recognition';if(!mic)state.speechFailed=true;haptics.fire('error');
    show(mic?text:state.lastSpeech,!mic||state.muted);setStatus(text,'err');
    if($('gate')){$('gateHint').hidden=false;$('gateChip').hidden=false;
      $('gateChip').textContent=mic?'Voice input unavailable. Use controls.':'Voice output unavailable. Text is on screen.';}
    if($('gate'))$('gateHint').textContent=(mic?'':state.lastSpeech+' ')+text+' Use Start Nexora to continue.';
    if(mic&&!state.muted)speech.enqueue({text,key:'microphone-error',priority:1});},
});
// #transcript is plain visible text. #srLive is the one live region and is filled only when the app
// is not voicing the message itself (muted, or speech output failed), so nothing is announced twice.
function show(text,live){$('transcript').textContent=text;$('srLive').textContent=live?text:'';}
function say(text,opts={}){
  if(state.muted){state.lastSpeech=text;state.ambient=false;show(text,true);trace.output({...opts,text},'suppressed, sound is off');opts.onDone?.(false);return;}
  speech.say(text,opts);
}
// A reply the user asked for. Repeat returns to it, and "it" refers to its subjects.
function answer(text,{kind='answer',subjects=null,...opts}={}){
  state.lastAnswer={text,at:Date.now()};
  if(subjects)state.referents=subjects.map(label=>({label,at:Date.now()}));
  say(text,{key:`${kind}-${++state.answers}`,...opts});
}
function notice(key,text,period=30000){
  // A condition that has not changed earns less and less airtime: a server that stays down
  // repeated itself every 30s forever, which is most of what made the assistant feel noisy.
  const seen=notices.get(key);
  if(seen&&Date.now()-seen.at<Math.min(seen.period*2,240000))return;
  notices.set(key,{at:Date.now(),period:seen?Math.min(seen.period*2,240000):period});
  if(state.muted){show(text,true);return;}
  speech.enqueue({key:'notice-'+key,text,priority:1,expiresAt:Date.now()+5000});
}
function setStatus(text,kind=''){const el=$('status');el.className=kind;el.querySelector('span').textContent=text;}
function updateStatus(){
  const cameraOn=!!video.srcObject?.getTracks().some(t=>t.readyState==='live');
  state.camera=state.demo&&state.live?'not used (demo, recorded scenes)':cameraOn?'on':state.phase==='STARTING_SCAN'?'starting':'off';
  // Written only on change: the 250 ms refresh must not replace text under a screen-reader cursor.
  const put=(el,text)=>{if(el.textContent!==text)el.textContent=text;};
  put($('componentStatus'),`Camera: ${state.camera}. Microphone: ${state.audio.microphone}. Detection: ${state.objectStatus}. OCR: ${state.textStatus}. TTS: ${state.audio.tts}.`);
  put($('enableVoice'),state.audio.enabled?'Disable voice commands':'Enable voice commands');
  put($('voiceBtn').querySelector('span'),!state.audio.enabled?'Voice off':'Voice on'+(state.audio.tts==='speaking'?', speaking':state.audio.microphone==='listening'?', listening':''));
  // Written only on change, like the texts above.
  if(state.voicePressed!==state.audio.enabled){state.voicePressed=state.audio.enabled;$('voiceBtn').setAttribute('aria-pressed',state.audio.enabled);}
  $('voiceBtn').classList.toggle('listening',state.audio.microphone==='listening');
  put($('liveBtn').querySelector('span'),state.live?'Stop scanning':'Start scanning');
  $('liveBtn').classList.toggle('on',state.live);
  const mode=state.phase==='STARTING_SCAN'?'Starting camera':state.phase==='ERROR'?'Visual assistance unavailable':state.phase==='ENVIRONMENT_SCAN'?'Environmental scan':
    state.live?(state.demo?'Demo mode · ':'')+(workflow.mode==='SEARCH'?'Find mode':state.demo?'recorded scenes':'Live monitoring'):'';
  if(mode)put($('modeStatus'),mode);
  const alert=state.alert&&Date.now()<state.alert.until?state.alert:null,avatar=avatarState(alert),banner=$('alertBanner');
  if($('page').dataset.avatar!==avatar)$('page').dataset.avatar=avatar;
  put(banner,alert?alert.text:'');banner.hidden=!alert;if(alert)banner.dataset.level=alert.critical?'critical':'high';
  renderPanels();
}
// The banner is large print for a glance: what and where, in a few words. The whole sentence is spoken and in the transcript.
function alertWords(item){
  const what=String(item.label).split(',')[0],where=String(item.direction||'').replace(/^straight /,'');
  return (what.charAt(0).toUpperCase()+what.slice(1)+' '+where).trim();
}
// What the assistant's avatar shows. Every input is state the app's own logic set; nothing here starts or fakes activity.
function avatarState(alert){
  if(alert)return alert.critical?'critical':'high';
  if(state.phase==='ERROR'||state.lost)return 'error';
  if(state.audio.tts==='speaking')return 'speaking';
  if(state.interpreting||/^(Getting your location|Finding a route)$/.test(state.nav.status))return 'thinking';
  if(state.live||state.phase==='STARTING_SCAN')return 'observing';
  return state.audio.microphone==='listening'?'listening':'idle';
}
const sceneNow=()=>state.scenes[state.sceneShown];
const simulatedPrefix=()=>state.demo&&sceneNow()?.simulated?'Simulated. ':'';
async function loadDemo(){
  const r=await fetch('/api/demo/scenes',{signal:AbortSignal.timeout(5000)});const d=await r.json();
  // Preload the pictures so the first frame of each scene lines up with its overlay.
  state.scenes=(d.scenes||[]).map(s=>({...s,img:Object.assign(document.createElement('img'),{src:s.image})}));
  state.demo=state.scenes.length>0;
}
const configReady=fetch('/api/config',{signal:AbortSignal.timeout(5000)}).then(r=>r.json()).then(c=>{
  Object.assign(options,c);speech.cooldown=options.tts_cooldown_ms;speech.rate=prefs.rate||options.tts_rate;speech.language=options.language;
  memory.ttl=options.detection_ttl_ms;memory.maxMisses=options.max_missed_frames;
}).catch(()=>{});
function reveal(){
  const gate=$('gate'),opening=!state.revealed;
  gate?.remove();$('app').style.visibility='visible';state.closed=false;state.revealed=true;state.introducing=false;
  // Focus would otherwise fall to the document when the welcome screen is removed.
  if(opening)$(state.technical?'techTitle':'modeStatus').focus?.();
}
function clearView(lane){
  if(lane){state.cache[lane]=null;memory.hide(lane);}else{state.cache={objects:null,text:null};memory.hide('objects');memory.hide('text');}
  drawCurrent();
}
function drawCurrent(){
  const now=Date.now();memory.expire(now);speech.prune();
  for(const lane of ['objects','text'])if(state.cache[lane]&&now-state.cache[lane].captured>options.detection_ttl_ms){state.cache[lane]=null;memory.hide(lane);}
  const observations=Object.values(state.cache).filter(Boolean);
  if(!observations.length){render(null);return;}
  const frame=observations.at(-1).frame;
  const current={frame,objects:[],hazards:[],texts:[],symbols:[],regions:[],match:null};
  for(const observation of observations){
    current.symbols.push(...observation.symbols); // the server's sign reading of this frame; named, not spoken
    if(state.technical||state.readMode)current.regions.push(...observation.regions||[]);
    const outdated=now-observation.captured>3000;
    for(const t of observation.tracks){
      if(!memory.valid(t,t.version,now))continue;
      const it={...t.item,confirmed:t.stable,outdated};
      current[it.kind==='text'?'texts':it.kind==='hazard'?'hazards':'objects'].push(it);
      if(workflow.mode==='SEARCH'&&workflow.query&&t.searchMatch===workflow.query){current.match=it;it.matchType=t.matchType;}
    }
  }
  render(current);
}
async function startCamera(generation){
  if(video.srcObject?.getTracks().some(t=>t.readyState==='live'))return true;
  // Reuse a pending permission request. Obsolete streams are stopped before use.
  if(cameraPromise){await cameraPromise;if(generation!==workflow.generation)return false;return startCamera(generation);}
  cameraPromise=(async()=>{
    if(!navigator.mediaDevices?.getUserMedia)throw Object.assign(new Error('Camera access requires HTTPS or localhost.'),{name:'InsecureContext'});
    // The permission prompt waits on the person, so it has no deadline; a spoken hint explains the silence.
    const hint=setTimeout(()=>{if(generation===workflow.generation)notice('camera-permission','Waiting for camera permission. Choose Allow in the browser prompt.');},6000);
    let stream;
    try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}},audio:false});}
    finally{clearTimeout(hint);}
    if(generation!==workflow.generation){stream.getTracks().forEach(t=>t.stop());return false;}
    video.srcObject=stream;
    await new Promise((resolve,reject)=>{
      const done=()=>{clearTimeout(timer);video.removeEventListener('loadedmetadata',done);resolve();};
      const timer=setTimeout(()=>{video.removeEventListener('loadedmetadata',done);reject(new Error('Camera startup timed out.'));},8000);
      video.addEventListener('loadedmetadata',done,{once:true});if(video.readyState>=1)done();
    });
    if(generation!==workflow.generation){stream.getTracks().forEach(t=>t.stop());return false;}
    await deadline(video.play(),4000);
    for(const track of stream.getTracks())track.onended=()=>{
      if(!state.live)return;
      // Phones end the camera when the screen locks or the app is left: that resumes by itself.
      if(document.hidden){state.interrupted={mode:workflow.mode,query:workflow.query};stopResources();state.phase='IDLE';}
      else{stopResources();state.phase='ERROR';notice('camera-ended','Camera disconnected. '+(speech.enabled?'Say':'Press')+' start scanning to retry.');}
      updateStatus();
    };
    return true;
  })();
  try{return await cameraPromise;}finally{cameraPromise=null;}
}
function stopResources(){
  state.live=false;objectLane.stop();textLane.stop();state.summary=null;
  video.srcObject?.getTracks().forEach(t=>{t.onended=null;t.stop();});video.srcObject=null;
  state.objectStatus='idle';state.textStatus='idle';memory.clear();clearView();state.reading=null;
  state.lost=false;state.failures={objects:0,text:0};state.lastOk={objects:0,text:0};state.late=0;state.busy=0;
  setStatus(state.ready?'Ready':'Waiting for the vision system',state.ready?'ok':'busy');
  state.sceneShown=-1;$('demoImage').hidden=true;$('demoBanner').hidden=true;
}
async function checkHealth(){
  if(healthPromise)return healthPromise;
  healthPromise=(async()=>{
    try{
      const response=await fetch('/api/health',{signal:AbortSignal.timeout(5000)});const h=await response.json();
      state.ready=!!h.ready;state.schema=h.object_schema;state.limits=h.ready&&!h.demo?limitations(h):'';
      if(h.demo&&!state.demo)await loadDemo();
      // While a scan is starting, selectMode reports the not-ready state itself, so it is not said twice.
      if(!state.ready){state.waiting=true;if(state.phase!=='STARTING_SCAN')notice('models',h.error?'Vision models unavailable. Retrying automatically.':'Vision models are loading. Scanning will resume automatically.');return false;}
      // The promised automatic start is announced, so the wait never ends in silence.
      if(state.waiting&&state.live)notice('ready','The vision system is ready. Scanning has started.',0);
      state.waiting=false;return true;
    }catch(e){state.ready=false;state.waiting=true;if(!state.lost)notice('server','Vision server unavailable. Retrying automatically.');return false;}
    finally{healthPromise=null;}
  })();return healthPromise;
}
function limitations(h){
  const broken=h.components||{},roster=h.providers;
  if(broken.objects)return 'Object detection is unavailable, so obstacle warnings will not work.';
  if(broken.ocr)return 'Text recognition is unavailable, so I cannot read text.';
  if(roster&&!roster.some(p=>p.id==='assistive'&&p.schema&&!p.error))return 'The indoor detection model is not loaded, so I cannot detect doors, stairs or dustbins.';
  if(roster&&!roster.some(p=>p.id==='general'&&p.schema&&!p.error))return 'The general detection model is not loaded, so I cannot detect vehicles.';
  return '';
}
// Separate capture surfaces: simultaneous toBlob calls never redraw the same canvas.
const canvases={objects:document.createElement('canvas'),text:document.createElement('canvas')};
async function captureDemo(lane){
  // The client picks the scene by time and pins it in the request, so the picture on
  // screen and the recorded detections always belong to the same scene.
  const seconds=state.scenes[0].seconds||8;
  const i=Math.floor((Date.now()-state.demoStarted)/(seconds*1000))%state.scenes.length,scene=state.scenes[i];
  const shape='demo:'+i;
  if(viewShape&&shape!==viewShape){memory.clear();clearView();}
  viewShape=shape;
  if(state.sceneShown!==i){
    state.sceneShown=i;const el=$('demoImage');el.src=scene.image;el.hidden=false;
    const banner=$('demoBanner');banner.hidden=false;
    banner.textContent=`DEMO MODE · recorded scene ${i+1} of ${state.scenes.length}${scene.simulated?' · SIMULATED':''} · ${scene.description}`;
  }
  const w=scene.img.naturalWidth||720,h=scene.img.naturalHeight||960;
  const canvas=canvases[lane],scale=Math.min(1,960/Math.max(w,h));
  canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
  canvas.getContext('2d').drawImage(scene.img,0,0,canvas.width,canvas.height);
  const captured=Date.now();
  const blob=await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(new Error('Frame capture failed')),'image/jpeg',.85));
  return {blob,captured,shape,scene:i,source:{w,h},sent:{w:canvas.width,h:canvas.height}};
}
async function capture(lane){
  if(state.demo)return captureDemo(lane);
  const w=video.videoWidth,h=video.videoHeight;if(!w||!h)throw new Error('Camera not ready');
  const shape=w+':'+h;
  if(viewShape&&shape!==viewShape){memory.clear();clearView();}
  viewShape=shape;
  const canvas=canvases[lane],scale=Math.min(1,960/Math.max(w,h));
  canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
  canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
  const captured=Date.now();
  const blob=await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(new Error('Frame capture failed')),'image/jpeg',.85));
  return {blob,captured,shape,source:{w,h},sent:{w:canvas.width,h:canvas.height}};
}
async function analyzeLane(lane,{signal,current}){
  const generation=workflow.generation;
  const status=lane==='objects'?'objectStatus':'textStatus';
  if(!state.live||document.hidden)return;
  if(!state.ready&&!await checkHealth()){state[status]='unavailable';updateStatus();return;}
  if(!current()||generation!==workflow.generation)return;
  const frame=await capture(lane);if(!current()||generation!==workflow.generation)return;
  state[status]='processing';updateStatus();
  const fd=new FormData();fd.append('frame',frame.blob,'frame.jpg');fd.append('component',lane);
  fd.append('keyword',workflow.query);fd.append('mode','single');fd.append('session',session);
  fd.append('pitch',String(devicePitch));if(VFOV)fd.append('vfov',String(VFOV));
  if(frame.scene!==undefined)fd.append('scene',String(frame.scene));
  const controller=new AbortController();const abort=()=>controller.abort();signal.addEventListener('abort',abort,{once:true});
  const timeout=setTimeout(abort,15000);
  const seen={source:frame.source,sent:frame.sent,bytes:frame.blob.size,pitch:devicePitch};
  if(!trace.lanes[lane])trace.lane(lane,{...seen,result:'waiting'},true);
  try{
    let response,d;
    try{response=await fetch('/api/detect/'+lane,{method:'POST',body:fd,signal:controller.signal});d=await response.json();}
    catch(e){throw Object.assign(new Error('Vision server unreachable'),{gone:true});}   // no answer, or a tunnel error page
    if(!current()||generation!==workflow.generation||document.hidden)return;
    const roundtrip=Date.now()-frame.captured;
    if(!response.ok){
      if(response.status===503&&d.busy){
        trace.lane(lane,{...seen,roundtrip,result:'busy, retrying'},true);state[status]='waiting for the server';
        if(++state.busy>=10)notice('busy','The detection server is busy. Results are delayed.');
        return;
      }
      if(response.status===503)state.ready=false;
      throw Object.assign(new Error(d.error||'Vision request failed'),{gone:response.status>=502&&!d.error});
    }
    answered(lane);
    const stale=roundtrip>options.max_result_age_ms||frame.shape!==viewShape,broken=!!d.component_errors?.length;
    if(trace.enabled)trace.lane(lane,{...seen,roundtrip,result:broken?'failed':stale?'discarded as stale':'received',pipeline:d.pipeline,timings:d.timings_ms,server:d.ms,
      items:(lane==='objects'?[...d.hazards,...d.objects]:d.texts).map(i=>({label:i.label,conf:i.conf,angle:i.angle,box:i.box,steps:i.steps,direction:i.direction,frameW:d.frame.w}))},true);
    if(stale){
      clearView(lane);state[status]='waiting for current frame';
      if(lane==='objects'&&++state.late>=4)notice('slow','Detection is running slowly. Older results are discarded, so warnings may be missed.');
      return;
    }
    if(broken){
      clearView(lane);state[status]='unavailable';notice('component-'+lane,d.component_errors.join(' '));
      if(lane==='text'&&state.reading&&frame.captured>=state.reading.started)finishReading([],'failed');
      return;
    }
    if(lane==='objects')state.late=0;
    const regions=lane==='text'?d.pipeline?.text?.regions||[]:[];
    if(lane==='text'&&state.technical)showCrops(regions,d.frame);
    // Hazards are tracked and announced before plain objects, closest first.
    const items=lane==='objects'?[...d.hazards].sort((a,b)=>(a.steps||99)-(b.steps||99)).concat(d.objects):d.texts;
    const tracks=memory.update(lane,items,d.frame,Date.now(),frame.captured);
    state.cache[lane]={tracks,regions,symbols:d.symbols||[],frame:d.frame,captured:frame.captured};state[status]='active';
    for(const t of tracks){
      // exact, alternative or related: the grade travels with the track, so a clinic is never announced as the hospital.
      if(d.match&&t.item.label===d.match.label&&t.item.box.every((x,i)=>x===d.match.box[i])){t.searchMatch=workflow.query;t.matchType=d.match_type||'exact';t.matchAs=d.match_label||'';}
      else if(workflow.mode==='SEARCH')t.searchMatch=null;
      // A found target that moves to another third of the picture is worth one more sentence.
      if(workflow.mode==='SEARCH'&&t.searchMatch&&t.searchSpoken===workflow.query){
        state.searchSeen=Date.now();
        if(t.searchDir!==undefined&&t.searchDir!==t.item.direction&&Date.now()-(t.searchAt||0)>=memory.minRepeat)t.searchSpoken=null;
      }
      announceTrack(t);
    }
    if(lane==='text'&&workflow.mode==='SEARCH'&&workflow.query&&!state.searchMissSpoken&&!state.searchFound&&
       Date.now()-state.searchStarted>8000&&!memory.fresh(Date.now()).some(t=>t.searchMatch===workflow.query)){
      state.searchMissSpoken=true;notice('search-missing-'+workflow.query,`I haven't found ${state.searchName||workflow.query} in the current view. I'm still looking.`+(state.searchHint?' '+state.searchHint:''));
    }
    // A search does not run forever: after 90 s with no match in view it ends and plain monitoring continues.
    // It never ends on top of a critical warning or a pending summary, and never denies a find it announced.
    if(workflow.mode==='SEARCH'&&workflow.query&&Date.now()-Math.max(state.searchStarted,state.searchSeen)>90000&&speech.active?.priority!==0&&!summaryPending()&&
       !memory.fresh(Date.now()).some(t=>t.searchMatch===workflow.query)){
      const q=state.searchName||workflow.query,found=state.searchFound;selectMode('ENVIRONMENT');
      say(found?`Search for ${q} ended. Scanning continues.`:`I couldn't find ${q}. Search stopped. Scanning continues.`);return;
    }
    if(lane==='text'&&state.reading&&frame.captured>=state.reading.started)finishReading(d.texts);
    if(state.summary&&frame.captured>=state.summary.started){
      const s=state.summary;s.seen.add(lane);
      // Objects need their second sighting before they are described; a flickering one is not waited for.
      if(lane==='text'||tracks.every(t=>t.stable)||++s.rounds>=2)s.done.add(lane);
      finishSummary();
    }
    drawCurrent();setStatus(d.frame_quality==='limited'?'Monitoring · limited image quality':'Monitoring','ok');
  }catch(e){
    if(current()&&generation===workflow.generation){trace.lane(lane,{...seen,result:'failed'},true);laneFailed(lane,e);}
  }finally{clearTimeout(timeout);signal.removeEventListener('abort',abort);if(current())updateStatus();}
}
// A failed request and a failed frame capture are both spoken (rate limited), never only shown.
function laneFailed(lane,error){
  clearView(lane);state[lane==='objects'?'objectStatus':'textStatus']='unavailable';
  if(error?.gone){
    if(state.lost||++state.failures[lane]<2)return;      // one dropped request is retried quietly
    const other=lane==='objects'?'text':'objects';
    if(navigator.onLine===false||Date.now()-state.lastOk[other]>3000){connectionLost();return;}
  }
  notice('request-'+lane,'Visual '+(lane==='text'?'text recognition':'object detection')+' temporarily unavailable. Retrying.');
}
// Said once when the connection goes and once when it returns. Retries slow down in between.
function connectionLost(){
  if(state.lost||!state.live)return;
  state.lost=true;objectLane.interval=2000;textLane.interval=3000;clearView();setStatus('Connection lost. Retrying','err');
  const text='I lost the connection to the detection server. Obstacle warnings are paused. I will keep trying.';
  haptics.fire('error');
  if(state.muted)show(text,true);
  else speech.enqueue({key:'lost-'+Date.now(),text,priority:1,expiresAt:Date.now()+30000,valid:()=>state.lost});
  updateStatus();
}
function answered(lane){
  state.failures[lane]=0;state.lastOk[lane]=Date.now();state.busy=0;
  if(!state.lost)return;
  state.lost=false;objectLane.interval=options.frame_interval;textLane.interval=options.ocr_interval_ms;notices.delete('server');
  const text='Connection restored. Detection is running again.';
  if(state.muted)show(text,true);
  else speech.enqueue({key:'restored-'+Date.now(),text,priority:1,expiresAt:Date.now()+15000,valid:()=>!state.lost});
}
const objectLane=new LatestLane(ctx=>analyzeLane('objects',ctx),{interval:options.frame_interval,onError:e=>{laneFailed('objects',e);updateStatus();}});
const textLane=new LatestLane(ctx=>analyzeLane('text',ctx),{interval:options.ocr_interval_ms,onError:e=>{laneFailed('text',e);updateStatus();}});
// True from the request for a summary until its sentence has been spoken, dropped or cancelled.
const summaryPending=()=>!!state.summary||[speech.active,...speech.queue].some(x=>x?.key.startsWith('summary-'));
// Hazards before everything else, then closest first.
const byUrgency=(a,b)=>Number(b.item.kind==='hazard')-Number(a.item.kind==='hazard')||(a.item.steps||99)-(b.item.steps||99);
function announceTrack(t){
  // The technical view is told why a detection stayed silent, once per reason.
  const quiet=reason=>{
    if(!trace.enabled)return;
    const mark=t.version+reason;if(t.noted===mark)return;t.noted=mark;
    trace.output({key:`track-${t.id}-${t.version}-`,text:describe(t.item),priority:t.item.critical?0:t.item.kind==='hazard'?1:3},'suppressed, '+reason);
  };
  if(!t.stable){quiet('waiting for a second sighting');return;}
  const searching=workflow.mode==='SEARCH'&&t.searchMatch===workflow.query;
  // Only a critical warning may interrupt a requested summary; the rest is announced after it.
  if(summaryPending()&&!t.item.critical)return;
  if(!t.item.critical){
    // A requested reading is not talked over; hazards still come through while it is being prepared.
    if(/^reading-/.test(speech.active?.key||'')||state.reading&&t.item.kind!=='hazard'&&!searching)return;
    if(!searching&&!state.muted&&speech.needsGap())return;
  }
  if(!searching&&state.hazOnly&&t.item.kind!=='hazard'&&!t.item.critical){quiet('hazards only is on');return;}
  if(!searching&&t.spoken)return;
  if(searching&&t.searchSpoken===workflow.query)return;
  // Incidental text (posters, small print) is not read out; signs and the searched keyword are.
  if(!searching&&t.item.kind==='text'&&!textIsImportant(t.item.label)){quiet('incidental text');return;}
  const version=t.version,query=workflow.query,generation=workflow.generation;
  // Critical 0, then any hazard or the searched keyword 1, then sign text 2, then plain objects 3.
  const priority=t.item.critical?0:searching||t.item.kind==='hazard'?1:t.item.kind==='text'?2:3;
  // A simulated demo scene is never announced as if the detector had seen it.
  // A sign is placed in the picture as well: its position in the frame is the only thing known about where it is.
  const name=state.searchName||query,as=t.matchAs||t.item.label,spot=searching&&t.item.kind==='text'?framePosition(t.box):'';
  const found=t.matchType==='alternative'?`I can't see ${name}, but there is ${as}, which may be an alternative. `:
    t.matchType==='related'?`I can't confirm ${name}, but I can see ${as}. `:
    t.searchFor===query&&t.searchDir!==t.item.direction?`I still see ${name}. `:`I found ${name}. `;
  const text=simulatedPrefix()+(t.item.critical?'Warning. '+describe(t.item):searching?found+describe(t.item)+(spot?` It is in the ${spot}.`:''):describe(t.item));
  // Only an exact find ends the "not found yet" reminders; an alternative is offered once and the search goes on.
  const spoke=()=>{memory.markSpoken(t,Date.now());
    const now=Date.now();state.referents=state.referents.filter(r=>now-r.at<5000&&r.label!==t.item.label).concat({label:t.item.label,at:now});
    if(searching){
      t.searchSpoken=query;t.searchDir=t.item.direction;t.searchAt=state.searchSeen=now;
      if(!t.matchType||t.matchType==='exact')state.searchFound=true;
      if(t.searchFor!==query)haptics.fire('found');       // felt once per find, not on every update
      t.searchFor=query;
    }
    if(t.item.critical)flashHazard();
    if(t.item.critical||t.item.kind==='hazard')state.alert={text:alertWords(t.item),critical:!!t.item.critical,until:Date.now()+4000};};
  // Muted: warnings, hazards and the searched keyword go to the screen-reader region (critical ones still vibrate); the rest stays quiet.
  if(state.muted){if(priority<=1){state.lastSpeech=text;show(text,true);spoke();}quiet('sound is off');return;}
  speech.enqueue({key:`track-${t.id}-${version}-${searching?query:''}`,text,priority,captured:t.captured,
    expiresAt:Date.now()+options.max_result_age_ms,
    valid:()=>generation===workflow.generation&&memory.valid(t,version,Date.now()),onStart:spoke});
}
function flashHazard(){
  haptics.fire('warning');
  const el=$('hazardFlash');el.style.display='block';setTimeout(()=>el.style.display='none',1200);
}
function finishSummary(force=false){
  const summary=state.summary;if(!summary||!force&&summary.done.size<2)return;
  if(force)for(const lane of summary.seen)summary.done.add(lane);
  state.summary=null;state.phase=workflow.mode==='SEARCH'?'SEARCHING':'SCANNING';
  // o and x: which lane analysed a frame taken after the request. A scan that nothing answered is never reported as an empty scene.
  const o=summary.done.has('objects'),x=summary.done.has('text');
  const tracks=!o&&!x?[]:Object.values(state.cache).filter(Boolean).flatMap(c=>c.tracks).filter(t=>!t.misses&&Date.now()-t.lastSeen<memory.ttl)
    .sort(byUrgency);
  const scene=Assist.composeScene(tracks,{important:textIsImportant});
  const text=!o&&!x?'I could not scan the surroundings. The vision system is '+(state.ready?'not responding. I will keep trying.':'not ready yet. Scanning will begin automatically.'):
    simulatedPrefix()+(o&&x?'':`${o?'Text recognition':'Object detection'} did not respond. `)+scene.text;
  // Staleness was filtered when the text was built; one flickering box must not cut the summary.
  const generation=workflow.generation,spoke=()=>scene.used.forEach(t=>memory.markSpoken(t,Date.now()));
  state.lastAnswer={text,at:Date.now()};state.lastScene=text;state.referents=scene.subjects.map(label=>({label,at:Date.now()}));
  if(state.muted){state.lastSpeech=text;state.ambient=false;show(text,true);spoke();}
  // Priority 1: notices and hazards wait for the answer the user asked for; only a critical warning pre-empts it.
  else speech.enqueue({key:'summary-'+summary.started,text,priority:1,expiresAt:Date.now()+options.max_result_age_ms+8000,
    captured:summary.captured||summary.started,valid:()=>state.live&&generation===workflow.generation,onStart:spoke});
  updateStatus();
}
async function environmentScan(){
  const wasLive=state.live;
  if(!wasLive)await selectMode('ENVIRONMENT');
  if(!state.live)return;
  state.phase='ENVIRONMENT_SCAN';state.summary={started:Date.now(),done:new Set(),seen:new Set(),rounds:0};
  // The summary can take a few seconds, so the request is acknowledged at once.
  if(wasLive)say('Scanning your surroundings.');
  objectLane.kick();textLane.kick();updateStatus();
}
// "Describe" answers from results already in memory when both lanes are recent; otherwise it waits for fresh ones.
async function describeScene(){
  if(state.summary)return;
  const now=Date.now(),{objects:o,text:x}=state.cache;
  if(state.live&&!state.lost&&o&&x&&now-o.captured<=1500&&now-x.captured<=4000&&o.tracks.every(t=>t.stable)){
    speech.clear();
    state.summary={started:now,captured:Math.min(o.captured,x.captured),done:new Set(['objects','text']),seen:new Set(),rounds:0};
    finishSummary();return;
  }
  await environmentScan();
}
function deadline(promise,ms){
  let timer;return Promise.race([promise,new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error('Operation timed out')),ms);})]).finally(()=>clearTimeout(timer));
}
// micOff is true only when the user asked for the microphone to go off (stop microphone, close app, Stop/Close buttons).
async function selectMode(mode,query='',micOff=false,lead=''){
  if(mode==='ENVIRONMENT_SCAN'){await environmentScan();return;}
  const declined=workflow.awaiting==='MAPS',visual=['ENVIRONMENT','SEARCH'].includes(mode);
  // Leaving a visual mode ends hazard monitoring, and the user is always told so.
  const stopped=state.live&&!visual?'Scanning stopped. Camera is off. ':'';
  reveal();workflow.transition(mode,query);const generation=workflow.generation;
  // Spoken directions outlive a change between scanning and searching; the menu and Stop end them.
  if(['MAIN_MENU','STOPPED'].includes(mode)){
    stopGuidance(true);state.route=null;state.navSeq++;state.nav={status:'',name:''};state.readMode=false;state.interrupted=null;
  }
  if(mode==='STOPPED'){state.readView=null;state.lastReading='';state.lastScene='';state.lastAnswer=null;state.referents=[];}
  if(mode==='SEARCH'||mode==='NAVIGATION')state.readMode=false;
  state.reading=null;state.askDest=false;state.choice=null;state.searchName='';state.searchHint='';trace.interpreted(null);
  // Changing task never cuts a critical warning. Stop and menu silence everything.
  if(visual)speech.clear();else speech.cancel();
  state.summary=null;state.mapUrl=null;state.mapsAsked=0;$('mapLink').hidden=true;
  $('modeChoices').hidden=mode!=='MAIN_MENU';$('queryForm').hidden=!['SEARCH','NAVIGATION'].includes(mode);
  if(mode==='SEARCH'&&query)$('queryForm').hidden=true;
  $('queryInput').value=query;$('queryLabel').textContent=mode==='NAVIGATION'?'Where would you like to go?':'What would you like me to find?';
  $('stage').hidden=!visual;$('controls').hidden=!visual;
  $('modeStatus').textContent={MAIN_MENU:'Choose assistance',ENVIRONMENT:'Live monitoring',SEARCH:'Find mode',NAVIGATION:'Navigation',STOPPED:'Assistance stopped'}[mode];
  if(!visual)stopResources();
  if(mode==='STOPPED'){
    state.phase='IDLE';
    // Stop ends scanning but keeps listening, so "start scanning" works again without a tap.
    // The scanning controls are hidden while stopped, so the touch instruction names the buttons that are on screen.
    const touch=' Press Start scanning to resume.';
    if(micOff){speech.stop();say('Stopped. Camera and microphone are off.'+touch);}
    else say('Scanning stopped. Camera is off.'+(speech.enabled?' Say start scanning to resume.':touch));
    updateStatus();return;
  }
  if(mode==='MAIN_MENU'){state.phase='IDLE';say(stopped+(declined?'Okay, Google Maps was not opened. ':'')+
    (speech.enabled?'Say start scanning, find something, navigate, or help.':'Choose Start scanning, Find something or Navigate.'));updateStatus();return;}
  // With voice on, the input is not focused: a screen reader would read its label over the same spoken question.
  if(mode==='NAVIGATION'){
    state.phase='NAVIGATING';if(query)await navigateTo(query,stopped);else{say(stopped+'Where would you like to go?');if(!speech.enabled)$('queryInput').focus();}updateStatus();return;
  }
  if(mode==='SEARCH'){state.searchStarted=Date.now();state.searchSeen=0;state.searchMissSpoken=false;state.searchFound=false;
    if(!query){say('What would you like me to find?');if(!speech.enabled)$('queryInput').focus();updateStatus();return;}}
  if(state.live){state.phase=mode==='SEARCH'?'SEARCHING':'SCANNING';if(lead)answer(lead);else say(mode==='SEARCH'?'Searching for '+query:'Monitoring continues.');objectLane.kick();textLane.kick();updateStatus();return;}
  state.phase='STARTING_SCAN';say('Starting the camera and live monitoring.');updateStatus();
  try{
    await configReady;
    // Health first: it tells us whether the server is replaying recorded scenes (no camera needed).
    const ok=state.ready||await checkHealth();
    if(generation!==workflow.generation)return;
    if(!state.demo&&(!await startCamera(generation)||generation!==workflow.generation))return;
    session=crypto.randomUUID?.()||Math.random().toString(36).slice(2);memory.clear();clearView();
    state.live=true;state.phase=mode==='SEARCH'?'SEARCHING':'SCANNING';state.demoStarted=Date.now();viewShape='';
    const lead=state.demo?'Demo mode. I am replaying recorded scenes, not the live camera. ':'';
    // Never claim monitoring has started while the vision models are still loading.
    say(ok?lead+(mode==='SEARCH'?'Searching for '+query:state.demo?'Scanning started.':'Live monitoring started.'):
      (lead||'Camera is on. ')+'The vision system is not ready yet. Scanning will begin automatically.');
    objectLane.interval=options.frame_interval;textLane.interval=options.ocr_interval_ms;
    objectLane.start();textLane.start();setStatus(ok?'Scanning':'Waiting for the vision system',ok?'ok':'busy');
    // A missing model is said once, so silence about stairs is never read as "no stairs".
    if(state.limits&&state.limitsSaid!==state.limits){
      state.limitsSaid=state.limits;
      if(state.muted)show(state.limits,true);else speech.enqueue({key:'limits',text:state.limits,priority:1,expiresAt:Date.now()+30000});
    }
  }catch(e){
    if(generation!==workflow.generation)return;
    const why=e?.name==='NotFoundError'||e?.name==='OverconstrainedError'?'No camera was found on this device.':
      e?.name==='NotReadableError'?'Another app may be using the camera. Close it.':
      e?.name==='InsecureContext'?'The camera needs a secure HTTPS address.':'Please allow camera permission.';
    workflow.generation++;stopResources();state.phase='ERROR';setStatus('Camera unavailable','err');
    say(`Camera access is unavailable. ${why} Then ${speech.enabled?'say':'press'} start scanning to retry.`);
  }finally{updateStatus();}
}
async function navigateTo(destination,lead=''){
  if(!destination){say('Please say navigate to, followed by a destination.');return;}
  workflow.destination=destination;const generation=workflow.generation,seq=++state.navSeq;
  const superseded=()=>generation!==workflow.generation||seq!==state.navSeq;
  stopGuidance(true);state.route=null;state.mapUrl=null;workflow.awaiting=null;state.guideText='';
  state.nav={status:'Getting your location',name:destination};
  setStatus('Getting location','busy');say(lead+'Getting your location for '+destination+'.');
  const locationResult=await locate(navigator.geolocation,{timeout:options.location_timeout_ms});
  if(superseded())return;
  state.nav.status='Finding a route';updateStatus();
  // Real distance and travel time from the server's geocoder and router, spoken before the handoff.
  // Nothing is estimated here: when the lookup fails, Maps is offered without numbers.
  let route=null,failed='';
  try{
    const body={destination};
    if(locationResult.coords){body.latitude=locationResult.coords.latitude;body.longitude=locationResult.coords.longitude;}
    const r=await fetch('/api/navigation',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:AbortSignal.timeout(15000)});
    if(r.ok)route=await r.json();
    else failed=r.status===429?'The directions service is busy right now. ':'The directions service returned an error. ';
  }catch(e){failed=(navigator.onLine===false?'You are offline. ':'')+'I could not reach the directions service. ';}
  if(superseded())return;
  const resolved=!!(route&&route.resolved===true&&typeof route.speech==='string'&&route.maps_url);
  state.mapUrl=resolved?route.maps_url:mapsUrl(destination,locationResult.coords);$('mapLink').href=state.mapUrl;$('mapLink').hidden=false;
  state.routeSpeech=resolved?route.speech:'';setStatus(resolved?'Route found':'Directions ready','ok');
  // Kept for spoken directions here and for the Uber handoff; both need the destination the server resolved.
  state.route=resolved?route:null;
  state.nav.status=resolved?(route.steps?.length?'Route ready':'Destination found. No walking directions'):
    'No route. '+(route?.error&&typeof route.speech==='string'?route.speech:failed||locationResult.error||'');
  if(resolved&&route.display_name)state.nav.name=route.display_name.split(',')[0];
  updateStatus();
  const guideHint=resolved&&route.steps?.length?'Say guide me for spoken walking directions here. ':'';
  const indoor=state.schema&&state.schema!=='coco'?'Your object model does not detect vehicles. ':'';
  // The server names the real cause (place not found, no location, router down); say that, not a generic line.
  const reason=!resolved&&route&&route.error&&typeof route.speech==='string'?route.speech+' ':failed;
  const text=(resolved?route.speech+' ':reason?reason+'Google Maps may still find it. ':(locationResult.error?locationResult.error+' Google Maps can choose your starting point. ':'')+
    'I could not get the distance and travel time to '+destination+'. Google Maps can show them. ')+indoor+guideHint+'Would you like me to open Google Maps? Say yes or no.'; // the last words are not themselves a command
  // Maps opens only on an explicit yes or "open maps" (or the visible link); a finished or interrupted sentence never navigates away.
  workflow.awaiting='MAPS';
  say(text,{onDone:()=>{if(generation===workflow.generation)state.mapsAsked=Date.now();}});
}
function mapsPromptExpired(){
  // An unanswered question stops waiting after 30 s, so a much later stray "okay" cannot open Maps.
  if(workflow.awaiting!=='MAPS'||!state.mapsAsked)return;
  // The window restarts while the app itself is speaking (repeat, help), so the answer to a repeated question still counts.
  if(speech.active){state.mapsAsked=Date.now();return;}
  if(Date.now()-state.mapsAsked<30000)return;
  workflow.awaiting=null;state.mapsAsked=0;say('Google Maps was not opened. Say open maps when you are ready, or say menu.');
}
function openMaps(){
  if(!state.mapUrl)return;
  const generation=workflow.generation;workflow.awaiting=null;state.mapsAsked=0;
  // Same-tab navigation works from voice callbacks without popup permissions. Stop or menu cancels the handoff.
  say('Opening Google Maps.'+(state.live?' Scanning stops while Maps is open.':''),{onDone:()=>{
    if(generation!==workflow.generation||!state.mapUrl)return;
    try{window.location.assign(state.mapUrl);}
    catch(e){setStatus('Google Maps could not open','err');say('Google Maps could not open. Say open maps to retry.');}
  }});
}
// ---- meaning: what was asked for, and whether the camera or the map answers it (server/semantics.py) ----
async function interpret(text){
  try{
    const r=await fetch('/api/interpret',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text}),signal:AbortSignal.timeout(4000)});
    if(!r.ok)return null;const d=await r.json();
    return d&&typeof d.mode==='string'?d:null;
  }catch(e){return null;}
}
function find(target,known,lead=''){
  // The camera search starts at once, exactly as before; the interpretation can only refine or redirect it.
  selectMode('SEARCH',target,false,lead);const generation=workflow.generation;
  Promise.resolve(known||interpret(target)).then(async i=>{
    if(!i||generation!==workflow.generation)return;
    trace.interpreted({label:i.label,how:i.how});
    if(i.mode==='place'&&i.destination){goPlace(i.destination);return;}
    // Never search for something no loaded model can recognise: say so instead of scanning in vain.
    if(!i.camera_supported&&i.note){await selectMode('ENVIRONMENT');say(i.note);return;}
    if(!i.concept)return;
    if(i.mode==='ambiguous')state.searchHint=`For places near you, say nearest ${i.label}.`;
    if(i.how==='exact')return;
    // A corrected or meaning-based reading is said aloud and used as the name, so a wrong guess is audible.
    state.searchName=i.label;
    if(!state.muted)speech.enqueue({key:'understood-'+generation,text:`I understood that as ${i.label}.`,priority:1,
      expiresAt:Date.now()+15000,valid:()=>generation===workflow.generation});
  });
}
async function goPlace(destination){
  state.askDest=false;$('queryForm').hidden=true;
  // A place lookup never switches hazard monitoring off: while scanning it is answered over the live view.
  if(!state.live){selectMode('NAVIGATION',destination);return;}
  if(workflow.mode==='SEARCH')await selectMode('ENVIRONMENT');
  navigateTo(destination);
}
async function understand(raw){
  // Speech that is no fixed command is interpreted only when it reads as a request, so talk near the user is ignored.
  if(workflow.awaiting==='MAPS'||state.interpreting||raw.trim().split(/\s+/).length<2)return;
  const asked=Assist.isRequest(raw);
  state.interpreting=true;const generation=workflow.generation;
  try{
    const i=await interpret(raw);
    if(generation!==workflow.generation)return;
    if(!i||!i.concept||!(i.request||i.place_hint||i.score>=.75)){
      if(asked)answer(Assist.UNSUPPORTED);
      return;
    }
    haptics.fire('command');
    if(i.mode==='place'&&i.destination)goPlace(i.destination);else find(i.query||raw,i);
  }finally{state.interpreting=false;}
}
async function readText(){
  const wasLive=state.live;if(!wasLive)await selectMode('ENVIRONMENT');
  if(!state.live)return;
  state.reading={started:Date.now()};state.readMode=true;state.readView={status:'scanning',lines:[]};
  if(wasLive)say('Reading.');
  textLane.kick();updateStatus();
}
// problem: the text lane failed or never answered. That is not the same as "no text in view".
function finishReading(texts,problem=''){
  const started=state.reading?.started;state.reading=null;
  const result=problem?{lines:[],status:problem,text:problem==='failed'?'Text recognition failed. Choose Scan again to retry.':
    state.lost?'I lost the connection to the detection server, so I could not read the text.':
    'Text recognition did not answer in time. Choose Scan again to retry.'}:Assist.composeReading(texts);
  const text=(result.lines.length?simulatedPrefix():'')+result.text;
  state.readView={...result,text};
  if(result.lines.length)state.lastReading=text;
  answer(text,{kind:'reading',captured:started,subjects:result.lines.length?result.lines.map(l=>l.label):null});
  updateStatus();
}
function stopReading(){
  state.reading=null;state.readMode=false;state.readView=null;
  if(!speech.active||speech.active.priority!==0)say('Reading stopped.');
  updateStatus();
}
// ---- spoken walking directions: the route line and the turns come from the server's router ----
function stopGuidance(silent){
  if(state.guideWatch!=null)try{navigator.geolocation.clearWatch(state.guideWatch);}catch(e){}
  const was=!!state.guide;state.guide=null;state.guideWatch=null;state.lastFix=null;
  if(was)state.nav.status='Guidance stopped';
  if(was&&!silent)say('Directions stopped.');
}
function startGuidance(){
  const r=state.route;
  if(!r?.steps?.length){say('I have no walking route yet. Say navigate to, followed by a destination.');return;}
  if(!navigator.geolocation?.watchPosition){say('Spoken directions need live location, which this browser does not provide. Say open maps instead.');return;}
  stopGuidance(true);workflow.awaiting=null;state.mapsAsked=0;
  state.guide=new RouteGuide({steps:r.steps,path:r.path,name:(r.display_name||workflow.destination||'the destination').split(',')[0]});
  state.fixAt=Date.now();state.nav.status='Guiding. Waiting for GPS';state.guideText=state.guide.start();
  state.guideWatch=navigator.geolocation.watchPosition(onFix,error=>{
      if(error?.code===1){stopGuidance(true);state.nav.status='Location permission denied';say('Location permission is denied, so I cannot guide you. Allow location, or say open maps.');return;}
      state.nav.status='Guidance paused. No GPS';notice('gps','I cannot get your location right now. Directions are paused.');
    },
    {enableHighAccuracy:true,maximumAge:2000,timeout:20000});
  // The limits are said once, up front: a route from map data is not a statement that the way is clear.
  say('Starting walking directions. '+state.guide.start()+' Directions come from map data and GPS and can be several metres off. Keep using your cane, and check every crossing yourself.'+
    (state.live?'':' Say start scanning for obstacle warnings as you walk.'));
}
function onFix(position){
  const guide=state.guide;if(!guide)return;
  const weak=position.coords.accuracy>guide.weak;
  if(!weak)state.lastFix=position.coords;
  state.fixAt=Date.now();state.nav.status=weak?'Guiding. GPS is weak':'Guiding';
  for(const event of guide.update(position.coords)){
    if(event.type==='turn'||event.type==='approach')state.guideText=event.text;
    if(event.type==='turn'||event.type==='approach')haptics.fire('turn');
    // Priority 1: a critical hazard (0) still pre-empts a direction; ordinary object talk (3) waits behind it.
    if(state.muted){state.lastSpeech=event.text;show(event.text,true);}
    else speech.enqueue({key:`guide-${event.type}-${guide.next}`,text:event.text,priority:1,expiresAt:Date.now()+12000});
    if(event.type==='arrive'){stopGuidance(true);state.nav.status='Near the destination';}
    if(event.type==='offroute')reroute(position.coords);
  }
}
async function reroute(coords){
  const r=state.route;if(!r||Date.now()-state.rerouteAt<20000)return;
  state.rerouteAt=Date.now();state.nav.status='Recalculating the route';const generation=workflow.generation,seq=state.navSeq;
  let next=null;
  try{
    const response=await fetch('/api/navigation',{method:'POST',headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(15000),
      body:JSON.stringify({destination:workflow.destination||'destination',latitude:coords.latitude,longitude:coords.longitude,dest_latitude:r.dest_lat,dest_longitude:r.dest_lon})});
    if(response.ok)next=await response.json();
  }catch(e){}
  if(generation!==workflow.generation||seq!==state.navSeq||!state.guide)return;
  if(!next?.resolved||!next.steps?.length){state.nav.status='Could not recalculate';say('I could not recalculate the route. Say open maps for Google Maps directions.');return;}
  state.route={...next,display_name:r.display_name};
  state.guide=new RouteGuide({steps:next.steps,path:next.path,name:state.guide.name});
  state.nav.status='Guiding';state.guideText=state.guide.start();say('New route. '+state.guideText);
}
function openUber(){
  const r=state.route;
  if(!r||r.dest_lat==null){say('Tell me where you are going first. Say navigate to, followed by a destination.');return;}
  const p=new URLSearchParams({action:'setPickup',pickup:'my_location','dropoff[latitude]':r.dest_lat,'dropoff[longitude]':r.dest_lon,
    'dropoff[nickname]':(r.display_name||workflow.destination||'Destination').split(',')[0]});
  const generation=workflow.generation;workflow.awaiting=null;state.mapsAsked=0;
  // No fare is quoted: only Uber's own app knows it.
  say('Opening Uber. The fare is shown in the Uber app.'+(state.live?' Scanning stops while Uber is open.':''),{onDone:()=>{
    if(generation!==workflow.generation)return;
    try{window.location.assign('https://m.uber.com/ul/?'+p);}catch(e){say('Uber could not open.');}
  }});
}
function setHaptics(on){
  prefs.haptics=on;savePrefs();haptics.enabled=on;syncSettings();
  say(on?(haptics.supported?'Vibration on.':'Vibration is on, but this browser cannot vibrate.'):'Vibration off.');
  if(on)haptics.fire('command');
}
function setRate(rate){
  rate=Math.round(Math.max(.7,Math.min(1.6,rate))*100)/100;prefs.rate=rate;savePrefs();speech.rate=rate;syncSettings();
  say('Speech speed '+Math.round(rate*100)+' percent.');
}
function syncSettings(){
  $('hapticBtn').setAttribute('aria-pressed',haptics.enabled);$('hapticBtn').textContent=haptics.enabled?'Vibration: on':'Vibration: off';
  $('rateValue').textContent='Speech speed: '+Math.round((speech.rate||1)*100)+' percent';
}
function openSettings(spoken){
  const dialog=$('settings');syncSettings();fillVoices();refreshVoicesWhileOpen();
  if(dialog.showModal){if(!dialog.open)dialog.showModal();}else dialog.setAttribute('open','');
  if(spoken)say(`Settings. Vibration is ${haptics.enabled?'on':'off'}. Sound is ${state.muted?'off':'on'}. Say vibration on or off, speak faster, speak slower, hazards only, or mute.`);
}
function closeSettings(){const dialog=$('settings');if(dialog.close){if(dialog.open)dialog.close();}else dialog.removeAttribute?.('open');}
function handleCommand(raw){
  const wasMaps=workflow.awaiting==='MAPS';
  if(answerChoice(raw))return;
  const extra=Assist.followUp(raw);
  if(extra&&runFollowUp(extra)){haptics.fire('command');return;}
  const command=workflow.command(raw);if(!command){understand(raw);return;}
  const [intent,target]=command;
  haptics.fire('command');
  if(state.phase==='STARTING_SCAN'&&intent==='ENVIRONMENT')return;
  if(intent==='REPEAT'){
    // Detection chatter since the last requested answer does not become what Repeat repeats.
    const last=state.ambient&&state.lastAnswer&&Date.now()-state.lastAnswer.at<30000?state.lastAnswer.text:state.lastSpeech;
    if(last)answer(last);
    return;
  }
  if(intent==='NAV_INFO'&&state.guide&&state.lastFix){
    const guide=state.guide,next=guide.steps[guide.next];
    say(`About ${spokenDistance(guide.remaining([state.lastFix.latitude,state.lastFix.longitude]))} to go.`+(next?` Next, ${next.instruction[0].toLowerCase()+next.instruction.slice(1)}.`:''));return;
  }
  if(intent==='NAV_INFO'){
    if(state.guide){say('Waiting for a GPS position before I can measure the distance.');return;}
    const recent=state.referents.filter(r=>Date.now()-r.at<memory.recall);
    if(state.live&&workflow.mode!=='SEARCH'&&recent.length===1&&howFar(recent[0].label))return;
    if(state.live){ // A question never stops hazard monitoring: answer from what is in view right now.
      const fresh=memory.fresh(Date.now()),searching=workflow.mode==='SEARCH'&&workflow.query;
      const hit=searching?fresh.find(t=>t.searchMatch===workflow.query):fresh.filter(t=>t.item.steps).sort((a,b)=>a.item.steps-b.item.steps)[0];
      say(hit?simulatedPrefix()+(searching?'':'Closest: ')+describe(hit.item):searching?`I have not found ${workflow.query} yet.`:
        state.routeSpeech?'Last route result. '+state.routeSpeech:'Nothing with a measurable distance is in view. For a route, say navigate to, followed by a destination.');
      return;
    }
    selectMode('NAVIGATION',workflow.destination);return;
  }
  if(intent==='OPEN_MAPS'){state.mapUrl=state.mapUrl||state.route?.maps_url||null;if(state.mapUrl)openMaps();else selectMode('NAVIGATION',workflow.destination);return;}
  if(intent==='HELP'){say('You can say: start scanning. What is around me. Find, followed by anything, such as a chair, the exit or a pharmacy sign. Nearest, followed by a place, such as nearest pharmacy. Navigate to a destination, then guide me for spoken directions. Read text. Where is it. How far is it. Next instruction. Stop navigation. Repeat. Introduction. Settings. Stop. Say stop microphone to turn listening off.');return;}
  if(intent==='GUIDE'){startGuidance();return;}
  if(intent==='STOP_GUIDE'){if(state.guide)stopGuidance();else say('Directions are not running.');return;}
  if(intent==='OPEN_UBER'){openUber();return;}
  if(intent==='READ_TEXT'){readText();return;}
  if(intent==='SETTINGS'){openSettings(true);return;}
  if(intent==='HAPTICS_ON'||intent==='HAPTICS_OFF'){setHaptics(intent==='HAPTICS_ON');return;}
  if(intent==='FASTER'||intent==='SLOWER'){setRate((speech.rate||1)+(intent==='FASTER'?.15:-.15));return;}
  // Declining Maps over a live view leaves hazard monitoring running; only "menu" or "back" leaves it.
  if(intent==='MAIN_MENU'&&wasMaps&&state.live&&workflow.mode!=='NAVIGATION'&&!/\b(menu|back)\b/i.test(raw)){
    workflow.awaiting=null;state.mapsAsked=0;say('Okay, Google Maps was not opened. Scanning continues.');return;
  }
  if(intent==='MUTE'||intent==='UNMUTE'){setMuted(intent==='MUTE');return;}
  if(intent==='HAZARDS'){$('hazOnly').click();return;}
  // The measured field of view is typed in a visual dialog, so the voice command explains instead of opening it.
  if(intent==='CALIBRATE'){say('Calibration needs a measured camera field of view typed on screen. Ask a sighted helper to press the Calibrate button. Distances stay approximate without it.');return;}
  if(intent==='CLOSE'){selectMode('STOPPED','',true);return;}
  // Cancel drops a search or a pending question. It never switches live hazard monitoring off; menu, back and stop do that.
  if(intent==='CANCEL'){
    if(state.askDest){state.askDest=false;workflow.awaiting=null;$('queryForm').hidden=true;say('Cancelled. Scanning continues.');return;}
    if(!state.live)selectMode('MAIN_MENU');else if(workflow.mode==='SEARCH')selectMode('ENVIRONMENT');return;}
  if(intent==='PLACE'){goPlace(target);return;}
  if(intent==='SEARCH'&&target){find(target);return;}
  // A destination asked for while scanning is looked up over the live view, so obstacle warnings continue.
  if(intent==='NAVIGATION'&&target&&state.live){goPlace(target);return;}
  if(intent==='NAVIGATION'&&!target){askDestination();return;}
  if(intent==='ENVIRONMENT_SCAN'){describeScene();return;}
  selectMode(intent,target||'');
}
function setMuted(value){
  // The label stays "Mute voice output"; aria-pressed and the icon carry the state.
  state.muted=value;$('muteBtn').setAttribute('aria-pressed',value);$('muteBtn').textContent=value?'Sound: off':'Sound: on';
  // Muting is confirmed aloud once (straight to the speech manager), so a silent app is never mistaken for a dead one.
  if(value)speech.say('Sound off. Hazard warnings are silenced too and appear on screen only. Say unmute to turn sound back on.');else say('Sound on.');
}
function toggleVoice(){
  const was=speech.enabled;speech.listen(!was);
  if(was)say('Voice commands off. Use the Voice button to turn them on.');
  else if(speech.enabled)say('Voice commands enabled.');
  else if(!speech.rec)say('Voice commands are not available in this browser. Use the on-screen buttons.');
}
function calibrate(){
  // Keep the existing optional measured calibration without using camera-steering prompts.
  const value=window.prompt('Optional measured vertical camera field of view in degrees (25–90). Leave blank to keep the current value.',String(VFOV||50));
  if(value===null||!value.trim())return;
  const fov=Number(value);if(!Number.isFinite(fov)||fov<25||fov>90){say('Calibration value must be between 25 and 90 degrees.');return;}
  VFOV=fov;try{localStorage.setItem('av_vfov',String(fov));}catch{}
  say('Camera calibration saved. Distances remain approximate.');
}
$('startBtn').onclick=()=>{speech.listen(true);if(state.introducing||prefs.onboarded)begin();else introduce();};
$('skipIntro').onclick=()=>{speech.listen(true);begin();};
$('enableVoice').onclick=toggleVoice;$('voiceBtn').onclick=toggleVoice;
$('menuBtn').onclick=()=>selectMode('MAIN_MENU');$('stopAll').onclick=()=>selectMode('STOPPED','',true);
$('repeatBtn').onclick=()=>handleCommand('repeat');
$('liveBtn').onclick=()=>selectMode(state.live?'STOPPED':'ENVIRONMENT');
$('scanOnce').onclick=describeScene;$('navBtn').onclick=askDestination;
$('closeBtn').onclick=()=>selectMode('STOPPED','',true);$('calibChip').onclick=calibrate;
$('muteBtn').onclick=()=>setMuted(!state.muted);
$('findBtn').onclick=()=>selectMode('SEARCH');$('helpBtn').onclick=()=>handleCommand('help');
$('settingsBtn').onclick=()=>openSettings(false);$('settingsClose').onclick=closeSettings;
// A browser never says whether a voice is male or female, and most Android phones
// list unnamed generic voices, so the automatic rule cannot always find a female one.
// This is the part that always can: the user hears the choices and picks.
function fillVoices(){
  const select=$('voiceSelect');if(!select)return;
  // Voices of the app's language first; if the device has none in that language,
  // offer everything it does have rather than an empty box.
  const voices=speech.voices().length?speech.voices():speech.allVoices();
  const chosen=prefs.voicePick||'';
  const option=(value,text,selected)=>{
    const el=document.createElement('option');el.value=value;el.textContent=text;
    if(selected)el.selected=true;return el;
  };
  const options=voices.length
    ? [option('','Automatic'+(speech.voiceName?' ('+speech.voiceName+')':''),!chosen),
       ...voices.map(v=>option(v.name,v.name+(v.lang?' — '+v.lang:''),v.name===chosen))]
    : [option('','No voices available on this device',true)];
  if(select.replaceChildren)select.replaceChildren(...options);
  else {select.innerHTML='';for(const el of options)select.appendChild(el);}
}
// Browsers populate the voice list lazily and do not all fire voiceschanged, so
// a list opened a moment too early would otherwise stay empty until reopened.
function refreshVoicesWhileOpen(){
  for(const delay of [150,600,1500,3000])setTimeout(()=>{if($('settings').open!==false)fillVoices();},delay);
}
function setVoice(name){
  if(name)prefs.voicePick=name;else delete prefs.voicePick;
  savePrefs();speech.voiceName=name||prefs.voice||'';fillVoices();
}
$('voiceSelect').onchange=()=>{setVoice($('voiceSelect').value);sampleVoice();};
$('voiceTry').onclick=()=>sampleVoice();
function sampleVoice(){answer("This is Nexora's voice.",{key:'voice-sample'});}
$('hapticBtn').onclick=()=>setHaptics(!haptics.enabled);
// Unset follows the system's contrast preference; a choice made here is remembered.
function applyContrast(){
  const on=prefs.contrast?prefs.contrast==='high':!!window.matchMedia?.('(prefers-contrast: more)').matches;
  if(prefs.contrast)$('page').dataset.contrast=prefs.contrast;
  $('contrastBtn').setAttribute('aria-pressed',on);$('contrastBtn').textContent='High contrast: '+(on?'on':'off');
  return on;
}
$('contrastBtn').onclick=()=>{const on=!applyContrast();prefs.contrast=on?'high':'soft';savePrefs();applyContrast();say(on?'High contrast on.':'High contrast off.');};
applyContrast();
$('rateDown').onclick=()=>setRate((speech.rate||1)-.15);$('rateUp').onclick=()=>setRate((speech.rate||1)+.15);
// Every button answers a touch with a short tick, so a press is felt even before anything is spoken.
document.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>haptics.fire('tap')));
syncSettings();
$('hazOnly').onclick=()=>{state.hazOnly=!state.hazOnly;$('hazOnly').classList.toggle('tog',state.hazOnly);$('hazOnly').setAttribute('aria-pressed',state.hazOnly);say(state.hazOnly?'Hazard announcements only.':'All new information enabled.');};
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>selectMode(b.dataset.mode==='ENVIRONMENT'?'ENVIRONMENT_SCAN':b.dataset.mode));
document.querySelectorAll('.chip[data-k]').forEach(b=>b.onclick=()=>find(b.dataset.k));
$('queryForm').onsubmit=e=>{
  e.preventDefault();const target=$('queryInput').value.trim();if(!target)return;
  // A typed yes, no or open maps answers the Maps question, also after its 30 s voice window; anything else is a new target.
  const c=workflow.command(target);
  if(c&&(workflow.awaiting==='MAPS'||c[0]==='OPEN_MAPS'&&state.mapUrl))handleCommand(target);
  else if(state.mapUrl&&/^(yes|ok|okay)$/i.test(target))openMaps();
  else if(state.mapUrl&&/^no$/i.test(target))selectMode('MAIN_MENU');
  else if(state.askDest)goPlace(target);
  else if(workflow.mode==='SEARCH')find(target);
  else selectMode(workflow.mode,target);
};
window.addEventListener('deviceorientation',e=>{
  devicePitch=e.beta!=null&&Math.abs(screen.orientation?.angle||0)%180===0?Math.max(-10,Math.min(70,90-e.beta)):0;
});
// iOS Safari delivers tilt only after a permission request made inside a user gesture; elsewhere this is a no-op.
document.addEventListener('click',()=>{
  try{window.DeviceOrientationEvent?.requestPermission?.().catch(()=>{});}catch{}
  // A greeting the browser blocked before any gesture is replayed on the first tap that is not the Start button.
  if(workflow.mode==='WELCOME'&&!state.introducing&&state.speechFailed&&state.lastSpeech)say(state.lastSpeech);
},{once:true});
document.addEventListener('visibilitychange',()=>{
  // Visibility is not a Stop command. Keep the voice session's listening intent.
  if(document.hidden){clearView('objects');clearView('text');memory.forget();state.referents=[];state.choice=null;}
  else resume();
});
window.addEventListener('offline',connectionLost);
window.addEventListener('online',()=>{if(state.live){objectLane.kick();textLane.kick();}});
window.addEventListener('resize',()=>{viewKey='';drawCurrent();});
window.addEventListener('pageshow',e=>{
  // Back from Maps or Uber out of the page cache: the camera was released on the way out.
  if(!e.persisted)return;
  stopResources();state.phase='IDLE';workflow.transition('STOPPED');$('stage').hidden=true;
  say('Nexora is paused. Press Start scanning to continue.');updateStatus();
});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('settings').open)stopSpeaking();});
window.addEventListener('pagehide',()=>{workflow.generation++;state.introducing=false;stopGuidance(true);stopResources();speech.stop();});
const expiryTimer=setInterval(()=>{
  drawCurrent();if(state.summary&&Date.now()-state.summary.started>12000)finishSummary(true);
  // Retry any eligible unspoken current items after the previous utterance finishes, in the same order as a new frame.
  if(state.live)for(const t of memory.fresh(Date.now()).sort(byUrgency))announceTrack(t);
  if(state.reading&&Date.now()-state.reading.started>9000)finishReading([],'no answer');
  if(state.guide&&Date.now()-state.fixAt>30000){state.nav.status='Guidance paused. No GPS';notice('gps','I cannot get your location right now. Directions are paused.');}
  mapsPromptExpired();updateStatus();
},250);
window.addEventListener('load',async()=>{
  // The greeting reports the real backend state instead of always claiming to be ready.
  if(/[?&]technical\b/.test(window.location?.search||''))setTechnical(true,true);
  const ok=await checkHealth();
  setStatus(ok?'Ready':'Waiting for the vision system',ok?'ok':'busy');
  // The user already acted while the check was pending: Start arms the microphone itself, and Stop must stay stopped.
  if(workflow.mode!=='WELCOME'||state.introducing)return;
  // A browser without speech recognition is told to use the button instead of being asked to speak.
  const buttons=speech.rec?'':' Voice commands are not available in this browser, so use the buttons.';
  say('Welcome to Nexora, your visual assistant. '+(ok?(state.demo?'Demo mode is on. ':'')+
    (prefs.onboarded?'Say Help at any time.':'Press Start Nexora for a short introduction.')+buttons:
    'The vision system is not ready yet. '+(speech.rec?'Say start scanning':'Press Start scanning')+' and I will begin as soon as it is.'+buttons));
  speech.listen(true); // Browsers that require a gesture expose the Start/voice fallback.
},{once:true});
// ---- follow-up questions: answered from detection memory, never from a new inference ----
const targetName=()=>state.searchName||workflow.query;
const notInView=name=>`I haven't found ${name} in the current view.`;
function askWhich(labels){
  state.choice={labels,at:Date.now()};
  answer(`Which one do you mean: ${labels.map(Assist.spokenName).join(' or ')}?`);
}
function answerChoice(raw){
  const choice=state.choice;if(!choice)return false;
  state.choice=null;
  if(Date.now()-choice.at>20000||raw.trim().split(/\s+/).length>4)return false;
  const picked=choice.labels.filter(label=>Assist.names(label,raw.replace(/^\s*the\s+/i,'').replace(/ one[.!?]?$/i,'')));
  if(picked.length!==1)return false;
  tellWhere(picked[0]);return true;
}
function tellWhere(label){
  const found=Assist.locateAnswer(memory.seen(Date.now()),label,Date.now());
  if(found?.ambiguous){askWhich(found.ambiguous);return;}
  if(found)answer(simulatedPrefix()+found.text,{subjects:[found.hits[0].item.label]});
  else answer(notInView('the '+Assist.spokenName(Assist.bare(label))));
}
// "Where is the chair?" answers at once from memory and keeps looking for it.
function whereIs(target){
  const now=Date.now(),found=state.live?Assist.locateAnswer(memory.seen(now),target,now):null;
  if(found?.ambiguous){askWhich(found.ambiguous);return true;}
  if(!found){find(target.replace(/^(a|an) /,''));return true;}
  find(target,null,simulatedPrefix()+found.text);
  for(const hit of found.hits){
    const t=memory.tracks.get(hit.id);if(!t||found.past)continue;
    t.searchSpoken=t.searchFor=target;t.searchDir=t.item.direction;t.searchAt=now;
  }
  if(!found.past){state.searchFound=true;haptics.fire('found');}
  state.referents=[{label:found.hits[0].item.label,at:now}];
  return true;
}
function whereIsIt(){
  const now=Date.now();
  if(workflow.mode==='SEARCH'&&workflow.query){
    const hit=memory.fresh(now).find(t=>t.searchMatch===workflow.query);
    const found=hit?Assist.locateAnswer([{id:hit.id,item:hit.item,at:hit.captured,visible:true}],hit.item.label,now):Assist.locateAnswer(memory.seen(now),workflow.query,now);
    if(found?.text)answer(simulatedPrefix()+found.text);else answer(notInView(targetName())+" I'm still looking.");
    return;
  }
  const recent=state.referents.filter(r=>now-r.at<memory.recall),labels=[...new Set(recent.map(r=>r.label))];
  if(labels.length===1)tellWhere(labels[0]);
  else if(labels.length)askWhich(labels.slice(0,3));
  else answer('I am not sure which object you mean. Say, for example, where is the chair.');
}
// Returns false when there is nothing in memory, so the caller can answer another way.
function howFar(label){
  const now=Date.now(),found=Assist.locateAnswer(memory.seen(now),label,now);
  if(!found)return false;
  if(found.ambiguous)askWhich(found.ambiguous);
  else if(found.past||found.hits[0].item.steps)answer(found.text,{subjects:[found.hits[0].item.label]});
  else answer('I cannot estimate that distance. '+found.text,{subjects:[found.hits[0].item.label]});
  return true;
}
function destinationLeft(){
  if(state.guide&&state.lastFix){answer(`About ${spokenDistance(state.guide.remaining([state.lastFix.latitude,state.lastFix.longitude]))} to go.`,{kind:'route'});return;}
  if(state.guide){say('Waiting for a GPS position before I can measure the distance.');return;}
  if(state.route){answer('Last route result. '+state.routeSpeech,{kind:'route'});return;}
  say('I have no route yet. Say navigate to, followed by a destination.');
}
function nextInstruction(again){
  const guide=state.guide,steps=state.route?.steps;
  if(guide){
    const step=guide.steps[guide.next];
    answer(again&&state.guideText?state.guideText:step?`Next, ${step.instruction}.`:'There are no more instructions on this route.',{kind:'route'});
  }else if(steps?.length)answer(`The first instruction is: ${steps[0].instruction}. Say guide me to start.`,{kind:'route'});
  else say('I have no walking directions yet. Say navigate to, followed by a destination.');
}
function askDestination(){
  // Asking where to go never switches hazard monitoring off.
  if(!state.live){selectMode('NAVIGATION');return;}
  state.askDest=true;workflow.awaiting='NAVIGATION';
  $('queryForm').hidden=false;$('queryInput').value='';$('queryLabel').textContent='Where would you like to go?';
  say('Where would you like to go? Scanning continues.');
  if(!speech.enabled)$('queryInput').focus();
  updateStatus();
}
function stopNavigation(){
  if(!state.route&&!state.guide&&!state.nav.status){say('Navigation is not running.');return;}
  stopGuidance(true);state.navSeq++;state.route=null;state.mapUrl=null;state.mapsAsked=0;state.routeSpeech='';
  state.nav={status:'',name:''};state.askDest=false;workflow.awaiting=null;workflow.destination='';
  if(!state.live){
    workflow.transition('MAIN_MENU');state.phase='IDLE';$('queryForm').hidden=true;$('modeStatus').textContent='Choose assistance';
  }
  say('Navigation stopped.'+(state.live?' Scanning continues.':''));updateStatus();
}
function stopSpeaking(){
  // A deliberate press silences whatever is being said, including a warning; scanning keeps running.
  if(state.introducing){begin();return;}
  state.reading=null;state.summary=null;speech.cancel();$('srLive').textContent='';updateStatus();
}
function runFollowUp([intent,target]){
  switch(intent){
    case 'SAFETY':answer(Assist.SAFETY);return true;
    case 'UNSUPPORTED':answer(Assist.UNSUPPORTED);return true;
    case 'CONFLICT':answer('I heard two commands at once. Please say one command at a time.');return true;
    case 'SCENE':describeScene();return true;
    case 'SCENE_FRESH':environmentScan();return true;
    case 'SCENE_REPEAT':if(state.lastScene)answer('Last description: '+state.lastScene);else describeScene();return true;
    case 'READ_AGAIN':readText();return true;
    case 'READ_REPEAT':repeatReading();return true;
    case 'READ_STOP':stopReading();return true;
    case 'SPEAK_STOP':stopSpeaking();return true;
    case 'FIND_STOP':stopFind();return true;
    case 'FIND_CHANGE':changeTarget();return true;
    case 'NAV_STOP':stopNavigation();return true;
    case 'NAV_CHANGE':askDestination();return true;
    case 'NAV_REPEAT':nextInstruction(true);return true;
    case 'NAV_NEXT':nextInstruction(false);return true;
    case 'NAV_LEFT':destinationLeft();return true;
    case 'INTRO':sayIntroduction();return true;
    case 'TECH_ON':case 'TECH_OFF':setTechnical(intent==='TECH_ON');return true;
    case 'WHERE':return whereIs(target);
    case 'WHERE_IT':whereIsIt();return true;
    case 'FIND_IT':{
      const recent=[...new Set(state.referents.filter(r=>Date.now()-r.at<memory.recall).map(r=>r.label))];
      if(recent.length===1)find(Assist.spokenName(recent[0]));
      else if(recent.length)answer(`Say find, followed by ${recent.slice(0,3).map(Assist.spokenName).join(' or ')}.`);
      else answer('I am not sure what to find. Say find, followed by the object.');
      return true;}
    case 'HOW_FAR_IT':{
      const recent=[...new Set(state.referents.filter(r=>Date.now()-r.at<memory.recall).map(r=>r.label))];
      if(recent.length>1)askWhich(recent.slice(0,3));
      else if(!recent.length||!howFar(recent[0]))answer('I am not sure which object you mean. Say, for example, how far is the chair.');
      return true;}
    case 'HOW_FAR':
      if(howFar(target))return true;
      if(!state.route||!Assist.names(`${state.route.display_name||''} ${workflow.destination}`,target))return false;
      destinationLeft();return true;
  }
  return false;
}
function repeatReading(){
  if(state.lastReading)answer('Last reading. '+state.lastReading,{kind:'reading'});
  else say('There is no reading to repeat. Choose Read text first.');
}
function stopFind(){
  if(workflow.mode!=='SEARCH'){say('No search is running.');return;}
  selectMode(state.live?'ENVIRONMENT':'MAIN_MENU','',false,state.live?'Search stopped. Scanning continues.':'');
}
function changeTarget(){selectMode('SEARCH');}

// ---- onboarding ----
const INTRO='Welcome to NEXORA, your visual assistant. You can scan your surroundings, find objects, read text, or ask for directions. '+
  'Your browser will ask for the camera and microphone. Location is asked for only when you want directions. '+
  'I can miss obstacles, so keep using your cane or guide dog. Say Help at any time to hear the available commands.';
function begin(){
  if(!prefs.onboarded){prefs.onboarded=true;savePrefs();}
  state.introducing=false;selectMode('ENVIRONMENT');
}
function introduce(){
  state.introducing=true;
  $('introText').hidden=false;$('introText').textContent=INTRO;
  $('startBtn').textContent='Skip introduction';$('skipIntro').hidden=true;$('gateHint').hidden=true;
  // When speech cannot play, the text stays on screen and the button moves on.
  say(INTRO,{onDone:completed=>{
    if(!state.introducing)return;
    if(completed)begin();else $('startBtn').textContent='Continue';
  }});
}
function sayIntroduction(){closeSettings();answer(INTRO);}

function resume(){
  if(state.interrupted){
    const {mode,query}=state.interrupted;state.interrupted=null;
    selectMode(mode==='SEARCH'?mode:'ENVIRONMENT',query);return;
  }
  if(speech.enabled&&!speech.active)speech.listen(true);      // recognition is often ended while in the background
  if(!state.live)return;
  if(!state.demo){
    if(!video.srcObject?.getTracks().some(t=>t.readyState==='live')){
      const mode=workflow.mode,query=workflow.query;stopResources();
      selectMode(mode==='SEARCH'?mode:'ENVIRONMENT',query);return;
    }
    Promise.resolve(video.play()).catch(()=>{});
  }
  state.late=0;objectLane.kick();textLane.kick();
}

// ---- views ----
let viewKey='';
const drawn=new Map();
// Rebuilt only when the content changes, so a screen-reader cursor is not knocked off every 250 ms.
function fill(id,key,build){
  if(drawn.get(id)===key)return;
  drawn.set(id,key);$(id).replaceChildren(...build());
}
function element(tag,text,cls){
  const el=document.createElement(tag);
  if(text!==undefined)el.textContent=text;
  if(cls)el.className=cls;
  return el;
}
function put(id,text){const el=$(id);if(el.textContent!==text)el.textContent=text;}
function setVisible(id,visible){const el=$(id);if(el.hidden!==!visible)el.hidden=!visible;}
function render(d){
  const width=overlay.clientWidth||d?.frame.w||640,height=overlay.clientHeight||d?.frame.h||480,dpr=Math.min(2,window.devicePixelRatio||1);
  const items=!d?[]:[
    ...d.objects.map(it=>({it,role:it===d.match?'target':'object'})),
    ...d.texts.map(it=>({it,role:it===d.match?'target':'text'})),
    ...d.hazards.map(it=>({it,role:it===d.match?'target':'hazard'}))];
  const key=JSON.stringify([width,height,dpr,state.live,state.technical,d&&[d.frame,d.regions,items,d.symbols.length]]);
  if(key===viewKey)return;
  viewKey=key;
  Overlay.paint(overlay,d?{frame:d.frame,items,regions:d.regions}:null,{width,height,dpr});

  const rank={target:0,hazard:1,text:2,object:3};
  const rows=items.slice().sort((a,b)=>rank[a.role]-rank[b.role]||Number(b.it.confirmed)-Number(a.it.confirmed)).slice(0,6).map(({it,role})=>{
    const sign=it.kind==='text'?d.symbols.find(s=>String(s.box)===String(it.box)&&Assist.norm(s.label)!==Assist.norm(it.label)):null;
    const name=Overlay.short(it.label),candidate=it.confirmed===false;
    const head=role==='target'?(candidate?'Possible target: ':'Target: '):role==='hazard'?(candidate?'Possible hazard: ':'Hazard: '):role==='text'?'Text: ':candidate?'Possible: ':'';
    const detail=[candidate?'checking':'',Overlay.side(it.direction).toLowerCase(),
      it.steps?(it.steps>30?'far':`about ${it.steps} step${it.steps===1?'':'s'}`):'',
      role==='text'?(it.conf<.6?'uncertain reading':'text recognized'):'',
      it.raw==='stairs_down'?'experimental class':'',sign?`${sign.label} sign`:'',it.outdated?'older result':''].filter(Boolean).join(', ');
    return {title:head+name,detail,cls:`hit ${role}${candidate||it.outdated?' candidate':''}`};
  });
  fill('results',JSON.stringify([state.live,rows]),()=>{
    if(!rows.length){
      const empty=element('div',state.live?'Nothing recognized right now. This does not mean the way is clear.':'Start scanning to see detections.','hit empty');
      empty.setAttribute('role','listitem');return [empty];
    }
    return rows.map(row=>{
      const el=element('div',undefined,row.cls);el.setAttribute('role','listitem');
      el.appendChild(element('span',row.title,'t'));el.appendChild(element('span',row.detail,'d'));return el;});
  });
}
function renderPanels(){
  setVisible('idle',!state.live);
  setVisible('detected',state.live);

  const searching=workflow.mode==='SEARCH'&&!!workflow.query;
  setVisible('findPanel',workflow.mode==='SEARCH');
  if(workflow.mode==='SEARCH'){
    put('findTarget',searching?targetName():'Choose what to find');
    const matches=searching?Object.values(state.cache).filter(Boolean).flatMap(c=>c.tracks).filter(t=>t.searchMatch===workflow.query&&t.active&&!t.misses):[];
    const t=matches.find(x=>x.stable)||matches[0],kind=t?.matchType;
    const place=t?`${Overlay.side(t.item.direction).toLowerCase()}${t.item.steps&&t.item.kind!=='text'?`, about ${t.item.steps} steps`:''}`:'';
    put('findState',!searching?'Say it, type it, or choose one below.':
      !t?(state.searchFound?'Not in view now. Still looking.':'Searching. Not found in the current view.'):
      !t.stable?`Possible match, checking: ${place}`:
      kind==='alternative'||kind==='related'?`${kind==='related'?'Related':'Alternative'}, not exact: ${Overlay.short(t.item.label)}, ${place}`:
      `Found: ${place}`);
    setVisible('findNote',!!state.searchHint);put('findNote',state.searchHint);
  }

  setVisible('readPanel',state.readMode);
  if(state.readMode){
    const view=state.readView||{status:'',lines:[]};
    put('readState',{scanning:'Scanning for text…',read:'Text recognized. Single scan.',uncertain:'Uncertain reading. Check from another angle.',
      none:"I couldn't read the text clearly. Please try another angle.",failed:'Text recognition failed.','no answer':'Text recognition did not answer in time.'}[view.status]||'');
    fill('readLines',JSON.stringify(view.lines),()=>view.lines.map(line=>{
      const li=element('li');li.appendChild(element('span',line.label,'t'));
      const tilt=Math.abs(line.angle||0)>=5?`, tilted ${Math.round(Math.abs(line.angle))}°`:'';
      li.appendChild(element('span',(line.sure?'recognized':'uncertain')+tilt,'d'));return li;}));
  }

  const nav=state.nav,route=state.route,guide=state.guide;
  setVisible('navPanel',!!nav.status);
  if(nav.status){
    put('navName',nav.name||'Destination');put('navState',nav.status);
    const onFoot=route?.walk_distance_m!=null,far=onFoot?route.walk_distance_m:route?.distance_m,seconds=onFoot?route.walk_duration_s:route?.duration_s;
    put('navDistance',far!=null?spokenDistance(far)+(onFoot?' on foot':''):'Not available');
    const minutes=Math.max(1,Math.round(seconds/60));
    put('navTime',seconds!=null?`About ${minutes>=90?`${(minutes/60).toFixed(1)} hours`:`${minutes} min`} ${onFoot?'walking':'by road'}`:'Not available');
    const step=guide?guide.steps[guide.next]:route?.steps?.[0];
    put('navNext',step?step.instruction:'Not available');
    put('navLeft',guide&&state.lastFix?'About '+spokenDistance(guide.remaining([state.lastFix.latitude,state.lastFix.longitude])):'Not available');
    setVisible('guideBtn',!!route?.steps?.length&&!guide);setVisible('guideRepeat',!!route?.steps?.length);
    setVisible('guideStop',!!guide);setVisible('uberBtn',route?.dest_lat!=null);
  }
  const url=state.mapUrl||route?.maps_url;
  if(url)$('mapLink').href=url;
  setVisible('mapLink',!!url);

  if(state.technical)renderTechnical(searching);
}
let technicalKey='';
function renderTechnical(searching){
  const match=searching?Object.values(state.cache).filter(Boolean).flatMap(c=>c.tracks).find(t=>t.searchMatch===workflow.query&&t.active&&!t.misses):null;
  const snapshot={camera:state.camera,lanes:trace.lanes,events:trace.events,interp:trace.interp,
    query:searching?workflow.query:'',match:match?{type:match.matchType,label:match.matchAs||match.item.label}:null};
  const key=JSON.stringify([trace.revision,snapshot.camera,snapshot.query,snapshot.match]);
  if(key===technicalKey)return;
  technicalKey=key;
  AssistiveDiagnostics.render({flow:$('techFlow'),stages:$('techStages'),events:$('techEvents')},AssistiveDiagnostics.stages(snapshot),trace.events,document);
}
function showCrops(regions,frame){
  // Drawn from the frame just sent, held in memory only and replaced by the next one.
  const inOrder=regions.slice().sort((a,b)=>Math.abs(a.quad[0][1]-b.quad[0][1])<15?a.quad[0][0]-b.quad[0][0]:a.quad[0][1]-b.quad[0][1]);
  $('techCrops').replaceChildren(...inOrder.slice(0,4).map(region=>{
    const crop=Overlay.straighten(document,canvases.text,region.quad,frame);if(!crop)return null;
    crop.setAttribute('role','img');crop.setAttribute('aria-label',region.read?'Straightened region, read':'Straightened region, not readable');
    return crop;}).filter(Boolean));
}
function setTechnical(on,silent){
  state.technical=trace.enabled=on;trace.clear();viewKey=technicalKey='';
  $('app').classList.toggle('technical',on);$('technical').hidden=!on;$('techBtn').setAttribute('aria-pressed',on);
  if(!on)$('techCrops').replaceChildren();
  closeSettings();updateStatus();drawCurrent();
  if(silent)return;
  say(on?'Technical view is on.':'Technical view is off.');
  if(!speech.enabled)$(on?'techTitle':'modeStatus').focus?.();
}

$('readBtn').onclick=$('readAgain').onclick=readText;
$('readRepeat').onclick=repeatReading;$('readStop').onclick=stopReading;
$('findChange').onclick=changeTarget;$('findStop').onclick=stopFind;
$('silenceBtn').onclick=stopSpeaking;
$('guideBtn').onclick=startGuidance;$('guideRepeat').onclick=()=>nextInstruction(true);
$('guideStop').onclick=()=>stopGuidance();$('navStop').onclick=stopNavigation;$('navChange').onclick=askDestination;
$('uberBtn').onclick=openUber;
$('mapLink').onclick=()=>say('Opening Google Maps. Scanning pauses while you are away from Nexora.');
$('introBtn').onclick=sayIntroduction;
$('techBtn').onclick=()=>setTechnical(!state.technical);$('techExit').onclick=()=>setTechnical(false);
