/* DOM/API test doubles exercise the actual app entry point, not real model accuracy. */
const {test}=require('node:test');const assert=require('node:assert/strict');
const fs=require('node:fs');const vm=require('node:vm');
// deferStart: utterance.onstart fires only on begin(), as in real browsers where it is asynchronous.
// recognition:false models a browser without SpeechRecognition. The clock starts at a realistic value so rate-limited notices are not hidden.
function fixture({deferStart=false,recognition=true,firstRun=false}={}){
  const nodes=new Map(),listeners={},requests=[],spoken=[],opened=[],timers=new Map();let timer=0,now=1e9,cameraCalls=0;
  class Element{
    constructor(){this.style={};this.dataset={};this.classList={add(){},remove(){},toggle(){}};this.value='';this.readyState=1;this.videoWidth=640;this.videoHeight=480;this.children={};}
    querySelector(s){return this.children[s]??=new Element();} addEventListener(name,fn){(this.events??={})[name]=fn;} removeEventListener(){} focus(){} remove(){} replaceChildren(){} appendChild(){} setAttribute(k,v){(this.attrs??={})[k]=String(v);}
    getContext(){return new Proxy({measureText:()=>({width:20})},{get:(o,k)=>o[k]||(()=>{})});}
    toBlob(fn){fn(new Blob(['image']));} play(){return Promise.resolve();}
  }
  const document={getElementById:id=>{if(!nodes.has(id))nodes.set(id,new Element());return nodes.get(id);},createElement:()=>new Element(),
    querySelectorAll:()=>[],addEventListener:(name,fn)=>{listeners[name]=fn;},hidden:false};
  class Recognition{constructor(){fixture.rec=this;}start(){this.onstart?.();}abort(){this.onend?.();}}
  const synth={speaking:false,onvoiceschanged:null,getVoices:()=>[],cancel(){this.speaking=false;},speak(u){this.speaking=true;spoken.push(u);if(!deferStart)u.onstart?.();}};
  const track={readyState:'live',stop(){this.readyState='ended';}};
  const response=(lane)=>({frame:{w:640,h:480},objects:[],hazards:[],texts:[],symbols:[],match:null,component_errors:[],ms:10,
    object_active:lane==='objects',ocr_active:lane==='text',frame_quality:'normal'});
  const context={console,document,URLSearchParams,AbortController,AbortSignal,Blob,FormData,performance,
    Date:class extends Date{static now(){return now;}},
    navigator:{mediaDevices:{getUserMedia:async()=>{cameraCalls++;track.readyState='live';return {getTracks:()=>[track]};}},
      geolocation:{getCurrentPosition:ok=>ok({coords:{latitude:12,longitude:76}})}},
    localStorage:{getItem:k=>k==='nx_prefs'&&!firstRun?'{"onboarded":true}':null,setItem(){}},screen:{orientation:{angle:0}},crypto:{randomUUID:()=>String(Math.random())},
    location:{assign:url=>opened.push(url)},SpeechRecognition:recognition?Recognition:undefined,speechSynthesis:synth,SpeechSynthesisUtterance:class{constructor(text){this.text=text;}},
    setTimeout:(fn,ms)=>{timers.set(++timer,{fn,at:now+ms});return timer;},clearTimeout:id=>timers.delete(id),setInterval:()=>0,
    fetch:async(url,opts)=>{requests.push(url);return {ok:true,status:200,json:async()=>url.includes('config')?{}:url.includes('health')?{ready:true,object_schema:'coco'}:response(url.endsWith('objects')?'objects':'text')};},
    addEventListener:(name,fn)=>listeners[name]=fn};
  context.window=context;vm.createContext(context);
  for(const file of ['workflow','speech','realtime','haptics','guidance','assist','overlay','diagnostics','app'])vm.runInContext(fs.readFileSync(`web/${file}.js`,'utf8'),context);
  const tick=ms=>{now+=ms;const due=[...timers].filter(([,t])=>t.at<=now);for(const [id,t] of due){timers.delete(id);t.fn();}};
  const flush=async()=>{for(let i=0;i<30;i++)await Promise.resolve();};
  const end=()=>{synth.speaking=false;spoken.at(-1)?.onend?.();},begin=()=>spoken.at(-1)?.onstart?.();
  const rec=fixture.rec,hear=text=>rec.onresult({resultIndex:0,results:[Object.assign([{transcript:text}],{isFinal:true})]});
  // stop() is the full stop (camera and microphone), as the Stop and Close buttons request it.
  return {context,nodes,listeners,requests,spoken,opened,tick,flush,end,begin,hear,cameraCalls:()=>cameraCalls,
    run:s=>vm.runInContext(s,context),stop:()=>vm.runInContext("selectMode('STOPPED','',true)",context)};
}
test('welcome -> spoken start scanning -> both inference lanes; Stop clears actual resources',async()=>{
  const f=fixture();f.listeners.load();await f.flush(); // the greeting waits for the real backend state
  assert.match(f.spoken[0].text,/^Welcome to Nexora, your visual assistant\. Say Help at any time\.$/);
  f.end();f.tick(650);
  fixture.rec.onresult({resultIndex:0,results:[Object.assign([{transcript:'start scanning'}],{isFinal:true})]});
  await f.flush();
  assert.equal(f.run('state.live'),true);assert.equal(f.cameraCalls(),1);
  assert.ok(f.requests.includes('/api/detect/objects'));assert.ok(f.requests.includes('/api/detect/text'));
  await f.stop();assert.equal(f.run('video.srcObject'),null);assert.equal(f.run('speech.enabled'),false);
  assert.match(f.nodes.get('componentStatus').textContent,/Camera: off/);
});
test('navigation asks before opening Maps: yes opens, no returns to the menu, stop cancels the handoff',async()=>{
  const f=fixture();await f.run("selectMode('NAVIGATION','Mysore Palace')");
  assert.match(f.spoken.at(-1).text,/Would you like me to open Google Maps\? Say yes or no\.$/);
  f.end();assert.equal(f.opened.length,0); // a finished sentence never navigates away
  f.run("handleCommand('yes')");assert.equal(f.spoken.at(-1).text,'Opening Google Maps.');
  assert.equal(f.opened.length,0);f.end();assert.equal(f.opened.length,1);
  assert.equal(new URL(f.opened[0]).searchParams.get('origin'),'12,76');
  // Not scanning: distance and time looks the remembered destination up again and asks again.
  f.run("handleCommand('distance and time')");await f.flush();f.end();assert.equal(f.opened.length,1);
  f.run("handleCommand('open maps')");f.end();assert.equal(f.opened.length,2);
  assert.equal(new URL(f.opened[1]).searchParams.get('destination'),'Mysore Palace');
  await f.run("selectMode('NAVIGATION','Other place')");f.end();f.run("handleCommand('no')");
  assert.equal(f.run('workflow.mode'),'MAIN_MENU');assert.match(f.spoken.at(-1).text,/^Okay, Google Maps was not opened\./);
  f.end();const count=f.spoken.length;f.run("handleCommand('yes')");assert.equal(f.spoken.length,count); // nothing is waiting for a yes
  await f.run("selectMode('NAVIGATION','Other place')");f.end();f.run("handleCommand('yes')");await f.stop();f.end();
  assert.equal(f.opened.length,2);
});
test('an unanswered Maps question stops waiting; a typed yes or a later open maps still works',async()=>{
  const f=fixture();await f.run("selectMode('NAVIGATION','Mysore Palace')");f.end();
  f.tick(29000);f.run('mapsPromptExpired()');assert.equal(f.run('workflow.awaiting'),'MAPS');
  f.nodes.get('queryInput').value='yes';f.nodes.get('queryForm').onsubmit({preventDefault(){}});f.end();
  assert.equal(f.opened.length,1);assert.equal(f.run('workflow.destination'),'Mysore Palace');
  await f.run("selectMode('NAVIGATION','Mysore Palace')");f.end();
  f.tick(31000);f.run('mapsPromptExpired()');assert.match(f.spoken.at(-1).text,/^Google Maps was not opened\./);f.end();
  f.run("handleCommand('yes')");f.end();assert.equal(f.opened.length,1);
  f.run("handleCommand('open maps')");f.end();assert.equal(f.opened.length,2);
});
test('one-time environment summary returns to monitoring and ignores repeat completions',async()=>{
  const f=fixture();await f.run("selectMode('ENVIRONMENT')");await f.flush();
  f.end();await f.run('environmentScan()');await f.flush();
  // Both independent requests have completed; an additional completion cannot resummarize.
  f.run('finishSummary(true)');f.end();f.run('finishSummary(true)');f.end();
  assert.equal(f.spoken.filter(u=>u.text.startsWith('I cannot identify enough objects')).length,1);
  assert.equal(f.run('state.live'),true);assert.equal(f.run('state.summary'),null);await f.stop();
});
test('camera permission failure leaves no scanning jobs and reports a recoverable error',async()=>{
  const f=fixture();f.context.navigator.mediaDevices.getUserMedia=async()=>{throw new Error('denied');};
  await f.run("selectMode('ENVIRONMENT')");
  assert.equal(f.run('state.live'),false);assert.equal(f.run('state.phase'),'ERROR');
  assert.equal(f.requests.some(x=>x.includes('/api/detect/')),false);
  assert.match(f.spoken.at(-1).text,/Camera access is unavailable\. Please allow camera permission\./);await f.stop();
});
test('late OCR response is discarded rather than painting an old camera frame',async()=>{
  const f=fixture();const normal=f.context.fetch;let release;
  f.context.fetch=(url,opts)=>url==='/api/detect/text'?new Promise(resolve=>release=resolve):normal(url,opts);
  await f.run("selectMode('ENVIRONMENT')");await f.flush();assert.ok(release);
  f.tick(5000);
  release({ok:true,json:async()=>({frame:{w:640,h:480},texts:[{label:'OLD SIGN',box:[0,0,100,100],kind:'text',conf:.9}],objects:[],hazards:[],symbols:[],component_errors:[],match:null})});
  await f.flush();assert.equal(f.run('state.cache.text'),null);assert.equal(f.run('state.textStatus'),'waiting for current frame');await f.stop();
});

test('Start supports repeated spoken commands; passive clicks and visibility do not trigger speech or stop voice',async()=>{
  const f=fixture();
  for(const id of ['stage','gate']){
    const element=f.context.document.getElementById(id);
    assert.equal(element.onclick,undefined);assert.equal(element.events?.click,undefined);
    assert.equal(element.onkeydown,undefined);
  }
  f.nodes.get('startBtn').onclick();await f.flush();f.end();f.tick(650);
  for(const command of ['help','find exit','find washroom','start scanning']){
    assert.equal(f.run('speech.recState'),'listening');
    fixture.rec.onresult({resultIndex:0,results:[Object.assign([{transcript:command}],{isFinal:true})]});
    await f.flush();f.end();f.tick(650);
    assert.equal(f.run('speech.enabled'),true);
  }
  assert.equal(f.cameraCalls(),1);
  const count=f.spoken.length;f.context.document.hidden=true;f.listeners.visibilitychange();
  assert.equal(f.spoken.length,count);assert.equal(f.run('speech.enabled'),true);
  f.context.document.hidden=false;f.listeners.visibilitychange();
  await f.stop();f.end();f.tick(5000);assert.equal(f.run('speech.enabled'),false);
});

test('navigation speaks the real route distance and time before opening Maps',async()=>{
  const f=fixture();const normal=f.context.fetch;const posted=[];
  const route={resolved:true,maps_url:'https://www.google.com/maps/dir/?api=1&destination=12.3%2C76.6',
    speech:'Mysore Palace is approximately 9.0 kilometres away. Estimated travel time by road is 20 minutes.'};
  f.context.fetch=async(url,opts)=>{if(url!=='/api/navigation')return normal(url,opts);
    posted.push(JSON.parse(opts.body));return {ok:true,status:200,json:async()=>route};};
  await f.run("selectMode('NAVIGATION','Mysore Palace')");
  assert.deepEqual(posted,[{destination:'Mysore Palace',latitude:12,longitude:76}]);
  assert.equal(f.spoken.at(-1).text,'Mysore Palace is approximately 9.0 kilometres away. Estimated travel time by road is 20 minutes. Would you like me to open Google Maps? Say yes or no.');
  f.end();assert.equal(f.opened.length,0);f.run("handleCommand('yes')");f.end();assert.deepEqual(f.opened,[route.maps_url]);
  // An unresolved lookup never invents numbers: Maps is offered by name instead.
  f.context.fetch=async(url,opts)=>url==='/api/navigation'?{ok:true,status:200,json:async()=>({resolved:false,speech:'x',maps_url:'y'})}:normal(url,opts);
  await f.run("selectMode('NAVIGATION','Atlantis')");
  assert.doesNotMatch(f.spoken.at(-1).text,/kilometres|minutes/);assert.match(f.spoken.at(-1).text,/I could not get the distance and travel time/);
  f.end();f.run("handleCommand('open maps')");f.end();
  assert.equal(new URL(f.opened[1]).searchParams.get('destination'),'Atlantis');
  // The server's reason is spoken as given, and an HTTP error is named as one.
  f.context.fetch=async(url,opts)=>url==='/api/navigation'?{ok:true,status:200,json:async()=>({resolved:false,error:'destination_not_found',
    speech:"I couldn't find xyzzy. Please try a different name.",maps_url:'y'})}:normal(url,opts);
  await f.run("selectMode('NAVIGATION','xyzzy')");
  assert.match(f.spoken.at(-1).text,/^I couldn't find xyzzy\. Please try a different name\. Google Maps may still find it\. /);
  f.end();f.run("handleCommand('no')");f.end();
  f.context.fetch=async(url,opts)=>url==='/api/navigation'?{ok:false,status:500,json:async()=>({})}:normal(url,opts);
  await f.run("selectMode('NAVIGATION','Mysore Palace')");
  assert.match(f.spoken.at(-1).text,/^The directions service returned an error\. /);assert.doesNotMatch(f.spoken.at(-1).text,/kilometres|minutes/);
});

test('demo mode replays recorded scenes without a camera and labels simulated scenes',async()=>{
  const f=fixture();const scenesSent=[];
  const stairs={label:'stairs going down',raw:'stairs_down',kind:'hazard',box:[200,500,440,900],conf:.9,critical:true,
    direction:'straight ahead',proximity:'very close',steps:null};
  const scenes=[{index:0,id:'a',description:'corridor',simulated:false,image:'/demo/images/a.jpg',seconds:8},
    {index:1,id:'b',description:'simulated stairs',simulated:true,image:'/demo/images/b.jpg',seconds:8}];
  f.context.fetch=async(url,opts)=>{f.requests.push(url);let body;
    if(url.includes('config'))body={};
    else if(url.includes('health'))body={ready:true,demo:true,object_schema:'coco'};
    else if(url.includes('/api/demo/scenes'))body={scenes};
    else{const scene=Number(opts.body.get('scene'));scenesSent.push(scene);
      body={frame:{w:720,h:960},objects:[],hazards:url.endsWith('objects')&&scene===1?[stairs]:[],texts:[],symbols:[],
        match:null,component_errors:[],ms:5,frame_quality:'normal',demo:true};}
    return {ok:true,status:200,json:async()=>body};};
  await f.run("selectMode('ENVIRONMENT')");await f.flush();
  assert.equal(f.cameraCalls(),0);assert.equal(f.run('state.live'),true);
  assert.ok(f.spoken.some(u=>u.text.startsWith('Demo mode. I am replaying recorded scenes, not the live camera.')));
  assert.ok(scenesSent.length>=2&&scenesSent.every(s=>s===0));
  assert.match(f.nodes.get('demoBanner').textContent,/DEMO MODE · recorded scene 1 of 2 · corridor/);
  assert.match(f.nodes.get('componentStatus').textContent,/Camera: not used \(demo, recorded scenes\)/);
  f.end();f.tick(8000);await f.flush();
  assert.ok(scenesSent.includes(1));
  assert.match(f.nodes.get('demoBanner').textContent,/SIMULATED/);
  assert.ok(f.spoken.some(u=>u.text.startsWith('Simulated. Warning. stairs going down')),f.spoken.map(u=>u.text).join(' | '));
  await f.stop();assert.equal(f.nodes.get('demoBanner').hidden,true);assert.equal(f.cameraCalls(),0);
});

// A scene the fake server returns for every frame; a test can change it between frames.
function withScene(f,scene){
  const normal=f.context.fetch;
  f.context.fetch=async(url,opts)=>{const r=await normal(url,opts);if(!url.includes('/api/detect/'))return r;
    const d=await r.json();Object.assign(d,url.endsWith('objects')?{objects:scene.objects||[],hazards:scene.hazards||[]}:{texts:scene.texts||[],match:scene.match||null});
    return {ok:true,status:200,json:async()=>d};};
  return scene;
}
const item=(label,kind,steps,x)=>({label,raw:label,kind,box:[x,100,x+80,300],conf:.9,steps,direction:'ahead'});
const drain=async f=>{for(let i=0;i<8;i++){f.end();await f.flush();}};

test('spoken stop scanning turns the camera off but keeps listening; stop microphone ends listening',async()=>{
  const f=fixture();f.nodes.get('startBtn').onclick();await f.flush();f.end();f.tick(650);
  f.hear('stop scanning');await f.flush();
  assert.equal(f.run('video.srcObject'),null);assert.equal(f.run('state.live'),false);assert.equal(f.run('speech.enabled'),true);
  assert.equal(f.spoken.at(-1).text,'Scanning stopped. Camera is off. Say start scanning to resume.');
  f.end();f.tick(650);assert.equal(f.run('speech.recState'),'listening');
  f.hear('start scanning');await f.flush();
  assert.equal(f.run('state.live'),true);assert.equal(f.cameraCalls(),2);
  f.end();f.tick(650);f.hear('stop microphone');await f.flush();f.end();f.tick(5000);
  assert.equal(f.run('speech.enabled'),false);assert.equal(f.run('state.live'),false);
});

test('how far is it answers from the current view without stopping the scan or opening Maps',async()=>{
  const f=fixture();withScene(f,{objects:[{...item('chair','object',4,100),direction:'on your left'}]});
  await f.run("selectMode('ENVIRONMENT')");await f.flush();
  f.run("handleCommand('how far is it')");assert.match(f.spoken.at(-1).text,/^Nothing with a measurable distance is in view\./);
  f.tick(400);await f.flush(); // second frame: the chair is now a stable detection
  f.run("handleCommand('how far is it')");
  assert.equal(f.spoken.at(-1).text,'Closest: chair, approximately 4 steps, on your left.');
  assert.equal(f.run('state.live'),true);assert.equal(f.opened.length,0);assert.equal(f.run('workflow.mode'),'ENVIRONMENT');await f.stop();
});

test('hazards outrank sign text and objects, closest first; incidental text is not read; hazards-only keeps every hazard',async()=>{
  const scene=()=>({objects:[item('cup','object',2,10)],hazards:[item('person','hazard',6,200),item('chair','hazard',3,400)],
    texts:[item('EXIT','text',5,300),item('Terms and conditions apply to all offers','text',5,500)]});
  const f=fixture();withScene(f,scene());
  await f.run("selectMode('ENVIRONMENT')");await f.flush();f.end();
  f.tick(400);await f.flush();await drain(f);
  const heard=f.spoken.map(u=>u.text),at=label=>heard.findIndex(t=>t.startsWith(label+','));
  assert.ok(at('chair')>0&&at('chair')<at('person')&&at('person')<at('cup'),heard.join(' | '));
  f.tick(2000);await f.flush();await drain(f);
  assert.ok(f.spoken.some(u=>u.text==='EXIT, approximately 5 steps, ahead.'));
  assert.equal(f.spoken.some(u=>u.text.startsWith('Terms and conditions')),false);await f.stop();
  const g=fixture();withScene(g,scene());g.run('state.hazOnly=true');
  await g.run("selectMode('ENVIRONMENT')");await g.flush();g.end();
  g.tick(400);await g.flush();await drain(g);g.tick(2000);await g.flush();await drain(g);
  const only=g.spoken.map(u=>u.text);
  assert.ok(only.some(t=>t.startsWith('chair,'))&&only.some(t=>t.startsWith('person,')),only.join(' | '));
  assert.equal(only.some(t=>t.startsWith('cup,')||t.startsWith('EXIT,')),false);await g.stop();
});

test('environment summary is not cut when a detection flickers out',async()=>{
  const f=fixture();const scene=withScene(f,{objects:[item('chair','object',4,100)]});
  await f.run("selectMode('ENVIRONMENT')");await f.flush();f.end();f.tick(400);await f.flush();await drain(f);
  f.run("handleCommand('help')"); // the summary has to wait behind this sentence
  await f.run('environmentScan()');await f.flush();
  assert.match(f.run('speech.queue[0].key'),/^summary-/);
  scene.objects=[];f.tick(400);await f.flush();f.run('drawCurrent()'); // the chair misses a frame while the summary waits
  f.end();assert.equal(f.spoken.at(-1).text,'I can see a chair about 4 steps away ahead.');
  f.run('drawCurrent()');assert.match(f.run('speech.active.key'),/^summary-/);await f.stop();
});

test('a keyword search that finds nothing ends after 90 seconds and monitoring continues',async()=>{
  const f=fixture();await f.run("selectMode('SEARCH','pharmacy')");await f.flush();
  f.tick(60000);await f.flush();assert.equal(f.run('workflow.mode'),'SEARCH');
  f.tick(31000);await f.flush();
  assert.equal(f.run('workflow.mode'),'ENVIRONMENT');assert.equal(f.run('workflow.query'),'');assert.equal(f.run('state.live'),true);
  assert.equal(f.spoken.at(-1).text,"I couldn't find pharmacy. Search stopped. Scanning continues.");await f.stop();
});

test('greeting and scan start report a backend that is not ready, then announce when it is',async()=>{
  const f=fixture();const normal=f.context.fetch;let ready=false;
  f.context.fetch=async(url,opts)=>url.includes('health')?{ok:true,status:200,json:async()=>({ready,object_schema:'coco'})}:normal(url,opts);
  f.listeners.load();await f.flush();
  assert.equal(f.spoken.at(-1).text,'Welcome to Nexora, your visual assistant. The vision system is not ready yet. Say start scanning and I will begin as soon as it is.');
  await f.run("selectMode('ENVIRONMENT')");await f.flush();
  assert.equal(f.spoken.at(-1).text,'Camera is on. The vision system is not ready yet. Scanning will begin automatically.');
  assert.equal(f.requests.some(x=>x.includes('/api/detect/')),false);
  ready=true;f.tick(400);await f.flush();f.end();
  assert.equal(f.spoken.at(-1).text,'The vision system is ready. Scanning has started.');
  assert.ok(f.requests.includes('/api/detect/objects'));await f.stop();
});

test('voice calibrate explains instead of opening a visual dialog; first tap requests iOS motion permission',()=>{
  const f=fixture();let asked=0;
  f.context.prompt=()=>{throw new Error('a blocking dialog must not open from a voice command');};
  f.run("handleCommand('calibrate')");assert.match(f.spoken.at(-1).text,/sighted helper/);
  f.context.DeviceOrientationEvent={requestPermission:()=>{asked++;return Promise.resolve('granted');}};
  f.listeners.click();assert.equal(asked,1);
});

// The 250 ms re-announce loop (setInterval is not run by the fixture).
const retry=f=>f.run('for(const t of memory.fresh(Date.now()).sort(byUrgency))announceTrack(t)');

test('a requested summary is not cut or pushed out by ordinary hazards, and no hazard is then spoken twice',async()=>{
  const f=fixture({deferStart:true}); // onstart arrives late, as in real browsers
  withScene(f,{hazards:[item('chair','hazard',2,10),item('table','hazard',3,170),item('bench','hazard',4,330),item('person','hazard',6,490)]});
  await f.run('environmentScan()');await f.flush(); // from the start screen: the summary waits behind "Live monitoring started."
  f.tick(400);await f.flush();retry(f);
  assert.equal(f.run('speech.queue.map(x=>x.key.split("-")[0]).join()'),'summary');
  f.end();assert.match(f.run('speech.active.key'),/^summary-/);
  f.tick(400);await f.flush();retry(f); // the summary is being spoken; onstart has not been delivered yet
  assert.match(f.run('speech.active.key'),/^summary-/);
  assert.equal(f.spoken.at(-1).text,'I can see a chair about 2 steps away ahead, a table about 3 steps away ahead, and a bench about 4 steps away ahead.');
  f.begin();f.end();f.tick(400);await f.flush();retry(f);f.begin();await drain(f);
  const heard=f.spoken.map(u=>u.text);
  assert.equal(heard.filter(t=>t.startsWith('person,')).length,1,heard.join(' | ')); // the one hazard the summary left out
  assert.equal(heard.some(t=>/^(chair|table|bench),/.test(t)),false,heard.join(' | '));await f.stop();
});

test('a summary that no frame answered never reports an empty scene; a half-answered one says which half',async()=>{
  const f=fixture();const normal=f.context.fetch;
  f.context.fetch=async(url,opts)=>url.includes('health')?{ok:true,status:200,json:async()=>({ready:false,object_schema:'coco'})}:normal(url,opts);
  await f.run('environmentScan()');await f.flush();f.tick(12500);f.run('finishSummary(true)');await drain(f);
  const heard=f.spoken.map(u=>u.text);
  assert.equal(f.requests.some(x=>x.includes('/api/detect/')),false);
  assert.equal(heard.some(t=>/cannot identify enough|I can see/.test(t)),false,heard.join(' | '));
  assert.ok(heard.includes('I could not scan the surroundings. The vision system is not ready yet. Scanning will begin automatically.'),heard.join(' | '));await f.stop();
  const g=fixture();withScene(g,{objects:[item('chair','object',4,100)]});const base=g.context.fetch;
  g.context.fetch=(url,opts)=>url==='/api/detect/text'?new Promise(()=>{}):base(url,opts); // OCR never answers
  await g.run("selectMode('ENVIRONMENT')");await g.flush();g.end();
  await g.run('environmentScan()');await g.flush();
  assert.equal(g.spoken.at(-1).text,'Scanning your surroundings.'); // the request is acknowledged at once
  g.run('finishSummary(true)');g.end();
  assert.equal(g.spoken.at(-1).text,'Text recognition did not respond. I can see a chair about 4 steps away ahead.');await g.stop();
});

test('the search timeout never denies a find it announced and never cuts a critical warning',async()=>{
  const exit=item('EXIT','text',5,300);
  const f=fixture();const scene=withScene(f,{texts:[exit],match:exit});
  await f.run("selectMode('SEARCH','exit')");await f.flush();f.end();
  f.tick(2000);await f.flush();
  assert.equal(f.spoken.at(-1).text,'I found exit. EXIT, approximately 5 steps, ahead.');f.end();
  scene.texts=[];scene.match=null;f.tick(60000);await f.flush();f.tick(31000);await f.flush(); // the sign left the view long ago
  assert.equal(f.run('workflow.mode'),'ENVIRONMENT');
  assert.equal(f.spoken.at(-1).text,'Search for exit ended. Scanning continues.');
  assert.equal(f.spoken.some(u=>/couldn't find|not found exit/.test(u.text)),false);await f.stop();
  const g=fixture();const view=withScene(g,{});
  await g.run("selectMode('SEARCH','pharmacy')");await g.flush();g.end();
  g.tick(60000);await g.flush();await drain(g);
  view.hazards=[{...item('stairs going down','hazard',null,200),critical:true}];
  g.tick(31000);await g.flush(); // the warning starts in the very frame in which the search would time out
  assert.match(g.run('speech.active.text'),/^Warning\. stairs going down/);assert.equal(g.run('workflow.mode'),'SEARCH');
  g.end();g.tick(400);await g.flush();
  assert.equal(g.spoken.at(-1).text,"I couldn't find pharmacy. Search stopped. Scanning continues.");
  assert.equal(g.spoken.filter(u=>u.text.startsWith('Warning.')).length,1);await g.stop();
});

test('leaving live monitoring is always said; cancel ends a search but not monitoring; touch wording names visible controls',async()=>{
  const f=fixture();f.nodes.get('startBtn').onclick();await f.flush();f.end();f.tick(650);
  f.hear('find exit');await f.flush();assert.equal(f.run('workflow.mode'),'SEARCH');f.end();f.tick(650);
  f.hear('never mind');await f.flush();
  assert.equal(f.run('workflow.mode'),'ENVIRONMENT');assert.equal(f.run('state.live'),true);assert.equal(f.spoken.at(-1).text,'Monitoring continues.');
  f.end();f.tick(650);const count=f.spoken.length;f.hear('cancel');await f.flush();
  assert.equal(f.run('state.live'),true);assert.equal(f.spoken.length,count); // nothing to cancel: monitoring is untouched
  f.hear('menu');await f.flush();assert.equal(f.run('state.live'),false);
  assert.equal(f.spoken.at(-1).text,'Scanning stopped. Camera is off. Say start scanning, find something, navigate, or help.');
  f.end();f.tick(650);f.hear('start scanning');await f.flush();f.end();f.tick(650);
  f.hear('navigate to Mysore Palace');await f.flush();
  assert.equal(f.run('state.live'),true);assert.match(f.spoken.at(-1).text,/Would you like me to open Google Maps\? Say yes or no\.$/);
  f.end();f.tick(650);f.hear('no');await f.flush();   // declining Maps leaves scanning on
  assert.equal(f.run('state.live'),true);assert.equal(f.spoken.at(-1).text,'Okay, Google Maps was not opened. Scanning continues.');
  f.run('toggleVoice()');assert.equal(f.spoken.at(-1).text,'Voice commands off. Use the Voice button to turn them on.');await f.stop();
  // Touch only (voice off): the scanning controls are hidden once stopped, so the instruction names the buttons that remain.
  const g=fixture();await g.run("selectMode('ENVIRONMENT')");await g.flush();g.nodes.get('liveBtn').onclick();
  assert.equal(g.spoken.at(-1).text,'Scanning stopped. Camera is off. Press Start scanning to resume.');
  assert.equal(g.nodes.get('controls').hidden,true);
  g.nodes.get('menuBtn').onclick();assert.equal(g.spoken.at(-1).text,'Choose Start scanning, Find something or Navigate.');
  await g.stop();assert.equal(g.spoken.at(-1).text,'Stopped. Camera and microphone are off. Press Start scanning to resume.');
});

test('after the Maps question expires a typed open maps or yes still opens the ready route; a late repeat is not cut',async()=>{
  const f=fixture();const type=text=>{f.nodes.get('queryInput').value=text;f.nodes.get('queryForm').onsubmit({preventDefault(){}});};
  await f.run("selectMode('NAVIGATION','Mysore Palace')");f.end();
  f.tick(28000);f.run("handleCommand('repeat')");f.tick(3000);f.run('mapsPromptExpired()');
  assert.match(f.spoken.at(-1).text,/Say yes or no\.$/);assert.equal(f.run('workflow.awaiting'),'MAPS'); // the repeated question is still being spoken
  f.end();f.tick(29000);f.run('mapsPromptExpired()');assert.equal(f.run('workflow.awaiting'),'MAPS');
  f.tick(2000);f.run('mapsPromptExpired()');assert.equal(f.run('workflow.awaiting'),null);f.end();
  type('open maps');f.end();assert.equal(f.opened.length,1);
  type('yes');f.end();assert.equal(f.opened.length,2);
  assert.equal(f.run('workflow.destination'),'Mysore Palace');assert.equal(f.run('workflow.mode'),'NAVIGATION');
});

test('mute is confirmed aloud; while muted, hazards and the summary go to the screen-reader region instead of speech',async()=>{
  const f=fixture();withScene(f,{objects:[item('cup','object',2,10)],hazards:[item('chair','hazard',3,400)]});
  await f.run("selectMode('ENVIRONMENT')");await f.flush();
  f.run("handleCommand('mute')");assert.match(f.spoken.at(-1).text,/^Sound off\. Hazard warnings are silenced too/);f.end();
  const count=f.spoken.length;f.tick(400);await f.flush();
  assert.equal(f.nodes.get('srLive').textContent,'chair, approximately 3 steps, ahead.');
  await f.run('environmentScan()');await f.flush();
  assert.equal(f.nodes.get('srLive').textContent,'I can see a chair about 3 steps away ahead and a cup about 2 steps away ahead.');
  f.nodes.get('hazOnly').onclick();assert.equal(f.nodes.get('hazOnly').attrs['aria-pressed'],'true');
  assert.equal(f.spoken.length,count);assert.equal(f.nodes.get('muteBtn').attrs['aria-pressed'],'true');
  f.run("handleCommand('unmute')");assert.equal(f.spoken.at(-1).text,'Sound on.');await f.stop();
});

test('a browser without speech recognition is told to use the buttons, never to speak',async()=>{
  const f=fixture({recognition:false});f.listeners.load();await f.flush();
  assert.equal(f.spoken.at(-1).text,'Welcome to Nexora, your visual assistant. Say Help at any time. Voice commands are not available in this browser, so use the buttons.');
  f.end();f.run('toggleVoice()');assert.equal(f.spoken.at(-1).text,'Voice commands are not available in this browser. Use the on-screen buttons.');
  f.run("selectMode('MAIN_MENU')");assert.equal(f.spoken.at(-1).text,'Choose Start scanning, Find something or Navigate.');
});

test('a health check that returns after Stop does not switch the microphone back on',async()=>{
  const f=fixture();const normal=f.context.fetch;let release;
  f.context.fetch=(url,opts)=>url.includes('health')?new Promise(r=>release=()=>r({ok:true,status:200,json:async()=>({ready:true,object_schema:'coco'})})):normal(url,opts);
  f.listeners.load();await f.flush();
  f.nodes.get('startBtn').onclick();await f.flush();assert.equal(f.run('speech.enabled'),true);
  await f.stop();assert.equal(f.run('speech.enabled'),false);
  release();await f.flush();
  assert.equal(f.run('speech.enabled'),false);assert.equal(f.spoken.some(u=>u.text.startsWith('Welcome')),false);
});

test('the camera-permission hint is spoken only while that request is still wanted; the not-ready state is said once',async()=>{
  const setup=()=>{const f=fixture();const normal=f.context.fetch;
    f.context.fetch=async(url,opts)=>url.includes('health')?{ok:true,status:200,json:async()=>({ready:false,object_schema:'coco'})}:normal(url,opts);
    f.context.navigator.mediaDevices.getUserMedia=()=>new Promise(()=>{});return f;}; // the browser prompt stays open
  const f=setup();f.run("selectMode('ENVIRONMENT')");await f.flush();f.end();f.tick(6000);await drain(f);
  const heard=f.spoken.map(u=>u.text);
  assert.equal(heard.at(-1),'Waiting for camera permission. Choose Allow in the browser prompt.');
  assert.equal(heard.some(t=>t.startsWith('Vision models are loading')),false,heard.join(' | '));
  const g=setup();g.run("selectMode('ENVIRONMENT')");await g.flush();g.run("handleCommand('menu')");g.end();g.tick(6000);await drain(g);
  assert.equal(g.spoken.some(u=>u.text.startsWith('Waiting for camera permission')),false);
});

test('speech failures reach the screen reader once: a blocked greeting is replayed on the first tap; microphone errors are only voiced',async()=>{
  const f=fixture();f.listeners.load();await f.flush();
  f.spoken.at(-1).onerror(); // the browser refused to speak before any gesture
  assert.match(f.nodes.get('srLive').textContent,/^Welcome to Nexora,/);
  assert.match(f.nodes.get('gateHint').textContent,/^Welcome to Nexora,.*Use Start Nexora to continue\.$/);
  const count=f.spoken.length;f.listeners.click();
  assert.equal(f.spoken.length,count+1);assert.match(f.spoken.at(-1).text,/^Welcome to Nexora,/);
  assert.equal(f.nodes.get('srLive').textContent,''); // voiced again, so not also handed to the screen reader
  f.end();fixture.rec.onerror({error:'not-allowed'});
  assert.equal(f.spoken.at(-1).text,'Microphone unavailable. Enable microphone access or use the controls.');
  assert.equal(f.nodes.get('srLive').textContent,'');
});

test('a frame that cannot be captured is reported aloud, not only on screen',async()=>{
  const f=fixture();f.nodes.get('video').videoWidth=0;
  await f.run("selectMode('ENVIRONMENT')");await f.flush();f.end();
  assert.match(f.spoken.at(-1).text,/^Visual (object detection|text recognition) temporarily unavailable\. Retrying\.$/);await f.stop();
});

// ---- universal search, nearby places, guidance, haptics, settings ----
// A fake server whose answers a test sets per endpoint; everything else falls through to the fixture.
function serve(f,{text,objects,interpret,navigation}={}){
  const normal=f.context.fetch,calls=[];
  f.context.fetch=async(url,opts)=>{
    const answer=url==='/api/interpret'?interpret:url==='/api/navigation'?navigation:url==='/api/detect/text'?text:url==='/api/detect/objects'?objects:null;
    if(answer==null)return normal(url,opts);
    calls.push({url,body:typeof opts?.body==='string'?JSON.parse(opts.body):null});
    const base=url.includes('/api/detect/')?await (await normal(url,opts)).json():{};
    return {ok:true,status:200,json:async()=>({...base,...(typeof answer==='function'?answer(calls.at(-1).body):answer)})};
  };
  return calls;
}
const ROUTED={resolved:true,error:null,speech:'The nearest pharmacy I found is Apollo Pharmacy. It is about 650 metres away on foot, about 8 minutes walking.',
  maps_url:'https://www.google.com/maps/dir/?api=1&destination=12.301%2C76.64',display_name:'Apollo Pharmacy, Mysuru',dest_lat:12.301,dest_lon:76.64,
  path:[[12.3000,76.6390],[12.3008,76.6390],[12.3008,76.6400]],steps:[
    {instruction:'Head north on Sayyaji Rao Road',type:'depart',distance_m:90,lat:12.3000,lon:76.6390},
    {instruction:'Turn right onto Irwin Road',type:'turn',modifier:'right',distance_m:110,lat:12.3008,lon:76.6390},
    {instruction:'You are near the destination',type:'arrive',distance_m:0,lat:12.3008,lon:76.6400}]};
const said=f=>f.spoken.map(u=>u.text);

test('an alternative or a broader match is announced as such, never as the thing asked for',async()=>{
  const clinic=item('CITY CLINIC','text',6,300);
  const f=fixture();serve(f,{text:{texts:[clinic],match:clinic,match_type:'alternative',match_label:'clinic'}});
  await f.run("selectMode('SEARCH','hospital')");await f.flush();f.end();f.tick(2000);await f.flush();
  assert.equal(f.spoken.at(-1).text,"I can't see hospital, but there is clinic, which may be an alternative. CITY CLINIC, approximately 6 steps, ahead.");
  assert.equal(f.run('state.searchFound'),false);await f.stop();   // an alternative does not end the search
  const car=item('car','object',9,300);
  const g=fixture();serve(g,{objects:{objects:[car],hazards:[],match:car,match_type:'related',match_label:'car'}});
  await g.run("selectMode('SEARCH','taxi')");await g.flush();g.end();g.tick(400);await g.flush();g.tick(400);await g.flush();
  assert.ok(said(g).includes("I can't confirm taxi, but I can see car. car, approximately 9 steps, ahead."),said(g).join(' | '));await g.stop();
});
test('a found sign is placed in the camera view; an exact find buzzes once',async()=>{
  const exit={label:'EXIT',raw:'EXIT',kind:'text',box:[20,20,140,90],conf:.9,steps:4,direction:'slightly left'};
  const f=fixture();f.context.buzz=[];f.run('haptics.vibrate=p=>{buzz.push(p);return true;}');
  serve(f,{text:{texts:[exit],match:exit,match_type:'exact'}});
  await f.run("selectMode('SEARCH','way out')");await f.flush();f.end();f.tick(2000);await f.flush();
  assert.equal(f.spoken.at(-1).text,'I found way out. EXIT, approximately 4 steps, slightly left. It is in the upper left part of the camera view.');
  assert.equal(JSON.stringify(f.context.buzz.filter(p=>p.length===5&&p[0]===60)),'[[60,50,60,50,60]]');await f.stop();
});
test('a spoken search for the nearest of something becomes a place lookup and keeps scanning',async()=>{
  const f=fixture();const calls=serve(f,{navigation:ROUTED});
  f.nodes.get('startBtn').onclick();await f.flush();f.end();f.tick(650);
  f.hear('find the nearest pharmacy');await f.flush();
  assert.equal(calls.find(c=>c.url==='/api/navigation').body.destination,'nearest pharmacy');
  assert.equal(f.run('state.live'),true);assert.equal(f.run('workflow.mode'),'ENVIRONMENT');   // hazard monitoring was not switched off
  assert.equal(f.spoken.at(-1).text,ROUTED.speech+' Say guide me for spoken walking directions here. Would you like me to open Google Maps? Say yes or no.');
  await f.stop();
});
test('natural wording is interpreted: a place request is routed, an unsupported one is declined, a reading is said aloud',async()=>{
  const f=fixture();
  const calls=serve(f,{navigation:ROUTED,interpret:b=>/medicine/.test(b.text)?
    {mode:'place',concept:'pharmacy',label:'pharmacy',how:'semantic',score:.86,request:true,camera_supported:true,destination:'nearest pharmacy',query:'medicine'}:
    /zebra/.test(b.text)?{mode:'camera',concept:'pedestrian_crossing',label:'pedestrian crossing',how:'exact',score:1,request:true,camera_supported:false,
      note:"I can't recognise a pedestrian crossing with the camera yet. That needs a detection model trained for it.",query:'zebra crossing'}:
    /loo/.test(b.text)?{mode:'ambiguous',concept:'washroom',label:'washroom',how:'fuzzy',score:.9,request:true,camera_supported:true,query:'loo',destination:'nearest washroom'}:
    {mode:'camera',concept:null,label:'',how:null,score:0,request:false,camera_supported:true}});
  f.nodes.get('startBtn').onclick();await f.flush();f.end();f.tick(650);
  f.hear('where can I get medicine');await f.flush();                                     // not a fixed command at all
  assert.equal(calls.find(c=>c.url==='/api/navigation').body.destination,'nearest pharmacy');
  assert.match(f.spoken.at(-1).text,/^The nearest pharmacy I found is Apollo Pharmacy\./);f.end();f.tick(650);
  f.hear('no');await f.flush();f.end();f.tick(650);
  f.hear('find a zebra crossing');await f.flush();
  assert.equal(f.spoken.at(-1).text,"I can't recognise a pedestrian crossing with the camera yet. That needs a detection model trained for it.");
  assert.equal(f.run('workflow.mode'),'ENVIRONMENT');assert.equal(f.run('state.live'),true);f.end();f.tick(650);
  f.hear('find the loo');await f.flush();
  assert.equal(f.run('workflow.mode'),'SEARCH');assert.equal(f.run('state.searchName'),'washroom');
  assert.equal(f.run('state.searchHint'),'For places near you, say nearest washroom.');
  await drain(f);assert.ok(said(f).includes('I understood that as washroom.'),said(f).join(' | '));
  // Talk that is not a request is ignored, exactly as before.
  const before=f.spoken.length;f.hear('the weather is nice today');await f.flush();
  assert.equal(f.spoken.length,before);assert.equal(f.run('workflow.mode'),'SEARCH');await f.stop();
});
test('spoken directions: start, turn, arrival, how far, and stop; a critical hazard still outranks them',async()=>{
  const f=fixture();serve(f,{navigation:ROUTED});let fix=null,cleared=0;
  f.run('navigator.geolocation.watchPosition=(ok)=>{watch=ok;return 7;};navigator.geolocation.clearWatch=()=>{stopped=true;};var watch,stopped=false;');
  f.context.buzz=[];f.run('haptics.vibrate=p=>{buzz.push(p);return true;}');
  await f.run("selectMode('NAVIGATION','nearest pharmacy')");await f.flush();f.end();f.tick(650);
  f.run("handleCommand('guide me')");
  assert.equal(f.spoken.at(-1).text,'Starting walking directions. Head north on Sayyaji Rao Road for about 90 metres. Directions come from map data and GPS and can be several metres off. Keep using your cane, and check every crossing yourself. Say start scanning for obstacle warnings as you walk.');
  assert.equal(f.run('workflow.awaiting'),null);f.end();f.tick(650);                      // the Maps question is withdrawn
  const move=(latitude,longitude,accuracy=8)=>f.run(`watch({coords:{latitude:${latitude},longitude:${longitude},accuracy:${accuracy}}})`);
  move(12.3005,76.6390);assert.equal(f.spoken.at(-1).text,'In about 30 metres, turn right onto Irwin Road.');f.end();f.tick(650);
  f.run("handleCommand('how far is it')");assert.match(f.spoken.at(-1).text,/^About 1[0-9]0 metres to go\. Next, turn right onto Irwin Road\.$/);f.end();f.tick(650);
  move(12.3008,76.6390);assert.equal(f.spoken.at(-1).text,'Turn right onto Irwin Road now.');f.end();f.tick(650);
  assert.ok(f.context.buzz.some(p=>String(p)==='120,80,40'));                             // the turn is felt as well as heard
  move(12.3008,76.6400);assert.equal(f.spoken.at(-1).text,'You are near Apollo Pharmacy. I cannot confirm the exact entrance.');
  assert.equal(f.run('state.guide'),null);assert.equal(f.run('stopped'),true);f.end();
  f.run("handleCommand('guide me')");f.end();f.run("handleCommand('stop guidance')");assert.equal(f.spoken.at(-1).text,'Directions stopped.');
  f.end();f.run("handleCommand('stop guidance')");assert.equal(f.spoken.at(-1).text,'Directions are not running.');await f.stop();
  // No route, or no live location: said plainly, nothing started.
  const g=fixture();g.run("handleCommand('guide me')");assert.equal(g.spoken.at(-1).text,'I have no walking route yet. Say navigate to, followed by a destination.');await g.stop();
});
test('Uber opens only with a resolved destination, quotes no fare, and says scanning will stop',async()=>{
  const f=fixture();serve(f,{navigation:ROUTED});
  f.run("handleCommand('open uber')");assert.equal(f.spoken.at(-1).text,'Tell me where you are going first. Say navigate to, followed by a destination.');f.end();
  await f.run("selectMode('NAVIGATION','nearest pharmacy')");await f.flush();f.end();f.tick(650);
  f.run("handleCommand('book a cab')");assert.equal(f.spoken.at(-1).text,'Opening Uber. The fare is shown in the Uber app.');
  assert.equal(f.opened.length,0);f.end();assert.equal(f.opened.length,1);
  const url=new URL(f.opened[0]);assert.equal(url.host,'m.uber.com');
  assert.equal(url.searchParams.get('dropoff[latitude]'),'12.301');assert.equal(url.searchParams.get('dropoff[nickname]'),'Apollo Pharmacy');await f.stop();
});
test('read text answers from the next frame; settings are voice controlled and remembered',async()=>{
  const saved={};const f=fixture();f.run('localStorage.setItem=(k,v)=>{store[k]=v;};var store={};');
  serve(f,{text:{texts:[item('PLATFORM 2','text',0,200),item('WAITING HALL','text',0,300)]}});
  await f.run("selectMode('ENVIRONMENT')");await f.flush();f.end();f.tick(650);
  f.run("handleCommand('read text')");assert.equal(f.spoken.at(-1).text,'Reading.');f.end();f.tick(2000);await f.flush();
  assert.equal(f.spoken.at(-1).text,'I can read: PLATFORM 2. WAITING HALL.');f.end();f.tick(650);
  f.run("handleCommand('vibration off')");assert.equal(f.spoken.at(-1).text,'Vibration off.');
  assert.equal(f.run('haptics.enabled'),false);assert.equal(f.nodes.get('hapticBtn').attrs['aria-pressed'],'false');
  assert.equal(JSON.parse(f.run('store.nx_prefs')).haptics,false);f.end();
  f.run("handleCommand('speak faster')");assert.equal(f.spoken.at(-1).text,'Speech speed 120 percent.');assert.equal(f.run('speech.rate'),1.2);f.end();
  for(let i=0;i<6;i++){f.run("handleCommand('speak faster')");f.end();}
  assert.equal(f.run('speech.rate'),1.6);                                                 // clamped: never unintelligibly fast
  f.run("handleCommand('settings')");assert.match(f.spoken.at(-1).text,/^Settings\. Vibration is off\. Sound is on\./);
  assert.equal(f.nodes.get('settings').attrs.open,'');await f.stop();
});
test('the voice button states its condition in words and the eight controls are wired',async()=>{
  const f=fixture();
  for(const id of ['liveBtn','findBtn','scanOnce','navBtn','helpBtn','repeatBtn','voiceBtn','settingsBtn'])assert.equal(typeof f.nodes.get(id).onclick,'function',id);
  f.run('updateStatus()');assert.equal(f.nodes.get('voiceBtn').children.span.textContent,'Voice off');
  f.nodes.get('startBtn').onclick();await f.flush();
  assert.equal(f.nodes.get('voiceBtn').children.span.textContent,'Voice on, speaking');assert.equal(f.nodes.get('voiceBtn').attrs['aria-pressed'],'true');
  f.end();f.tick(650);f.run('updateStatus()');assert.equal(f.nodes.get('voiceBtn').children.span.textContent,'Voice on, listening');
  f.nodes.get('findBtn').onclick();assert.equal(f.spoken.at(-1).text,'What would you like me to find?');f.end();
  f.nodes.get('helpBtn').onclick();assert.match(f.spoken.at(-1).text,/^You can say: start scanning\./);await f.stop();
});

// ---- scene description, find mode, text reader, follow-ups, navigation screen, onboarding, technical view ----
async function scanning(scene={},options){
  const f=fixture(options),view=withScene(f,scene);
  await f.run("selectMode('ENVIRONMENT')");await f.flush();f.end();
  f.tick(400);await f.flush();f.tick(2000);await f.flush();await drain(f);
  return {f,view};
}
const left=(label='chair',steps=4)=>({...item(label,'object',steps,60),direction:'on your left'});
const right=(label='chair',steps=4)=>({...item(label,'object',steps,460),direction:'on your right'});
const sign=(label='LIBRARY',conf=.9)=>({label,kind:'text',box:[200,100,420,180],quad:[[200,110],[418,100],[420,170],[203,180]],angle:-3,conf,direction:'straight ahead',steps:null});
const ask=async(f,words)=>{f.run(`handleCommand(${JSON.stringify(words)})`);await f.flush();return f.spoken.at(-1)?.text;};
const detects=f=>f.requests.filter(u=>u.includes('/api/detect/')).length;

test('scene: a recent description reuses memory and sends no extra request',async()=>{
  const {f}=await scanning({objects:[left()],texts:[sign('EXIT')]});
  const before=detects(f);
  assert.equal(await ask(f,'describe my surroundings'),'I can see a chair about 4 steps away on your left and a sign that says EXIT.');
  assert.equal(detects(f),before);await f.stop();
});
test('scene: a first description waits for the second sighting and never promotes a one-frame object',async()=>{
  const f=fixture();const view=withScene(f,{objects:[left()]});
  await f.run('environmentScan()');await f.flush();
  assert.equal(f.run('speech.queue.some(x=>/^summary-/.test(x.key))'),false);
  view.objects=[right('cup')];f.tick(400);await f.flush();await drain(f);
  assert.ok(said(f).includes('I cannot identify enough objects in the current view. Try pointing the camera toward the surroundings.'),said(f).join(' | '));
  assert.equal(said(f).some(t=>/I can see a (chair|cup)/.test(t)),false);await f.stop();
});
test('scene: stale memory is not described; a fresh request runs instead',async()=>{
  const {f,view}=await scanning({objects:[left()]});
  view.objects=[];f.run('state.cache.objects.captured-=5000');
  const before=detects(f);f.run("handleCommand('tell me what you can see')");await f.flush();
  assert.ok(detects(f)>before);f.tick(2000);await f.flush();await drain(f);
  assert.equal(said(f).some(t=>/^I can see a chair/.test(t)),false);await f.stop();
});
test('scene: a requested description waits behind a critical warning, and so does changing task',async()=>{
  const {f}=await scanning({objects:[left()]});
  f.run("speech.enqueue({key:'danger',text:'Warning. chair.',priority:0})");
  const count=f.spoken.length;
  await ask(f,'describe the scene');assert.equal(f.spoken.length,count);
  await ask(f,'find door');assert.equal(f.run('speech.active.key'),'danger');
  await ask(f,'stop scanning');assert.notEqual(f.run('speech.active?.key'),'danger');await f.stop();
});
test('scene: the description and the reading can each be repeated',async()=>{
  const {f}=await scanning({objects:[left()]});
  await ask(f,'describe the scene');f.end();
  assert.match(await ask(f,'repeat the description'),/^Last description: I can see a chair/);f.end();
  assert.equal(await ask(f,'repeat the reading'),'There is no reading to repeat. Choose Read text first.');await f.stop();
});

test('find: the target is shown, a candidate is marked, and it changes and cancels',async()=>{
  const chair=left(),f=fixture();
  serve(f,{objects:{objects:[chair],hazards:[],match:chair,match_type:'exact'}});
  await f.run("selectMode('SEARCH','chair')");await f.flush();f.run('updateStatus()');
  assert.equal(f.nodes.get('findPanel').hidden,false);assert.equal(f.nodes.get('findTarget').textContent,'chair');
  assert.match(f.nodes.get('findState').textContent,/^Possible match, checking: left/);
  f.end();f.tick(400);await f.flush();f.run('updateStatus()');
  assert.equal(f.nodes.get('findState').textContent,'Found: left, about 4 steps');
  await ask(f,'find a door');f.run('updateStatus()');assert.equal(f.nodes.get('findTarget').textContent,'a door');
  assert.equal(await ask(f,'stop finding'),'Search stopped. Scanning continues.');f.run('updateStatus()');
  assert.equal(f.nodes.get('findPanel').hidden,true);assert.equal(f.run('state.live'),true);await f.stop();
});
test('find: an absent target is never said not to exist',async()=>{
  const f=fixture();await f.run("selectMode('SEARCH','dustbin')");await f.flush();f.end();
  f.tick(8200);await f.flush();await drain(f);
  assert.ok(said(f).includes("I haven't found dustbin in the current view. I'm still looking."),said(f).join(' | '));
  assert.equal(said(f).some(t=>/no dustbin|does not exist/i.test(t)),false);await f.stop();
});
test('find: a new direction is spoken, the buzz is felt once, and the highlight expires',async()=>{
  const at=x=>x?right():left();let side=0,present=true;
  const f=fixture();f.context.buzz=[];f.run('haptics.vibrate=p=>{buzz.push(p);return true;}');
  serve(f,{objects:()=>present?{objects:[at(side)],hazards:[],match:at(side),match_type:'exact'}:{objects:[],hazards:[],match:null}});
  await f.run("selectMode('SEARCH','chair')");await f.flush();f.end();f.tick(400);await f.flush();
  assert.match(f.spoken.at(-1).text,/^I found chair\. .*on your left/);f.end();
  f.tick(4100);await f.flush();
  // The same track crosses into the middle third.
  side=0;present=true;
  f.run("for(const t of memory.tracks.values()){t.searchDir='straight ahead';t.searchAt=Date.now()-5000;}");
  f.tick(400);await f.flush();
  assert.match(f.spoken.at(-1).text,/^I still see chair\. .*on your left/);f.end();
  assert.equal(f.context.buzz.filter(p=>String(p)==='60,50,60,50,60').length,1);
  present=false;f.tick(400);await f.flush();f.run('updateStatus()');
  assert.equal(f.nodes.get('findState').textContent,'Not in view now. Still looking.');await f.stop();
});
test('find: a search keeps running while its target stays in view',async()=>{
  const chair=left(),f=fixture();
  serve(f,{objects:{objects:[chair],hazards:[],match:chair}});
  await f.run("selectMode('SEARCH','chair')");await f.flush();f.end();
  for(let i=0;i<40;i++){f.tick(3000);await f.flush();f.end();}
  assert.equal(f.run('workflow.mode'),'SEARCH');await f.stop();
});

test('read: lines, uncertainty and no text are told apart on screen and aloud',async()=>{
  const {f,view}=await scanning({texts:[sign('LIBRARY',.5)]});
  await ask(f,'read text');f.end();f.tick(2000);await f.flush();
  assert.equal(f.spoken.at(-1).text,'I am not sure, but it may say: LIBRARY.');
  assert.match(f.nodes.get('readState').textContent,/^Uncertain reading/);f.end();
  view.texts=[];f.nodes.get('readAgain').onclick();await f.flush();f.end();f.tick(2000);await f.flush();await drain(f);
  assert.ok(said(f).includes("I couldn't read the text clearly. Please try another angle."));
  assert.equal(await ask(f,'repeat last reading'),'Last reading. I am not sure, but it may say: LIBRARY.');await f.stop();
});
test('read: a failed OCR is not reported as an empty view',async()=>{
  const f=fixture();await f.run("selectMode('ENVIRONMENT')");await f.flush();f.end();
  serve(f,{text:{component_errors:['Text recognition unavailable.']}});
  await ask(f,'read text');f.end();f.tick(2000);await f.flush();await drain(f);
  assert.ok(said(f).includes('Text recognition failed. Choose Scan again to retry.'),said(f).join(' | '));
  assert.equal(said(f).some(t=>/couldn't read the text/.test(t)),false);await f.stop();
});
test('read: no answer in time says so, and Stop reading keeps scanning',async()=>{
  const {f}=await scanning();
  f.run('state.reading={started:Date.now()};state.readMode=true;');
  f.run("finishReading([],'no answer')");
  assert.equal(f.spoken.at(-1).text,'Text recognition did not answer in time. Choose Scan again to retry.');f.end();
  f.nodes.get('readStop').onclick();
  assert.equal(f.spoken.at(-1).text,'Reading stopped.');assert.equal(f.run('state.live'),true);assert.equal(f.nodes.get('readPanel').hidden,true);await f.stop();
});
test('read: a result from a frame taken before the request is not used',async()=>{
  const f=fixture(),normal=f.context.fetch;let release;
  f.context.fetch=(url,opts)=>url==='/api/detect/text'&&!release?new Promise(r=>release=r):normal(url,opts);
  await f.run("selectMode('ENVIRONMENT')");await f.flush();f.end();
  f.tick(100);await ask(f,'read text');
  release({ok:true,json:async()=>({frame:{w:640,h:480},texts:[sign('OLD')],objects:[],hazards:[],symbols:[],component_errors:[],match:null})});
  await f.flush();assert.notEqual(f.run('state.reading'),null);
  f.end();f.tick(1);await f.flush();await drain(f); // the follow-up request leaves at once
  assert.equal(said(f).some(t=>/I can read: OLD/.test(t)),false);
  assert.ok(said(f).some(t=>/couldn't read the text clearly/.test(t)),said(f).join(' | '));await f.stop();
});

test('follow-up: where is the chair answers from memory and keeps looking',async()=>{
  const {f}=await scanning({objects:[left()]});
  assert.equal(await ask(f,'where is the chair'),'The chair is about 4 steps away, on your left.');
  assert.equal(f.run('workflow.mode'),'SEARCH');assert.equal(f.run('workflow.query'),'the chair');await f.stop();
});
test('follow-up: a thing that left the view is last detected, then forgotten',async()=>{
  const {f,view}=await scanning({objects:[left()]});
  view.objects=[];f.tick(3000);await f.flush();await drain(f);
  assert.match(await ask(f,'where is the chair'),/^The chair was last detected on your left, \d+ seconds? ago\./);
  f.run('selectMode("ENVIRONMENT")');f.end();f.tick(21000);await f.flush();f.end();
  assert.equal(await ask(f,'where is the chair'),'Searching for the chair');await f.stop();
});
test('follow-up: "it" needs one clear referent, otherwise it asks and takes the answer',async()=>{
  const {f}=await scanning({objects:[left(),right('cup')]});
  await ask(f,'describe the scene');f.end();
  assert.match(await ask(f,'where is it'),/^Which one do you mean: (chair or cup|cup or chair)\?$/);f.end();
  assert.equal(await ask(f,'the cup'),'The cup is about 4 steps away, on your right.');f.end();
  assert.equal(await ask(f,'where is it'),'The cup is about 4 steps away, on your right.');await f.stop();
  const g=fixture();assert.equal(await ask(g,'where is it'),'I am not sure which object you mean. Say, for example, where is the chair.');
});
test('follow-up: hiding the page discards visual context',async()=>{
  const {f}=await scanning({objects:[left()]});
  f.context.document.hidden=true;f.listeners.visibilitychange();
  assert.equal(f.run('memory.seen(Date.now()).length'),0);assert.equal(f.run('state.referents.length'),0);await f.stop();
});
test('follow-up: safety, two commands, unsupported questions and a missing semantic service',async()=>{
  const {f}=await scanning();
  assert.match(await ask(f,'is it safe to cross'),/^I cannot tell you whether it is safe/);f.end();
  assert.match(await ask(f,'can I cross now'),/^I cannot tell you whether it is safe/);f.end();
  assert.match(await ask(f,'start scanning and find the exit'),/one command at a time/);f.end();
  const normal=f.context.fetch;f.context.fetch=async(url,o)=>{if(url==='/api/interpret')throw new Error('down');return normal(url,o);};
  assert.equal(await ask(f,'what is the capital of France'),'I can help find objects, read text, describe your surroundings, or search for places.');f.end();
  await ask(f,'find a chair');assert.equal(f.run('workflow.mode'),'SEARCH');await f.stop();
});
test('follow-up: repeat returns to the requested answer rather than later chatter',async()=>{
  const {f,view}=await scanning();
  assert.match(await ask(f,'is it safe'),/^I cannot tell you/);f.end();
  view.objects=[right('cup')];f.tick(400);await f.flush();f.tick(400);await f.flush();await drain(f);
  assert.match(said(f).at(-1),/^cup,/);
  assert.match(await ask(f,'repeat'),/^I cannot tell you/);await f.stop();
});

test('navigation: the panel shows only what the route returned; next, repeat and stop work',async()=>{
  const f=fixture();serve(f,{navigation:{...ROUTED,walk_distance_m:650,walk_duration_s:480}});
  await f.run("selectMode('NAVIGATION','nearest pharmacy')");await f.flush();f.end();f.run('updateStatus()');
  const text=id=>f.nodes.get(id).textContent;
  assert.equal(text('navName'),'Apollo Pharmacy');assert.equal(text('navState'),'Route ready');
  assert.equal(text('navDistance'),'650 metres on foot');assert.equal(text('navTime'),'About 8 min walking');
  assert.equal(text('navLeft'),'Not available');assert.equal(text('navNext'),'Head north on Sayyaji Rao Road');
  assert.match(await ask(f,'what is my next instruction'),/^The first instruction is: Head north/);f.end();
  assert.match(await ask(f,'how far is the destination'),/^Last route result\./);f.end();
  f.run('navigator.geolocation.watchPosition=()=>7;navigator.geolocation.clearWatch=()=>{};');
  await ask(f,'guide me');f.end();
  assert.match(await ask(f,'repeat the direction'),/^Head north on Sayyaji Rao Road/);f.end();
  assert.equal(await ask(f,'stop navigation'),'Navigation stopped.');
  assert.equal(f.run('state.route'),null);assert.equal(f.run('state.guide'),null);assert.equal(f.nodes.get('navPanel').hidden,true);
});
test('navigation: no route shows no numbers; denied location is named',async()=>{
  const f=fixture();f.context.navigator.geolocation.getCurrentPosition=(ok,no)=>no({code:1});
  serve(f,{navigation:{resolved:false}});
  await f.run("selectMode('NAVIGATION','library')");await f.flush();f.run('updateStatus()');
  assert.match(f.nodes.get('navState').textContent,/No route\. Location permission denied/);
  assert.equal(f.nodes.get('navDistance').textContent,'Not available');assert.equal(f.nodes.get('navTime').textContent,'Not available');
});
test('navigation: denied while guiding stops guidance',async()=>{
  const f=fixture();serve(f,{navigation:ROUTED});
  f.run('var fail;navigator.geolocation.watchPosition=(ok,no)=>{fail=no;return 7;};navigator.geolocation.clearWatch=()=>{};');
  await f.run("selectMode('NAVIGATION','nearest pharmacy')");await f.flush();f.end();
  await ask(f,'guide me');f.end();f.run('fail({code:1})');
  assert.equal(f.run('state.guide'),null);assert.match(f.spoken.at(-1).text,/^Location permission is denied/);
});
test('navigation: asking where to go keeps the live scan running',async()=>{
  const {f}=await scanning();const calls=serve(f,{navigation:ROUTED});
  f.nodes.get('navBtn').onclick();assert.equal(f.spoken.at(-1).text,'Where would you like to go? Scanning continues.');f.end();
  f.nodes.get('queryInput').value='library';f.nodes.get('queryForm').onsubmit({preventDefault(){}});await f.flush();
  assert.equal(calls.find(c=>c.url==='/api/navigation').body.destination,'library');
  assert.equal(f.run('state.live'),true);await f.stop();
});
test('navigation: an older lookup cannot overwrite a newer one',async()=>{
  const {f}=await scanning(),normal=f.context.fetch,release=[];
  f.context.fetch=(url,o)=>url==='/api/navigation'?new Promise(r=>release.push(r)):normal(url,o);
  f.run("navigateTo('old place')");await f.flush();f.run("navigateTo('new place')");await f.flush();
  const reply=name=>({ok:true,json:async()=>({...ROUTED,display_name:name})});
  release[1](reply('New Place'));await f.flush();release[0](reply('Old Place'));await f.flush();
  assert.equal(f.run('state.nav.name'),'New Place');await f.stop();
});

test('onboarding: first start explains permissions before the camera, and is remembered',async()=>{
  const f=fixture({firstRun:true});f.run('var store={};localStorage.setItem=(k,v)=>{store[k]=v;};');
  f.listeners.load();await f.flush();assert.match(f.spoken[0].text,/short introduction\.$/);f.end();
  f.nodes.get('startBtn').onclick();await f.flush();
  assert.match(f.spoken.at(-1).text,/^Welcome to NEXORA, your visual assistant\. You can scan.*camera and microphone.*Say Help at any time/);
  assert.equal(f.cameraCalls(),0);assert.equal(f.nodes.get('startBtn').textContent,'Skip introduction');
  f.end();await f.flush();
  assert.equal(f.cameraCalls(),1);assert.equal(JSON.parse(f.run('store.nx_prefs')).onboarded,true);await f.stop();
});
test('onboarding: it can be skipped, replayed, and waits when speech fails',async()=>{
  const f=fixture({firstRun:true});
  f.nodes.get('startBtn').onclick();await f.flush();f.nodes.get('startBtn').onclick();await f.flush();
  assert.equal(f.cameraCalls(),1);f.end();
  assert.match(await ask(f,'introduction'),/^Welcome to NEXORA/);await f.stop();
  const g=fixture({firstRun:true});g.nodes.get('startBtn').onclick();await g.flush();g.spoken.at(-1).onerror();await g.flush();
  assert.equal(g.cameraCalls(),0);assert.equal(g.nodes.get('startBtn').textContent,'Continue');
  g.nodes.get('startBtn').onclick();await g.flush();assert.equal(g.cameraCalls(),1);await g.stop();
  const h=fixture();h.nodes.get('startBtn').onclick();await h.flush();
  assert.equal(said(h).some(t=>/^Welcome to NEXORA, your visual assistant\. You can/.test(t)),false);await h.stop();
});

test('technical view: records only while open, shows real values, and hides destinations',async()=>{
  const f=fixture();
  serve(f,{objects:{objects:[left()],hazards:[],timings_ms:{objects:88},
    pipeline:{imgsz:640,device:'cpu',detectors:[{id:'general',status:'active',ms:41.2,count:1},{id:'assistive',status:'active',ms:43.5,count:0}]}}});
  await f.run("selectMode('ENVIRONMENT')");await f.flush();
  assert.equal(JSON.stringify(f.run('trace.lanes')),'{}');
  f.run('setTechnical(true,true)');f.end();f.tick(400);await f.flush();
  const lane=f.run('trace.lanes.objects');
  assert.equal(lane.result,'received');assert.equal(lane.timings.objects,88);assert.equal(lane.pipeline.detectors[0].ms,41.2);
  f.end();f.run("say('Getting your location for City Hospital.')");
  assert.equal(JSON.stringify(f.run('trace.events')).includes('City Hospital'),false);
  f.run('setTechnical(false,true)');assert.equal(JSON.stringify(f.run('trace.lanes')),'{}');await f.stop();
});
test('technical view: a stale response is recorded as discarded',async()=>{
  const f=fixture(),normal=f.context.fetch;let release;
  f.run('setTechnical(true,true)');
  f.context.fetch=(url,o)=>url==='/api/detect/objects'?new Promise(r=>release=r):normal(url,o);
  await f.run("selectMode('ENVIRONMENT')");await f.flush();f.tick(5000);
  release({ok:true,json:async()=>({frame:{w:640,h:480},objects:[left()],hazards:[],texts:[],symbols:[],component_errors:[]})});
  await f.flush();assert.equal(f.run('trace.lanes.objects.result'),'discarded as stale');await f.stop();
});

test('connection: loss and return are each said once, and detection resumes',async()=>{
  const {f}=await scanning({objects:[left()]}),normal=f.context.fetch;let down=true;
  f.context.fetch=async(url,o)=>{if(down&&url.includes('/api/detect/'))throw new TypeError('Failed to fetch');return normal(url,o);};
  for(let i=0;i<12;i++){f.tick(2500);await f.flush();f.end();}
  await drain(f);
  const lost=()=>said(f).filter(t=>t.startsWith('I lost the connection to the detection server.')).length;
  assert.equal(lost(),1,said(f).join(' | '));assert.equal(f.run('objectLane.interval'),2000);assert.equal(f.run('state.cache.objects'),null);
  down=false;f.tick(2500);await f.flush();await drain(f);
  assert.equal(said(f).filter(t=>t.startsWith('Connection restored.')).length,1);
  assert.equal(f.run('objectLane.interval'),350);await f.stop();
});
test('connection: a tunnel error page counts as a lost server',async()=>{
  const {f}=await scanning(),normal=f.context.fetch;
  f.context.fetch=async(url,o)=>url.includes('/api/detect/')?{ok:false,status:530,json:async()=>{throw new SyntaxError('html');}}:normal(url,o);
  for(let i=0;i<5;i++){f.tick(2100);await f.flush();}
  assert.equal(f.run('state.lost'),true);await f.stop();
});
test('connection: a busy server is not a failure and clears nothing',async()=>{
  const {f}=await scanning({objects:[left()]}),normal=f.context.fetch;
  f.context.fetch=async(url,o)=>url==='/api/detect/objects'?{ok:false,status:503,json:async()=>({busy:true,error:'Server busy'})}:normal(url,o);
  f.tick(400);await f.flush();
  assert.notEqual(f.run('state.cache.objects'),null);assert.equal(f.run('state.lost'),false);await f.stop();
});
test('resume: a camera ended by the screen lock restarts in the same task',async()=>{
  const f=fixture();await f.run("selectMode('SEARCH','chair')");await f.flush();f.end();
  f.context.document.hidden=true;f.listeners.visibilitychange();
  f.run('video.srcObject.getTracks()[0].onended()');assert.equal(f.run('state.live'),false);
  f.context.document.hidden=false;f.listeners.visibilitychange();await f.flush();
  assert.equal(f.run('state.live'),true);assert.equal(f.run('workflow.query'),'chair');assert.equal(f.cameraCalls(),2);await f.stop();
});
test('degraded: a missing indoor model is said when scanning starts',async()=>{
  const f=fixture(),normal=f.context.fetch;
  f.context.fetch=async(url,o)=>url.includes('health')?{ok:true,json:async()=>({ready:true,providers:[{id:'general',schema:'coco'}],components:{}})}:normal(url,o);
  await f.run("selectMode('ENVIRONMENT')");await f.flush();await drain(f);
  assert.ok(said(f).includes('The indoor detection model is not loaded, so I cannot detect doors, stairs or dustbins.'));await f.stop();
});
test('interruption: Escape and Stop speech silence the voice but not the scan',async()=>{
  const {f}=await scanning();await ask(f,'help');
  f.listeners.keydown({key:'Escape'});
  assert.equal(f.run('speech.active'),null);assert.equal(f.run('state.live'),true);await f.stop();
});

test('how far is a place that is not in view still becomes a map lookup',async()=>{
  const {f}=await scanning();
  const calls=serve(f,{navigation:ROUTED,interpret:{mode:'place',concept:'pharmacy',label:'pharmacy',how:'exact',request:true,score:1,destination:'nearest pharmacy'}});
  await ask(f,'how far is the pharmacy');
  assert.equal(calls.find(c=>c.url==='/api/navigation').body.destination,'nearest pharmacy');await f.stop();
});
test('a running search is shown by its panel; Change target brings the box back',async()=>{
  const {f}=await scanning();
  await ask(f,'find a chair');assert.equal(f.nodes.get('queryForm').hidden,true);f.end();
  f.nodes.get('findChange').onclick();assert.equal(f.nodes.get('queryForm').hidden,false);await f.stop();
});

// ---- the assistant's orb and the warning banner: they show the app's own state and start nothing ----
const orb=f=>{f.run('updateStatus()');return f.nodes.get('page').dataset.avatar;};
test('the orb follows the real state: idle, speaking, listening, observing, thinking, error',async()=>{
  const f=fixture();assert.equal(orb(f),'idle');
  f.listeners.load();await f.flush();assert.equal(orb(f),'speaking');      // the greeting is being spoken
  f.end();f.tick(650);assert.equal(orb(f),'listening');                    // the microphone is open, nothing else is happening
  f.hear('start scanning');await f.flush();f.end();f.tick(650);await f.flush();
  assert.equal(f.run('state.live'),true);assert.equal(orb(f),'observing'); // the camera wins over the open microphone
  f.run('state.interpreting=true');assert.equal(orb(f),'thinking');f.run('state.interpreting=false');
  f.run("state.nav.status='Finding a route'");assert.equal(orb(f),'thinking');f.run("state.nav.status=''");
  f.run('state.lost=true');assert.equal(orb(f),'error');f.run('state.lost=false');
  await f.stop();f.end();assert.equal(orb(f),'idle');
});
test('a critical hazard takes over the orb and shows its words in the banner, then clears',async()=>{
  const {f,view}=await scanning();const banner=f.nodes.get('alertBanner');
  assert.equal(orb(f),'observing');assert.equal(banner.hidden,true);
  view.hazards=[{...item('stairs going down','hazard',null,200),critical:true}];
  f.tick(2000);await f.flush();
  assert.equal(orb(f),'critical');assert.equal(banner.hidden,false);assert.equal(banner.dataset.level,'critical');
  assert.match(banner.textContent,/^Stairs going down/);assert.ok(banner.textContent.length<40);       // a few words of large print
  for(const word of banner.textContent.toLowerCase().split(' '))assert.ok(f.spoken.at(-1).text.toLowerCase().includes(word),word); // never more than was spoken
  f.end();view.hazards=[];f.tick(4100);assert.equal(orb(f),'observing');assert.equal(banner.hidden,true);assert.equal(banner.textContent,'');
  await f.stop();
});
test('an ordinary hazard is a high warning, and a plain object is none',async()=>{
  const {f,view}=await scanning();const banner=f.nodes.get('alertBanner');
  view.objects=[item('chair','object',4,300)];f.tick(2000);await f.flush();await drain(f);
  assert.equal(banner.hidden,true);
  view.objects=[];view.hazards=[item('door','hazard',3,200)];f.tick(2000);await f.flush();f.tick(2000);await f.flush();
  assert.equal(orb(f),'high');assert.equal(banner.dataset.level,'high');assert.match(banner.textContent,/^Door /);await f.stop();
});
test('high contrast is a remembered choice and is said aloud',()=>{
  const f=fixture(),button=f.nodes.get('contrastBtn'),page=f.context.document.getElementById('page');
  assert.equal(button.textContent,'High contrast: off');assert.equal(page.dataset.contrast,undefined); // unset: the system preference decides
  button.onclick();assert.equal(page.dataset.contrast,'high');assert.equal(button.textContent,'High contrast: on');
  assert.equal(button.attrs['aria-pressed'],'true');assert.equal(f.spoken.at(-1).text,'High contrast on.');
  button.onclick();assert.equal(page.dataset.contrast,'soft');assert.equal(button.textContent,'High contrast: off');
});

// ---- the welcome screen stays short; a degraded microphone or speaker is one small chip ----
test('a microphone problem shows a short chip on the welcome screen, and the full message stays for screen readers',()=>{
  const f=fixture();
  f.run("speech.onError('Microphone unavailable. Enable microphone access or use the controls.','recognition')");
  assert.equal(f.nodes.get('gateChip').textContent,'Voice input unavailable. Use controls.');assert.equal(f.nodes.get('gateChip').hidden,false);
  assert.match(f.nodes.get('gateHint').textContent,/^Microphone unavailable\..*Use Start Nexora to continue\.$/);
  f.run("speech.onError('Speech output unavailable. The message is shown on screen.')");
  assert.equal(f.nodes.get('gateChip').textContent,'Voice output unavailable. Text is on screen.');
});
test('the voice that was picked is used and remembered',()=>{
  const f=fixture();
  f.context.speechSynthesis.getVoices=()=>[{name:'Microsoft David - English (United States)',lang:'en-US'},{name:'Microsoft Zira - English (United States)',lang:'en-US'}];
  const saved=[];f.context.localStorage.setItem=(k,v)=>saved.push(JSON.parse(v));
  f.run("say('Hello.')");
  assert.equal(f.spoken.at(-1).voice.name,'Microsoft Zira - English (United States)');assert.equal(saved.at(-1).voice,'Microsoft Zira - English (United States)');
});

// ---- choosing the voice: the browser never reports gender, so the user can pick ----
const withVoices = (f, list) => { f.context.speechSynthesis.getVoices = () => list; };
const VOICES = [{name:'Microsoft David - English (United States)',lang:'en-US'},
                {name:'Microsoft Zira - English (United States)',lang:'en-US'},
                {name:'English India',lang:'en-IN'}];
test('Settings lists this device voices, and a chosen one is kept and spoken as a sample',()=>{
  const f=fixture(),select=f.nodes.get('voiceSelect');const saved=[];
  f.context.localStorage.setItem=(k,v)=>saved.push(JSON.parse(v));
  withVoices(f,VOICES);
  f.nodes.get('settingsBtn').onclick();
  assert.equal(select.children.length,undefined);           // replaceChildren is a stub; the call is what matters
  select.value='English India';select.onchange();
  assert.equal(saved.at(-1).voicePick,'English India');     // the user's choice, remembered
  assert.equal(f.run('speech.voiceName'),'English India');
  assert.equal(f.spoken.at(-1).text,"This is Nexora's voice.");
  assert.equal(f.spoken.at(-1).voice.name,'English India'); // and it is actually used
});
test('a chosen voice is never overwritten by the automatic rule',()=>{
  const f=fixture();const saved=[];
  f.context.localStorage.setItem=(k,v)=>saved.push(JSON.parse(v));
  withVoices(f,VOICES);
  f.nodes.get('voiceSelect').value='Microsoft David - English (United States)';
  f.nodes.get('voiceSelect').onchange();
  f.run("say('Anything at all.')");
  assert.equal(f.spoken.at(-1).voice.name,'Microsoft David - English (United States)');
  assert.equal(saved.filter(s=>s.voice).length,0);          // prefs.voice (the automatic memory) stays untouched
  f.nodes.get('voiceSelect').value='';f.nodes.get('voiceSelect').onchange();   // back to Automatic
  assert.equal(saved.at(-1).voicePick,undefined);
  assert.match(f.spoken.at(-1).voice.name,/Zira/);          // the female-name rule again
});
test('the voice list arriving late is picked up, because browsers fill it after the first sentence',()=>{
  const f=fixture();
  withVoices(f,[]);                                          // nothing yet, as on a cold load
  f.run("say('Hello.')");
  assert.equal(f.spoken.at(-1).voice,null);                  // the browser uses its own default for this one
  withVoices(f,VOICES);
  assert.equal(typeof f.context.speechSynthesis.onvoiceschanged,'function');
  f.context.speechSynthesis.onvoiceschanged();               // the browser says the list is ready
  f.end();f.tick(650);f.run("say('And now.')");
  assert.match(f.spoken.at(-1).voice.name,/Zira/);
});
test('the voice list is never an empty box: other languages are offered, then a plain message',()=>{
  const f=fixture(),select=f.nodes.get('voiceSelect');const added=[];
  f.context.document.createElement=()=>{const el={};added.push(el);return el;};
  select.replaceChildren=(...els)=>{select.optionsSeen=els;};
  // a device whose only voices are another language still gets a usable list
  f.context.speechSynthesis.getVoices=()=>[{name:'Google Deutsch',lang:'de-DE'}];
  f.run('fillVoices()');
  assert.equal(select.optionsSeen.length,2);                       // Automatic + the German voice
  assert.equal(select.optionsSeen.at(-1).textContent,'Google Deutsch — de-DE');
  // a device with nothing at all says so instead of showing a blank control
  f.context.speechSynthesis.getVoices=()=>[];
  f.run('fillVoices()');
  assert.equal(select.optionsSeen.length,1);
  assert.equal(select.optionsSeen[0].textContent,'No voices available on this device');
});
test('a list opened before the browser filled it refreshes itself',()=>{
  const f=fixture(),select=f.nodes.get('voiceSelect');
  select.replaceChildren=(...els)=>{select.optionsSeen=els;};
  f.context.speechSynthesis.getVoices=()=>[];                      // not ready when Settings opens
  f.nodes.get('settingsBtn').onclick();
  assert.equal(select.optionsSeen.length,1);
  f.context.speechSynthesis.getVoices=()=>[{name:'Microsoft Zira - English (United States)',lang:'en-US'}];
  f.tick(700);                                                     // the retries run
  assert.equal(select.optionsSeen.length,2);
  assert.match(select.optionsSeen.at(-1).textContent,/Zira/);
});
