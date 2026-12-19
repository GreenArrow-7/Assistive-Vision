/* The enhancement modules: pure logic, and the page contract the app depends on. */
const {test}=require('node:test');const assert=require('node:assert/strict');
const fs=require('node:fs');
const A=require('../web/assist.js'),O=require('../web/overlay.js'),D=require('../web/diagnostics.js');
const {DetectionMemory,LatestLane}=require('../web/realtime.js');
const {SpeechManager}=require('../web/speech.js');
const t=(label,kind='object',more={},stable=true)=>({stable,item:{label,kind,conf:.9,direction:'straight ahead',...more}});
const html=fs.readFileSync('web/index.html','utf8'),app=fs.readFileSync('web/app.js','utf8');

test('scene: hazards and nearer things first, at most three',()=>{
  const r=A.composeScene([t('cup','object',{steps:1}),t('bench','hazard',{steps:9}),t('chair','hazard',{steps:3}),t('book','object',{steps:20})]);
  assert.equal(r.text,'I can see a chair about 3 steps away ahead, a bench about 9 steps away ahead, and a cup about 1 step away ahead.');
});
test('scene: duplicates in one direction are counted, not repeated',()=>{
  assert.equal(A.composeScene([t('chair'),t('chair')]).text,'I can see 2 chairs ahead.');
  assert.equal(A.composeScene([t('person'),t('person',  'object',{direction:'on your left'})]).text,'I can see a person ahead and a person on your left.');
});
test('scene: a critical item leads, unverified stairs stay uncertain',()=>{
  const r=A.composeScene([t('chair'),t('stairs, and I cannot reliably tell whether they go up or down','hazard',{critical:true})]);
  assert.equal(r.text,'Warning. stairs of unknown direction ahead. I can also see a chair ahead.');
});
test('scene: unconfirmed objects are left out; unconfirmed text is worded as uncertain',()=>{
  assert.equal(A.composeScene([t('chair','object',{},false)]).text,A.EMPTY);
  assert.equal(A.composeScene([t('EXIT','text',{},false)]).text,'I can see text that may read EXIT.');
  assert.equal(A.composeScene([t('some small print','text')]).text,'I can see text that reads some small print.');
});
test('scene: an empty view is never called clear or safe',()=>{
  assert.doesNotMatch(A.EMPTY,/\b(clear|safe)\b/i);assert.equal(A.composeScene([]).empty,true);
});

test('reading: reading order, duplicates removed, words never corrected',()=>{
  const line=(label,x,y,conf=.9)=>({label,conf,box:[x,y,x+100,y+30]});
  const r=A.composeReading([line('LIBRAY',10,200),line('B',300,20),line('A',10,24),line('A',10,400)]);
  assert.deepEqual(r.lines.map(l=>l.label),['A','B','LIBRAY']);assert.equal(r.text,'I can read: A. B. LIBRAY.');
});
test('reading: low confidence is hedged; nothing readable is not invented',()=>{
  const r=A.composeReading([{label:'EXIT',conf:.9,box:[0,0,10,10]},{label:'Mhold',conf:.47,box:[0,50,10,60]}]);
  assert.equal(r.text,'I can read: EXIT. I am not sure, but it may also say: Mhold.');
  assert.equal(A.composeReading([{label:'x',conf:.2,box:[0,0,9,9]}]).text,A.NO_TEXT);
});

test('names: plurals, aliases and whole words only',()=>{
  for(const [label,q] of [['chair','chairs'],['person','people'],['dustbin','the bin'],['dining table','table'],['stairs going up','staircase'],['bench','benches']])assert.ok(A.names(label,q),q);
  assert.equal(A.names('MENU','men'),false);assert.equal(A.names('chair','car'),false);
});
test('follow-ups: the requested phrases reach their intents',()=>{
  const cases={'Tell me what you can see.':'SCENE','describe again':'SCENE_FRESH','Repeat last reading':'READ_REPEAT','scan again':'READ_AGAIN','stop reading':'READ_STOP',
    'stop finding':'FIND_STOP','change target':'FIND_CHANGE','What is my next instruction?':'NAV_NEXT','How far is the destination?':'NAV_LEFT',
    'Repeat the direction.':'NAV_REPEAT','Stop navigation.':'NAV_STOP','where is it?':'WHERE_IT','find that object':'FIND_IT','how far is that':'HOW_FAR_IT',
    'is the path clear':'SAFETY','can I walk forward':'SAFETY','what colour is the chair':'UNSUPPORTED','technical demo':'TECH_ON','exit technical view':'TECH_OFF','introduction':'INTRO'};
  for(const [words,intent] of Object.entries(cases))assert.equal(A.followUp(words)?.[0],intent,words);
  assert.deepEqual(A.followUp('can you see a chair'),['WHERE','a chair']);
});
test('follow-ups: existing commands fall through untouched',()=>{
  for(const words of ['stop','stop scanning','repeat','help','find a chair','navigate to the library','nearest pharmacy','read text','how far is it','where are we','stop guidance','yes','describe my surroundings','where is the nearest pharmacy','mute'])
    assert.equal(A.followUp(words),null,words);
});
test('locate answer: current, last seen, several, and different things',()=>{
  const s=(label,direction,visible=true,at=1000)=>({item:{label,direction,kind:'object'},visible,at});
  assert.equal(A.locateAnswer([s('chair','on your left')],'chair',1500).text,'The chair is on your left.');
  assert.match(A.locateAnswer([s('chair','on your left',false)],'chair',6000).text,/^The chair was last detected on your left, 5 seconds ago/);
  assert.equal(A.locateAnswer([s('chair','on your left'),s('chair','on your right')],'chair',1500).text,'I can see 2 chairs: one on your left and one on your right.');
  assert.deepEqual(A.locateAnswer([s('dining table','on your left'),s('table','on your right')],'table',1500).ambiguous,['dining table','table']);
  assert.equal(A.locateAnswer([],'chair',1),null);
});

test('memory: a confirmed sighting is recalled briefly; a single frame never',()=>{
  const m=new DetectionMemory(),it={label:'chair',conf:.9,box:[10,10,90,90]},frame={w:100,h:100};
  m.update('objects',[it],frame,0);assert.equal(m.seen(1).length,0);
  m.update('objects',[it],frame,400,300);assert.equal(m.seen(500)[0].at,300);assert.equal(m.seen(500)[0].visible,true);
  m.update('objects',[],frame,900);assert.equal(m.seen(1000)[0].visible,false);assert.equal(m.seen(20400).length,0);
});
test('lane: a kick while busy follows at once, never alongside',async()=>{
  let calls=0,release;const delays=[];
  const lane=new LatestLane(()=>{calls++;return new Promise(r=>release=r);},{interval:2000,setTimer:(fn,ms)=>delays.push(ms),clearTimer(){}});
  lane.start();lane.kick();assert.equal(calls,1);release();await new Promise(r=>setImmediate(r));
  assert.deepEqual(delays,[0]);lane.stop();
});
test('speech: a duplicate recognition result is acted on once',()=>{
  let now=1000;const heard=[];class R{start(){this.onstart();}abort(){this.onend?.();}}
  const s=new SpeechManager({Recognition:R,onCommand:x=>heard.push(x),now:()=>now,setTimer(){},clearTimer(){}});
  s.listen(true);const event={resultIndex:0,results:[Object.assign([{transcript:'find chair'}],{isFinal:true})]};
  s.rec.onresult(event);now+=200;s.rec.onresult(event);assert.deepEqual(heard,['find chair']);
  now+=1500;s.rec.onresult(event);assert.equal(heard.length,2);
});
test('speech: long runs of routine talk leave a gap to say Stop; the gap ends',()=>{
  let now=0;class R{start(){this.onstart?.();}abort(){this.onend?.();}}
  const s=new SpeechManager({Recognition:R,synthesis:null,now:()=>now,setTimer(){},clearTimer(){}});
  s.listen(true);for(let i=0;i<4;i++)s.enqueue({key:'k'+i,text:'x'});
  assert.equal(s.needsGap(),true);now+=2500;assert.equal(s.needsGap(),false);
});

test('overlay: landscape and portrait frames map through the letterbox',()=>{
  let f=O.fit({w:960,h:540},{w:400,h:400});
  assert.deepEqual(O.point(f,[0,0]),[0,87.5]);assert.deepEqual(O.point(f,[960,540]),[400,312.5]);
  f=O.fit({w:540,h:960},{w:400,h:400});
  assert.deepEqual(O.point(f,[0,0]),[87.5,0]);assert.deepEqual(O.point(f,[540,960]),[312.5,400]);
});
test('overlay: rotating the screen moves the same point with the picture',()=>{
  for(const view of [{w:390,h:300},{w:700,h:330}]){
    const f=O.fit({w:720,h:960},view),[x,y]=O.point(f,[360,480]);
    assert.ok(Math.abs(x-view.w/2)<1e-9&&Math.abs(y-view.h/2)<1e-9);
  }
});
test('overlay: an oriented quad is drawn as its four mapped corners, not as a box',()=>{
  const pts=[],ctx=new Proxy({measureText:()=>({width:30}),moveTo:(x,y)=>pts.push([x,y]),lineTo:(x,y)=>pts.push([x,y])},{get:(o,k)=>o[k]||(()=>{})});
  O.paint({getContext:()=>ctx},{frame:{w:100,h:100},items:[{role:'text',it:{kind:'text',label:'EXIT',box:[10,10,90,50],quad:[[20,10],[90,30],[80,50],[10,30]]}}]},{width:200,height:200});
  assert.deepEqual(pts.slice(4),[[40,20],[180,60],[160,100],[20,60]]); // after the two grid lines
});
test('overlay: roles are written in words, not only coloured',()=>{
  const it={label:'chair',kind:'object',direction:'on your right',steps:3};
  assert.equal(O.caption(it,'target'),'TARGET chair · RIGHT ~3 st');assert.match(O.caption({...it,confirmed:false},'target'),/^TARGET\?/);
  assert.match(O.caption({...it,critical:true},'hazard'),/^!! chair/);assert.match(O.caption({...it,kind:'text'},'text'),/^TEXT chair · RIGHT$/);
});
test('overlay: labels never overlap or leave the canvas',()=>{
  const taken=[],view={w:300,h:300},a=O.place({x:280,y:-20},{w:100,h:20},taken,view),b=O.place({x:280,y:-20},{w:100,h:20},taken,view);
  assert.deepEqual([a.x,a.y],[200,0]);assert.ok(b.y>=a.y+a.h);
});
test('straightening preview undoes the rotation exactly',()=>{
  let m;const doc={createElement:()=>({getContext:()=>({setTransform:(...v)=>{m=v;},drawImage(){}})})};
  const quad=[[100,100],[200,120],[190,170],[90,150]];
  const c=O.straighten(doc,{width:640},quad,{w:640});
  const map=([x,y])=>[m[0]*x+m[2]*y+m[4],m[1]*x+m[3]*y+m[5]];
  const want=[[0,0],[Math.hypot(100,20),0],[Math.hypot(100,20),Math.hypot(10,50)],[0,Math.hypot(10,50)]];
  quad.forEach((p,i)=>map(p).forEach((v,j)=>assert.ok(Math.abs(v-want[i][j])<1e-6,`${i},${j}: ${v}`)));
  assert.ok(Math.abs(c.width-102)<1);
});

const blank={camera:'off',lanes:{},events:[],interp:null,query:'',match:null};
test('technical: with no data every stage is not run and no number appears',()=>{
  const list=D.stages(blank);
  assert.equal(list.length,6);
  for(const stage of list){
    assert.equal(stage.status,'Not run',stage.name);
    for(const [key,value] of stage.rows)if(key!=='Rule')assert.doesNotMatch(String(value),/\d/,key);
  }
});
test('technical: failure and a missing detector are shown as such',()=>{
  const list=D.stages({...blank,lanes:{text:{result:'failed'},objects:{result:'received',items:[],pipeline:{detectors:[{id:'general',status:'active',count:0,ms:40},{id:'assistive',status:'missing'}]}}}});
  assert.equal(list[2].status,'Failed');assert.equal(list[1].status,'Failed in part');
  assert.match(list[1].rows[1][1],/^missing, Not available boxes, Not available$/);
});
test('technical: CRAFT is never presented as the trained OBB model',()=>{
  const row=D.stages({...blank,lanes:{text:{result:'received',items:[],pipeline:{imgsz:640,text:{engine:'craft'}}}}})[2].rows;
  assert.match(row[0][1],/CRAFT fallback/);assert.equal(row[1][1],D.NA);
});
test('technical: only vision announcements keep their text',()=>{
  const trace=new D.Trace();trace.enabled=true;
  trace.output({key:'track-1-0-',text:'chair, ahead.',priority:3},'announced');
  trace.output({key:'Getting your location for Home.',text:'Getting your location for Home.'},'announced');
  trace.output({key:'route-4',text:'About 300 metres to go.'},'announced');
  assert.deepEqual(trace.events.map(e=>e.text),['Other announcement (text not shown here)','Other announcement (text not shown here)','chair, ahead.']);
});

test('page: every element the app uses exists exactly once',()=>{
  const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
  assert.equal(new Set(ids).size,ids.length,'duplicate id');
  for(const [,id] of app.matchAll(/(?:\$|\bput|\bfill|setVisible)\('([A-Za-z]\w*)'/g))assert.ok(ids.includes(id),id);
  for(const m of app.matchAll(/\$\(on\?'(\w+)':'(\w+)'\)/g))assert.ok(ids.includes(m[1])&&ids.includes(m[2]));
});
test('accessibility: buttons have text names, controls keep a logical order',()=>{
  for(const [,body] of html.matchAll(/<button\b[^>]*>([\s\S]*?)<\/button>/g))assert.ok(body.replace(/<[^>]+>/g,'').trim().length>=2);
  const order=['scanOnce','findBtn','readBtn','navBtn','liveBtn','helpBtn','settingsBtn','queryInput','voiceBtn','silenceBtn'].map(id=>html.indexOf(`id="${id}"`));
  assert.deepEqual(order,[...order].sort((a,b)=>a-b));assert.doesNotMatch(html,/tabindex="[1-9]/);
});
test('accessibility: one heading level one per screen, one status live region, named landmarks',()=>{
  assert.equal((html.match(/<h1\b/g)||[]).length,2); // the modal welcome screen, then the app
  assert.equal((html.match(/aria-live=/g)||[]).length,1);
  assert.match(html,/<main id="app"/);assert.match(html,/<nav id="mainGrid" aria-label=/);assert.match(html,/<label id="queryLabel" for="queryInput">/);
});
test('accessibility: text scales, zoom is allowed, motion is optional, focus is visible',()=>{
  assert.doesNotMatch(html,/user-scalable=no|maximum-scale/);assert.doesNotMatch(html,/font-size:\s*[\d.]+px/);
  assert.match(html,/prefers-reduced-motion:reduce/);assert.match(html,/:focus-visible\{outline:4px/);
});
test('privacy: no storage beyond preferences and calibration, no recording, no outside script',()=>{
  const js=fs.readdirSync('web').filter(f=>f.endsWith('.js')).map(f=>fs.readFileSync('web/'+f,'utf8')).join('\n');
  assert.doesNotMatch(js,/MediaRecorder|indexedDB|sessionStorage|toDataURL/);
  assert.deepEqual([...new Set([...js.matchAll(/localStorage\.setItem\('([^']+)'/g)].map(m=>m[1]))].sort(),['av_vfov','nx_prefs']);
  assert.doesNotMatch(html,/<script[^>]+src="https?:/);
});

// ---- the redesign: one theme file, a decorative avatar, motion that can be switched off ----
const theme=fs.readFileSync('web/theme.css','utf8'),style=html.slice(html.indexOf('<style>'),html.indexOf('</style>'));
test('theme: the page names no colour of its own and uses only tokens that exist',()=>{
  assert.doesNotMatch(style,/rgba?\(|#[0-9a-f]{6}\b|#[0-9a-f]{3}\b(?=[;\s,)!])/i);
  const defined=new Set([...theme.matchAll(/(--nx-[\w-]+)\s*:/g)].map(m=>m[1]));
  for(const [,name] of style.matchAll(/var\((--nx-[\w-]+)/g))assert.ok(defined.has(name),name);
  assert.match(html,/<link rel="stylesheet" href="\/theme\.css">/);
  for(const hex of ['#F8FAFF','#EEF4FF','#DDEBFF','#D1E3FD','#6230FD','#8A8BEB','#C748F7','#E480A0','#242656','#4A5278','#7F87A8','#E3E8F4','#D92D20','#F79009','#12B76A','#2E6FF2','#FFD509'])
    assert.ok(theme.includes(hex),hex);
});
test('avatar: decoration is hidden from screen readers, and every state the app sets has a look',()=>{
  const avatars=[...html.matchAll(/<div class="avatar[^"]*"([^>]*)>/g)];
  assert.equal(avatars.length,2);for(const [,attrs] of avatars)assert.match(attrs,/aria-hidden="true"/);
  assert.match(html,/<div id="alertBanner" aria-hidden="true" hidden>/);   // spoken and in the transcript already
  for(const [,attrs] of html.matchAll(/<p class="avatar-say"([^>]*)>/g))assert.match(attrs,/aria-hidden="true"/);
  const states=[...app.slice(app.indexOf('function avatarState')).split('\n}')[0].matchAll(/'([a-z]+)'/g)].map(m=>m[1]);
  for(const state of new Set(['idle','listening','thinking','observing','speaking','error','high','critical']))
    {assert.ok(states.includes(state),state);if(state!=='idle')assert.ok(style.includes(`[data-avatar="${state}"]`),state);}
});
test('motion: reduced motion stops every animation, pseudo-elements included; a warning has no decoration',()=>{
  assert.match(style,/prefers-reduced-motion:reduce\)\{\*,\*::before,\*::after\{animation:none!important;transition:none!important\}/);
  // every animation is declared inside the no-preference block or is the reduced-motion rule itself
  const outside=style.replace(/@media\(prefers-reduced-motion:no-preference\)\{[\s\S]*?\n  \}/,'').replace(/@keyframes[^\n]*/g,'').replace(/animation:none!important/g,'');
  assert.doesNotMatch(outside,/animation:/);
  const calm=style.slice(style.indexOf('@media(prefers-reduced-motion:no-preference)'));
  assert.doesNotMatch(calm.split('@keyframes')[0],/data-avatar="(high|critical|error)"/);
});
test('avatar art is optional: no sound, no autoplay attribute in the page, the orb is always there',()=>{
  const js=fs.readFileSync('web/avatar.js','utf8');
  assert.match(js,/muted:true/);assert.match(js,/prefers-reduced-motion: reduce/);assert.match(js,/document\.hidden\)video\.pause\(\)/);
  assert.doesNotMatch(html,/<video[^>]+src=/);assert.equal((html.match(/<span class="core">/g)||[]).length,2);
});

test('welcome: few words, the portrait is in the page, and the orb stays behind it as the fallback',()=>{
  const gate=html.slice(html.indexOf('<div id="gate"'),html.indexOf('<main id="app"'));
  assert.match(gate,/<p class="hello">Hi, I’m Nexora\.<\/p>\s*<p class="sub">See\. Read\. Guide\.<\/p>/);
  assert.doesNotMatch(gate,/understand your surroundings/);                      // the long line moved to the spoken introduction
  assert.match(gate,/<button id="skipIntro">Start without intro<\/button>/);
  assert.match(gate,/<p id="gateChip" aria-hidden="true" hidden><\/p>/);        // the short notice; the full one is #gateHint
  assert.match(style,/#gateHint\{position:absolute;width:1px;height:1px/);       // announced, not drawn
  const portraits=[...html.matchAll(/<span class="core"><\/span>\s*<img class="art" src="\/nexora-avatar\.webp\?v=\d+" alt=""/g)];
  assert.equal(portraits.length,2);                                              // orb first, portrait over it, in both avatars
  assert.ok(fs.statSync('web/nexora-avatar.webp').size<150000);                  // a phone should not wait for it
});
