/* Haptics, route guidance and the new voice intents: pure logic, no browser. */
const {test}=require('node:test');const assert=require('node:assert/strict');
const {Haptics,PATTERNS,GAPS}=require('../web/haptics.js');
const {RouteGuide,metres,offPath,spokenDistance}=require('../web/guidance.js');
const {Workflow}=require('../web/workflow.js');
const {framePosition,textIsImportant}=require('../web/realtime.js');

test('haptic cues are distinct, rate limited per kind, and optional',()=>{
  let now=1000;const fired=[];
  const h=new Haptics({vibrate:p=>{fired.push(p);return true;},now:()=>now});
  // Six cues, six different rhythms: they can be told apart without looking.
  assert.equal(new Set(Object.values(PATTERNS).map(String)).size,6);
  assert.deepEqual(Object.keys(PATTERNS).sort(),['command','error','found','tap','turn','warning']);
  assert.equal(h.fire('warning'),true);assert.equal(h.fire('warning'),false);   // a hazard that stays in view does not buzz non-stop
  now+=GAPS.warning;assert.equal(h.fire('warning'),true);
  // The limit is per kind: a turn cue is not swallowed by the warning that just fired.
  assert.equal(h.fire('turn'),true);assert.equal(h.fire('found'),true);
  assert.equal(h.fire('nonsense'),false);
  const count=fired.length;h.enabled=false;now+=60000;
  assert.equal(h.fire('warning'),false);assert.equal(fired.length,count);       // switched off in Settings: silent
});
test('haptics never throw where the browser cannot vibrate',()=>{
  const none=new Haptics({});assert.equal(none.supported,false);assert.equal(none.fire('warning'),false);   // iOS Safari
  const broken=new Haptics({vibrate:()=>{throw new Error('NotAllowed');}});assert.equal(broken.fire('tap'),false);
  const refused=new Haptics({vibrate:()=>false});assert.equal(refused.fire('tap'),false);
});

// A short L-shaped walk: north along one street, then east along another.
const ROUTE={name:'Apollo Pharmacy',path:[[12.3000,76.6390],[12.3008,76.6390],[12.3008,76.6400]],steps:[
  {instruction:'Head north on Sayyaji Rao Road',type:'depart',distance_m:90,lat:12.3000,lon:76.6390},
  {instruction:'Turn right onto Irwin Road',type:'turn',modifier:'right',distance_m:110,lat:12.3008,lon:76.6390},
  {instruction:'You are near the destination, on your left',type:'arrive',distance_m:0,lat:12.3008,lon:76.6400}]};
const at=(latitude,longitude,accuracy=8)=>({latitude,longitude,accuracy});

test('guidance announces a turn ahead, then at the turn, then arrival; nothing twice',()=>{
  const g=new RouteGuide(ROUTE);
  assert.equal(g.start(),'Head north on Sayyaji Rao Road for about 90 metres.');
  assert.deepEqual(g.update(at(12.3001,76.6390)),[]);                              // far from the turn: silent
  const ahead=g.update(at(12.3005,76.6390));
  assert.equal(ahead.length,1);assert.equal(ahead[0].type,'approach');
  assert.match(ahead[0].text,/^In about 30 metres, turn right onto Irwin Road\.$/);
  assert.deepEqual(g.update(at(12.30055,76.6390)),[]);                             // already announced
  assert.deepEqual(g.update(at(12.3008,76.6390)),[{type:'turn',text:'Turn right onto Irwin Road now.'}]);
  assert.deepEqual(g.update(at(12.3008,76.6395)),[]);
  const end=g.update(at(12.3008,76.63995));
  assert.deepEqual(end,[{type:'arrive',text:'You are near Apollo Pharmacy. I cannot confirm the exact entrance.'}]);
  assert.equal(g.done,true);assert.deepEqual(g.update(at(12.3008,76.6400)),[]);   // finished: quiet
});
test('one stray fix is GPS drift; three in a row is a wrong turn',()=>{
  const g=new RouteGuide(ROUTE);
  const off=at(12.3004,76.6380);                                                   // about 110 m west of the route
  assert.ok(offPath([off.latitude,off.longitude],ROUTE.path)>90);
  assert.deepEqual(g.update(off),[]);assert.deepEqual(g.update(at(12.3002,76.6390)),[]);   // back on the line: forgiven
  assert.deepEqual(g.update(off),[]);assert.deepEqual(g.update(off),[]);
  assert.deepEqual(g.update(off),[{type:'offroute',text:'You seem to be off the route. Recalculating.'}]);
});
test('a vague fix never produces a turn: it is said once and waited out',()=>{
  const g=new RouteGuide(ROUTE);
  const vague=g.update(at(12.3008,76.6390,90));                                    // standing on the turn, but 90 m uncertain
  assert.deepEqual(vague,[{type:'weak',text:'GPS signal is weak. Directions may lag behind where you are.'}]);
  assert.deepEqual(g.update(at(12.3008,76.6390,90)),[]);assert.equal(g.next,1);
  assert.equal(g.update(at(12.3008,76.6390,10))[0].type,'turn');                   // a good fix resumes guidance
});
test('guidance survives a skipped fix, bad input and an empty route',()=>{
  const g=new RouteGuide(ROUTE);
  // The fix jumped past the turn straight to the destination.
  assert.equal(g.update(at(12.3008,76.6400))[0].type,'arrive');
  const h=new RouteGuide(ROUTE);assert.deepEqual(h.update({latitude:NaN,longitude:76.6}),[]);
  const empty=new RouteGuide({});assert.equal(empty.start(),'');assert.deepEqual(empty.update(at(12.3,76.6)),[]);assert.equal(empty.remaining([12.3,76.6]),0);
});
test('remaining distance and spoken distances are plain numbers',()=>{
  const g=new RouteGuide(ROUTE);
  const left=g.remaining([12.3000,76.6390]);assert.ok(left>180&&left<220,String(left));   // 89 m to the turn + 110 m after it
  assert.equal(spokenDistance(4),'10 metres');assert.equal(spokenDistance(236),'240 metres');assert.equal(spokenDistance(1840),'1.8 kilometres');
  assert.ok(Math.abs(metres([12.3,76.639],[12.3008,76.639])-89)<2);
});

test('map questions, sign questions and settings are separate intents',()=>{
  const w=new Workflow();
  // The nearest of something is a question about the map; the same thing unqualified is searched in view.
  assert.deepEqual(w.command('find the nearest pharmacy'),['PLACE','nearest pharmacy']);
  assert.deepEqual(w.command('Where is the closest ATM?'),['PLACE','nearest atm']);
  assert.deepEqual(w.command('nearest washroom'),['PLACE','nearest washroom']);
  assert.deepEqual(w.command('find a pharmacy sign'),['SEARCH','a pharmacy sign']);
  assert.deepEqual(w.command('find a chair'),['SEARCH','a chair']);
  assert.deepEqual(w.command('find something'),['SEARCH']);
  assert.deepEqual(w.command('what can you see'),['ENVIRONMENT_SCAN']);
  for(const [phrase,intent] of [['guide me','GUIDE'],['start directions','GUIDE'],['stop guidance','STOP_GUIDE'],['open uber','OPEN_UBER'],
    ['book a cab','OPEN_UBER'],['read text','READ_TEXT'],['what does it say','READ_TEXT'],['settings','SETTINGS'],['vibration off','HAPTICS_OFF'],
    ['turn on vibration','HAPTICS_ON'],['speak faster','FASTER'],['slow down','SLOWER']])assert.deepEqual(w.command(phrase),[intent],phrase);
  // Stopping directions is not stopping the scan, and the old commands are untouched.
  assert.deepEqual(w.command('stop'),['STOPPED']);assert.deepEqual(w.command('help'),['HELP']);assert.deepEqual(w.command('repeat'),['REPEAT']);
  // Guidance can be asked for at the Maps question; unrelated speech there is still ignored.
  w.transition('NAVIGATION','City Hospital');w.awaiting='MAPS';
  assert.deepEqual(w.command('guide me'),['GUIDE']);assert.equal(w.command('city hospital'),null);
});
test('a sign is placed in the picture; more sign words count as signs',()=>{
  assert.equal(framePosition([.05,.05,.25,.2]),'upper left part of the camera view');
  assert.equal(framePosition([.7,.75,.95,.95]),'lower right part of the camera view');
  assert.equal(framePosition([.4,.05,.6,.2]),'upper part of the camera view');
  assert.equal(framePosition([.4,.4,.6,.6]),'');                                   // dead centre: nothing to add
  for(const label of ['City Hospital','ATM','Drinking Water','Ticket Counter'])assert.equal(textIsImportant(label),true,label);
  assert.equal(textIsImportant('the quick brown fox jumps over the lazy dog'),false);
});
