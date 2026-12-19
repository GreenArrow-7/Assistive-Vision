const {test}=require('node:test');
const assert=require('node:assert/strict');
const {Workflow}=require('../web/workflow.js');
test('welcome, modes, back, stop, repeat and natural commands',()=>{
  const w=new Workflow();assert.equal(w.mode,'WELCOME');
  for(const [q,mode] of [['Start','ENVIRONMENT'],['one','ENVIRONMENT_SCAN'],['two','SEARCH'],['three','NAVIGATION'],['back','MAIN_MENU'],['stop','STOPPED'],['repeat','REPEAT']]){
    const c=w.command(q);assert.equal(c[0],mode);if(!['REPEAT','ENVIRONMENT_SCAN'].includes(mode))w.transition(...c);
  }
  assert.deepEqual(w.command('find room 205'),['SEARCH','room 205']);
  assert.deepEqual(w.command('go to Bangalore'),['NAVIGATION','bangalore']);
  w.transition('SEARCH');assert.deepEqual(w.command('washroom'),['SEARCH','washroom']);
});
test('natural search and scan phrases, fillers and trailing qualifiers',()=>{
  const w=new Workflow();
  assert.deepEqual(w.command('Where is the exit?'),['SEARCH','the exit']);
  assert.deepEqual(w.command('Hey Nexora, please look for room 12'),['SEARCH','room 12']);
  assert.deepEqual(w.command('I\u2019m looking for the washroom'),['SEARCH','the washroom']);
  assert.deepEqual(w.command('Where can I find the exit?'),['SEARCH','the exit']);
  assert.deepEqual(w.command('where is the washroom located'),['SEARCH','the washroom']);
  assert.deepEqual(w.command('find a pharmacy nearby'),['SEARCH','a pharmacy']);
  for(const phrase of ['What\u2019s around me?','describe my surroundings','what is ahead','look around'])assert.deepEqual(w.command(phrase),['ENVIRONMENT_SCAN']);
  assert.deepEqual(w.command('stop scanning, please'),['STOPPED']);
  for(const phrase of ['stop microphone','stop listening','close app'])assert.deepEqual(w.command(phrase),['CLOSE']);
  assert.equal(w.command('...'),null);
});
test('cancel, yes and no are never taken as a target; Maps opens only on an explicit yes or open maps',()=>{
  const w=new Workflow();
  assert.deepEqual(w.command('open maps'),['OPEN_MAPS']);assert.equal(w.command('yes'),null);
  w.transition('NAVIGATION');
  for(const phrase of ['cancel','never mind'])assert.deepEqual(w.command(phrase),['CANCEL']);
  for(const phrase of ['yes','no','okay'])assert.equal(w.command(phrase),null);
  assert.deepEqual(w.command('City Hospital'),['NAVIGATION','city hospital']);
  w.transition('SEARCH');assert.deepEqual(w.command('cancel'),['CANCEL']);
  w.transition('NAVIGATION','City Hospital');w.awaiting='MAPS';
  for(const phrase of ['yes','Yes, please.','okay','go ahead','open maps'])assert.deepEqual(w.command(phrase),['OPEN_MAPS']);
  for(const phrase of ['no','not now','No, thank you.','nope not today'])assert.deepEqual(w.command(phrase),['MAIN_MENU']);
  assert.deepEqual(w.command('cancel'),['CANCEL']); // the app turns this into the menu when nothing is being scanned
  for(const phrase of ['yes open it','Yes, open maps','yeah sure','sure go ahead'])assert.deepEqual(w.command(phrase),['OPEN_MAPS']);
  for(const phrase of ['yes or no','okay stop','okay not now'])assert.equal(w.command(phrase),null);
  assert.equal(w.command('city hospital'),null); // stray speech at the prompt is not a new destination
  assert.deepEqual(w.command('stop'),['STOPPED']);
  w.transition('MAIN_MENU');assert.equal(w.awaiting,null);assert.equal(w.command('yes'),null);
});
test('targets keep their punctuation; questions with a pronoun are not searches',()=>{
  const w=new Workflow();
  assert.deepEqual(w.command('Navigate to MG Road, Bangalore.'),['NAVIGATION','mg road, bangalore']);
  assert.deepEqual(w.command('find room 2.5'),['SEARCH','room 2.5']);
  assert.deepEqual(w.command('go to U.S. Embassy'),['NAVIGATION','u.s. embassy']);
  for(const phrase of ['where are we','Where is it?','show me'])assert.equal(w.command(phrase),null);
  assert.deepEqual(w.command('menu'),['MAIN_MENU']);assert.equal(w.command('No, thanks.'),null);
  w.transition('NAVIGATION');assert.equal(w.command('where are we'),null);
  assert.deepEqual(w.command('12, Park Street'),['NAVIGATION','12, park street']);
});
