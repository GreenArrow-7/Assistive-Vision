/* Grounded answers: every sentence is composed from detections handed in. No DOM, no network, no model. */
(function(root){
  const norm=s=>String(s??'').toLowerCase().normalize('NFKC').replace(/[^\p{L}\p{N}]+/gu,' ').trim();
  const ALIAS={people:'person',bin:'dustbin',bins:'dustbin','trash can':'dustbin','garbage bin':'dustbin',sofa:'couch',staircase:'stairs',steps:'stairs'};
  const bare=s=>norm(s).replace(/^(the|a|an|that|this|my) /,'');
  const singular=s=>s==='stairs'?s:/(ches|shes|xes)$/.test(s)?s.slice(0,-2):s.replace(/([^s])s$/,'$1');
  function names(label,wanted){
    const q=bare(wanted);if(!q)return false;
    const key=ALIAS[q]||singular(q),text=` ${norm(label)} `;
    return text.includes(` ${key} `)||text.includes(` ${q} `);
  }
  // The server's wording for the unvalidated class is a whole clause and cannot sit inside a list.
  const spokenName=label=>/cannot reliably tell/.test(label)?'stairs of unknown direction':String(label);
  const article=name=>/^stairs/i.test(name)?name:(/^[aeiou]/i.test(name)?'an ':'a ')+name;
  const plural=name=>name==='person'?'people':/(ch|sh|s|x)$/.test(name)?name+'es':name+'s';
  const where=direction=>!direction||/ahead/.test(direction)?'ahead':direction;
  const distance=steps=>!steps?'':steps>30?'far away':`about ${steps} ${steps===1?'step':'steps'} away`;
  const list=parts=>parts.length<2?parts.join(''):parts.slice(0,-1).join(', ')+(parts.length>2?',':'')+' and '+parts.at(-1);

  const EMPTY='I cannot identify enough objects in the current view. Try pointing the camera toward the surroundings.';
  /* One short description. Objects need confirmation; text seen in one reading is worded as uncertain. */
  function composeScene(tracks,{important=()=>false,limit=3}={}){
    const groups=new Map();
    for(const t of tracks){
      if(t.item.kind==='text'||!t.stable)continue;
      const key=norm(t.item.label)+'|'+where(t.item.direction),g=groups.get(key);
      if(!g){groups.set(key,{item:t.item,tracks:[t]});continue;}
      g.tracks.push(t);
      if(t.item.critical&&!g.item.critical||!!t.item.critical===!!g.item.critical&&(t.item.steps||99)<(g.item.steps||99))g.item=t.item;
    }
    const chosen=[...groups.values()].sort((a,b)=>Number(!!b.item.critical)-Number(!!a.item.critical)||
      Number(b.item.kind==='hazard')-Number(a.item.kind==='hazard')||(a.item.steps||99)-(b.item.steps||99)).slice(0,limit);
    const phrase=g=>{
      const name=spokenName(g.item.label),n=g.tracks.length;
      return [n>1&&!/^stairs/.test(name)?`${n} ${plural(name)}`:article(name),distance(g.item.steps),where(g.item.direction)].filter(Boolean).join(' ');
    };
    const text=tracks.filter(t=>t.item.kind==='text').sort((a,b)=>Number(important(b.item.label))-Number(important(a.item.label))||
      Number(!!b.stable)-Number(!!a.stable)||b.item.conf-a.item.conf)[0];
    const warn=chosen.filter(g=>g.item.critical),parts=chosen.filter(g=>!g.item.critical).map(phrase);
    if(text){
      const sure=text.stable&&!(text.item.conf<.6);
      parts.push(!sure?`text that may read ${text.item.label}`:important(text.item.label)?`a sign that says ${text.item.label}`:`text that reads ${text.item.label}`);
    }
    const sentences=warn.map(g=>`Warning. ${phrase(g)}.`);
    if(parts.length)sentences.push(`I can ${warn.length?'also ':''}see ${list(parts)}.`);
    return {text:sentences.join(' ')||EMPTY,empty:!sentences.length,
      used:chosen.flatMap(g=>g.tracks).concat(text?[text]:[]),
      subjects:chosen.map(g=>g.item.label).concat(text?[text.item.label]:[])};
  }

  const NO_TEXT="I couldn't read the text clearly. Please try another angle.";
  /* Reading order, duplicates removed, words untouched. Below .6 the result is worded as uncertain. */
  function composeReading(items){
    const mid=i=>(i.box[1]+i.box[3])/2,rows=[];
    for(const item of (items||[]).filter(i=>i.box&&i.conf>=.4).sort((a,b)=>mid(a)-mid(b))){
      const row=rows.at(-1),height=item.box[3]-item.box[1];
      if(row&&Math.abs(mid(item)-row.y)<Math.min(height,row.h)/2)row.items.push(item);
      else rows.push({y:mid(item),h:height,items:[item]});
    }
    const seen=new Set(),lines=[];
    for(const item of rows.flatMap(r=>r.items.sort((a,b)=>a.box[0]-b.box[0]))){
      const key=norm(item.label);if(seen.has(key)||lines.length>=8)continue;
      seen.add(key);lines.push({label:item.label,conf:item.conf,angle:item.angle,sure:item.conf>=.6});
    }
    const sure=lines.filter(l=>l.sure).map(l=>l.label),unsure=lines.filter(l=>!l.sure).map(l=>l.label);
    const text=!lines.length?NO_TEXT:[sure.length?`I can read: ${sure.join('. ')}.`:'',
      unsure.length?`I am not sure, but it may ${sure.length?'also ':''}say: ${unsure.join('. ')}.`:''].filter(Boolean).join(' ');
    return {lines,text,status:!lines.length?'none':sure.length?'read':'uncertain'};
  }

  /* An answer about something seen lately, or null. The caller passes only sightings inside the memory window. */
  function locateAnswer(sightings,target,now,{current=2500}={}){
    const hits=sightings.filter(s=>names(s.item.label,target)).sort((a,b)=>b.at-a.at);
    if(!hits.length)return null;
    const live=hits.filter(s=>s.visible&&now-s.at<=current);
    if(live.length>1){
      const kinds=new Set(live.map(s=>norm(s.item.label)));
      if(kinds.size>1)return {ambiguous:[...kinds].slice(0,3),hits:live};
      const each=live.slice(0,3).map(s=>['one',distance(s.item.steps),where(s.item.direction)].filter(Boolean).join(' '));
      return {text:`I can see ${live.length} ${plural(spokenName(live[0].item.label))}: ${list(each)}.`,hits:live};
    }
    const it=(live[0]||hits[0]).item,name=spokenName(it.label),place=where(it.direction)==='ahead'?'ahead of you':it.direction;
    const subject=it.kind==='text'?`The text ${name}`:`The ${name}`,be=/^stairs/.test(name)?['are','were']:['is','was'];
    if(live.length)return {text:`${subject} ${be[0]} ${[distance(it.steps),place].filter(Boolean).join(', ')}.`,hits:live};
    const seconds=Math.max(1,Math.round((now-hits[0].at)/1000));
    return {text:`${subject} ${be[1]} last detected ${place}, ${seconds} ${seconds===1?'second':'seconds'} ago. The view may have changed since then.`,
      hits:[hits[0]],past:true};
  }

  const SAFETY='I cannot tell you whether it is safe to walk or cross. I can miss obstacles. Use your cane, guide dog or a person you trust.';
  const UNSUPPORTED='I can help find objects, read text, describe your surroundings, or search for places.';
  const FIXED=[
    [/^(is|are) (it|this|that|the (path|way|road|floor|area|crossing|route)|there) (safe|clear)\b/,'SAFETY'],
    [/^((can|may|should|shall|could) i |is it (ok|okay) to )(safely )?(cross|walk|go ahead|move forward|proceed)\b/,'SAFETY'],
    [/^(is it safe|safe to cross|is the coast clear|tell me (if|whether) it('s| is) safe)/,'SAFETY'],
    [/^(tell me what you (can )?see|what can you see around me|describe what you see|what is around|what's around|describe the surrounding|describe scene|scene description|describe my surrounding)$/,'SCENE'],
    [/^(describe again|describe it again|fresh description|scan surroundings again|new description|update the description)$/,'SCENE_FRESH'],
    [/^(repeat|say again) (the |my |last )*(description|scene|scene description|summary)$/,'SCENE_REPEAT'],
    [/^(repeat|say again) (the |my |last )*(reading|text)$|^repeat last reading$/,'READ_REPEAT'],
    [/^(read again|scan again|read it again|scan the text again|read the text again|scan text again|what is written|what's written|read the sign|read text mode)$/,'READ_AGAIN'],
    [/^(stop reading|exit read mode|close reading|cancel reading)$/,'READ_STOP'],
    [/^(stop speaking|stop talking)$/,'SPEAK_STOP'],
    [/^(stop searching|stop search|stop finding|stop find mode|exit find mode|cancel search|stop looking)$/,'FIND_STOP'],
    [/^(change target|change the target|find something else|search for something else)$/,'FIND_CHANGE'],
    [/^(stop navigation|end navigation|cancel navigation|exit navigation|stop navigating)$/,'NAV_STOP'],
    [/^(change destination|change the destination|new destination)$/,'NAV_CHANGE'],
    [/^(repeat (the |last )?(direction|directions|instruction|instructions)|repeat next instruction)$/,'NAV_REPEAT'],
    [/^((what is|what's|whats|tell me|give me) )?(my |the )?next (instruction|direction|turn|step)$|^what do i do next$|^where do i turn$/,'NAV_NEXT'],
    [/^(how far|how long) (is |to |until |till )*(the |my )?destination$|^(distance|time) to (the |my )?destination$|^how much (further|farther|longer)$|^remaining distance$/,'NAV_LEFT'],
    [/^(introduction|tutorial|hear (the )?introduction|play (the )?introduction|repeat (the )?introduction|how do i use (this|nexora|the app))$/,'INTRO'],
    [/^(technical (demo|view|mode|demo mode)|demo view|open technical (view|demo)|show (the )?pipeline)$/,'TECH_ON'],
    [/^(exit|close|stop|hide) (the )?(technical (demo|view|mode|demo mode)|demo view|pipeline)$/,'TECH_OFF'],
  ];
  function followUp(raw){
    const q=String(raw).toLowerCase().replace(/[‘’]/g,"'").replace(/[.!?,]+/g,' ').replace(/\s+/g,' ').trim()
      .replace(/^(?:(?:hey |ok |okay )?nexora|please) /,'').replace(/^(?:can you|could you) (?!see)(?:please )?/,'').replace(/ please$/,'');
    if(!q)return null;
    for(const [pattern,intent] of FIXED)if(pattern.test(q))return [intent];
    // Two actions in one breath: carrying out either one would be a guess.
    if(/^(start|stop|find|locate|read|describe|navigate)\b.*\b(and then|and|then) (start|stop|find|locate|read|describe|navigate)\b/.test(q))return ['CONFLICT'];
    if(/^(where is|where's|wheres|where was|which side is|where are) (it|that|this|that object|this object|the object|that thing|they)( now| on)?$|^is (it|that|that object) still there$/.test(q))return ['WHERE_IT'];
    if(/^(find|locate|look for|search for) (it|that|that object|this object|that thing)( again)?$/.test(q))return ['FIND_IT'];
    if(/^how far (away )?is (that|this|that object|this object|the object|that thing)( away)?$/.test(q))return ['HOW_FAR_IT'];
    let m=q.match(/^how far (?:away )?is (the .+?|an? .+?)(?: away)?$/);
    if(m&&!/\b(nearest|closest)\b/.test(m[1]))return ['HOW_FAR',bare(m[1])];
    m=q.match(/^(?:where is|where's|wheres|where are|which side is|where was) ((?:the|that|my|a|an) .+?)(?: now| on)?$/);
    if(m&&!/\b(nearest|closest|located|nearby|near me)\b/.test(m[1]))return ['WHERE',m[1]];
    m=q.match(/^(?:do you see|can you see|is there) (an? .+?|any .+?)(?: here| in view)?$/);
    if(m&&!/\b(near|nearby|nearest)\b/.test(m[1]))return ['WHERE',m[1].replace(/^any /,'')];
    if(/^(what colou?r|how many|who (is|are)|why\b|how old|what brand|what time is it|what day|what date|tell me a joke)/.test(q))return ['UNSUPPORTED'];
    return null;
  }
  // Speech clearly put to the app gets an answer; talk nearby stays ignored.
  const isRequest=raw=>/^\s*((hey |ok |okay )?nexora|what|what's|who|why|how|when|which|can you|could you|will you|do you|tell me|show me|play|book|order|send|call)\b/i.test(raw);

  root.AssistiveAssist={norm,names,bare,where,spokenName,composeScene,composeReading,locateAnswer,followUp,isRequest,EMPTY,NO_TEXT,SAFETY,UNSUPPORTED};
  if(typeof module!=='undefined')module.exports=root.AssistiveAssist;
})(typeof window!=='undefined'?window:globalThis);
