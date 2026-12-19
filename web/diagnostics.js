/* Technical view: what really happened to the latest frames. A value that was not reported reads "Not available". */
(function(root){
  const NA='Not available';
  const ms=v=>!Number.isFinite(v)?NA:v===0?'under 0.01 ms':v<1?`${v.toFixed(2)} ms`:`${Math.round(v)} ms`;
  const num=v=>Number.isFinite(v)?String(v):NA;
  // Spoken text is shown only for sentences made from camera results: destinations and location stay out of this view.
  const VISION=/^(track|summary|reading|answer)-/;
  const PRIORITY=['0 critical','1 hazard, target or answer','2 sign text','3 ordinary object'];
  const OPEN=new Set(['queued','announcing']);
  class Trace{
    constructor(){this.enabled=false;this.revision=0;this.clear();}
    clear(){this.lanes={};this.events=[];this.interp=null;this.revision++;}
    lane(name,patch,fresh=false){
      if(!this.enabled)return;
      this.lanes[name]=fresh?{...patch}:{...this.lanes[name],...patch};this.revision++;
    }
    interpreted(value){if(this.enabled){this.interp=value;this.revision++;}}
    output(event,outcome,at=Date.now()){
      if(!this.enabled||!event)return;
      // The key of an ordinary announcement is its sentence, so it is dropped along with the text.
      const key=VISION.test(event.key||'')?String(event.key):'other',open=this.events.find(e=>e.key===key&&OPEN.has(e.outcome));
      const row=open||{key,text:key!=='other'?String(event.text||''):'Other announcement (text not shown here)',priority:event.priority};
      this.events=[row,...this.events.filter(e=>e!==row)].slice(0,8);
      row.outcome=outcome;
      if(outcome==='announcing'&&Number.isFinite(event.captured))row.latency=at-event.captured;
      this.revision++;
    }
  }
  function stages(s){
    const o=s.lanes.objects,t=s.lanes.text;
    const seen=lane=>lane?.result==='received'||lane?.result==='discarded as stale';
    const status=lane=>!lane?'Not run':lane.result==='waiting'?'Running':lane.result==='failed'?'Failed':seen(lane)?'Completed':NA;
    const shot=o||t,detectors=o?.pipeline?.detectors,text=t?.pipeline?.text;
    const items=[...(seen(o)?o.items||[]:[]),...(seen(t)?t.items||[]:[])];
    const partial=status(o)==='Completed'&&detectors?.some(p=>p.status!=='active');
    const last=s.events[0];
    const conf=i=>Number.isFinite(i.conf)?i.conf.toFixed(2):NA;
    return [
      {id:'camera',name:'Camera input',status:shot?'Completed':s.camera==='on'?'Running':'Not run',rows:[
        ['Camera',s.camera||NA],
        ['Camera frame',shot?.source?`${shot.source.w} × ${shot.source.h} px`:NA],
        ['Sent to the server',shot?.sent?`${shot.sent.w} × ${shot.sent.h} px, ${Math.max(1,Math.round(shot.bytes/1024))} KB JPEG`:NA],
        ['Object request',o?`${o.result}, round trip ${ms(o.roundtrip)}`:'Not run'],
        ['Text request',t?`${t.result}, round trip ${ms(t.roundtrip)}`:'Not run']]},
      {id:'objects',name:'Object detection',status:partial?'Failed in part':status(o),rows:[
        ...[['general','General YOLOv8n (COCO)'],['assistive','Indoor YOLOv8n (fine-tuned)']].map(([id,name])=>{
          const p=detectors?.find(x=>x.id===id);
          return [name,p?`${p.status}, ${num(p.count)} boxes, ${ms(p.ms)}`:NA];}),
        ['Inference size',o?.pipeline?.imgsz?`${o.pipeline.imgsz} px`:NA],
        ['Device',o?.pipeline?.device||NA],
        ['Detected after fusion',seen(o)?(o.items||[]).map(i=>`${i.label} (${conf(i)})`).join(', ')||'Nothing':NA],
        ['Object stage total',ms(o?.timings?.objects)]]},
      {id:'text',name:'Oriented text and OCR',status:status(t),rows:[
        ['Text detector',text?.engine==='yolov8n-obb'?'YOLOv8n-OBB (text_obb.pt)':text?.engine==='craft'?'CRAFT fallback (OBB model not loaded)':NA],
        ['Inference size',text?.engine==='yolov8n-obb'&&t.pipeline.imgsz?`${t.pipeline.imgsz} px (trained at 960 px)`:NA],
        ['Text regions found',text?.regions?String(text.regions.length):NA],
        ['Detection',ms(text?.detect_ms)],['Straightening',ms(text?.straighten_ms)],['EasyOCR',ms(text?.ocr_ms)],
        ['Recognized',seen(t)?(t.items||[]).map(i=>`"${i.label}" (${conf(i)}${Number.isFinite(i.angle)?`, ${i.angle}°`:''})`).join(', ')||'No text read':NA],
        ['Text stage total',ms(t?.timings?.text)]]},
      {id:'spatial',name:'Spatial processing',status:seen(o)||seen(t)?'Completed':'Not run',rows:[
        ['Rule','Box centre in thirds of the width. Steps: the nearer of the height and ground-plane estimates.'],
        ['Phone tilt used',Number.isFinite(shot?.pitch)?`${Math.round(shot.pitch)}°`:NA],
        ['Spatial time',ms(o?.pipeline?.spatial_ms??t?.pipeline?.spatial_ms)],
        ...items.slice(0,5).map(i=>[i.label,`${i.box&&i.frameW?`centre ${((i.box[0]+i.box[2])/2/i.frameW).toFixed(2)}, `:''}${i.direction||NA}, ${i.steps?`about ${i.steps} steps`:'distance not available'}`])]},
      {id:'search',name:'Search interpretation',status:s.query?'Completed':'Not run',rows:[
        ['Requested',s.query||'No active search'],
        ['Understood as',s.query&&s.interp?.label||NA],
        ['Interpreted by',s.query&&s.interp?.how||NA],
        ['Match category',s.query&&s.match?s.match.type||'exact':s.query?'No match in view':NA],
        ['Matched',s.query&&s.match?s.match.label:NA]]},
      {id:'output',name:'Priority and voice output',
        status:!last?'Not run':last.outcome==='failed'?'Failed':OPEN.has(last.outcome)?'Running':last.outcome==='announced'?'Completed':'Suppressed',rows:[
        ['Announcement',last?.text||NA],['Priority',PRIORITY[last?.priority]||NA],['Outcome',last?.outcome||NA],
        ['Camera to speech',ms(last?.latency)],['Server total, objects',ms(o?.server)],['Server total, text',ms(t?.server)]]},
    ];
  }
  function render(el,list,events,doc){
    const node=(tag,text,cls)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
    const slug=value=>'state-'+value.toLowerCase().replace(/\W+/g,'-');
    const flow=[['Camera',['camera']],['Detection',['objects']],['OCR / Spatial',['text','spatial']],['Priority',['spatial']],['Voice output',['output']]];
    el.flow.replaceChildren(...flow.map(([name,ids])=>{
      const found=list.filter(s=>ids.includes(s.id)).map(s=>s.status);
      const state=found.find(x=>/^(Failed|Running|Suppressed)/.test(x))||(found.includes('Completed')?'Completed':found[0]);
      const li=node('li',undefined,slug(state));li.appendChild(node('b',name));li.appendChild(node('small',state));return li;}));
    el.stages.replaceChildren(...list.map((stage,i)=>{
      const card=node('section',undefined,'stage-card '+slug(stage.status)),head=node('h3'),dl=node('dl');
      head.appendChild(node('span',`${i+1}. ${stage.name}`));head.appendChild(node('small',stage.status));card.appendChild(head);
      for(const [key,value] of stage.rows){dl.appendChild(node('dt',key));dl.appendChild(node('dd',value));}
      card.appendChild(dl);return card;}));
    el.events.replaceChildren(...events.map(e=>node('li',`${e.outcome}: ${e.text}`)));
  }
  root.AssistiveDiagnostics={Trace,stages,render,NA};
  if(typeof module!=='undefined')module.exports=root.AssistiveDiagnostics;
})(typeof window!=='undefined'?window:globalThis);
