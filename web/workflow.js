/* Pure state and speech scheduling logic, shared with Node regression tests. */
(function (root) {
  class Workflow {
    constructor() { this.mode='WELCOME';this.query='';this.destination='';this.awaiting=null;this.generation=0; }
    transition(mode,query='') {
      if(!['WELCOME','MAIN_MENU','ENVIRONMENT','SEARCH','NAVIGATION','STOPPED'].includes(mode))throw new Error('Unknown assistance mode');
      this.mode=mode;this.query=mode==='SEARCH'?query:'';
      if(mode==='NAVIGATION'&&query)this.destination=query;
      this.awaiting=!query&&['SEARCH','NAVIGATION'].includes(mode)?mode:null;
      this.generation++;return mode;
    }
    command(raw) {
      // Curly apostrophes, trailing punctuation and polite fillers ("hey Nexora, please ...") never change the meaning.
      const text=raw.toLowerCase().replace(/[‘’]/g,"'").replace(/\s+/g,' ').trim().replace(/[.!?,\s]+$/,'')
        .replace(/^(?:(?:(?:hey |ok |okay )?nexora|please|can you|could you)[,.!]*\s+)+/,'').replace(/[,.]? please$/,'');
      // Fixed phrases are matched without punctuation (q); a target keeps its own ("MG Road, Bangalore", "room 2.5").
      const q=text.replace(/[.!?,]+/g,' ').replace(/\s+/g,' ').trim();
      if(!q)return null;
      // Stop ends scanning but keeps listening; only CLOSE (below) turns the microphone off.
      if(/^(stop|pause|stop scanning|stop scan|stop camera)$/.test(q))return ['STOPPED'];
      if(/^(back|go back|main menu|menu)$/.test(q))return ['MAIN_MENU'];
      // Cancel is its own intent: the app drops a search or a question without ending live monitoring.
      if(/^(cancel|cancel that|never mind|nevermind|forget it)$/.test(q))return ['CANCEL'];
      if(/^(repeat|say that again)$/.test(q))return ['REPEAT'];
      if(/^(start|start scanning|start scan|begin|begin scanning|let's start|resume scanning|scan)$/.test(q))return ['ENVIRONMENT'];
      if(/^(scan environment|describe environment|describe surroundings|describe my surroundings|describe the surroundings|what is around me|what's around me|whats around me|what is ahead|what's ahead|what is in front of me|what's in front of me|look around|environment scan|what can you see|what do you see|describe the scene)$/.test(q))return ['ENVIRONMENT_SCAN'];
      if(/^(distance and time|distance & time|how far is it|how far|travel time|route distance|estimated travel time)$/.test(q))return ['NAV_INFO'];
      if(/^(one|1|environment|environment summary|summary)$/.test(q))return ['ENVIRONMENT_SCAN'];
      if(/^(two|2|search|keyword search|find|find something|find a sign)$/.test(q))return ['SEARCH'];
      if(/^(three|3|navigation|navigate)$/.test(q))return ['NAVIGATION'];
      // Trailing qualifiers ("... nearby", "... located") are not part of the sign text being searched.
      const search=text.match(/^(?:find|locate|search for|look for|looking for|i'm looking for|im looking for|i am looking for|where is|where's|wheres|where are|where can i find|show me)\s+(.+?)(?:\s+(?:nearby|near me|near here|close by|around here|located))*$/);
      // "where are we" or "where is it" is a question, not a sign to search for.
      if(search){
        if(/^(it|we|you|i|me|they|this|that|here|there)$/.test(search[1]))return null;
        // "the nearest pharmacy" asks about the map around the user, not about what the camera can see.
        const near=search[1].match(/^(?:the\s+)?(?:nearest|closest)\s+(.+)$/);
        return near?['PLACE','nearest '+near[1]]:['SEARCH',search[1]];
      }
      const bare=text.match(/^(?:the\s+)?(?:nearest|closest)\s+(.+)$/);
      if(bare)return ['PLACE','nearest '+bare[1]];
      const nav=text.match(/^(?:go to|navigate to|take me to|directions to)\s+(.+)$/);
      if(nav)return ['NAVIGATION',nav[1]];
      for(const [pattern,intent] of [[/^(help|commands|what can you do)$/,'HELP'],[/^(mute|be quiet|silence)$/,'MUTE'],[/^(unmute|sound on)$/,'UNMUTE'],[/^(close app|goodbye|turn off|stop microphone|stop listening)$/,'CLOSE'],[/^(calibrate|calibration)$/,'CALIBRATE'],[/^hazards only$/,'HAZARDS'],[/^(guide me|start guidance|start directions|give me directions|walk me there|start walking directions)$/,'GUIDE'],[/^(stop guidance|stop directions|end guidance|cancel guidance|stop guiding)$/,'STOP_GUIDE'],[/^(open uber|book an uber|book uber|book a cab|book a ride|call a cab|get an uber)$/,'OPEN_UBER'],[/^(read|read text|read the text|read signs|read the signs|read this|read that|read it|what does it say|what does this say|what does the sign say)$/,'READ_TEXT'],[/^(settings|open settings|options)$/,'SETTINGS'],[/^(haptics off|vibration off|turn off vibration|turn vibration off|stop vibrating|disable haptics|disable vibration)$/,'HAPTICS_OFF'],[/^(haptics on|vibration on|turn on vibration|turn vibration on|enable haptics|enable vibration)$/,'HAPTICS_ON'],[/^(speak faster|talk faster|faster)$/,'FASTER'],[/^(speak slower|talk slower|slower|slow down)$/,'SLOWER'],[/^(open maps|open google maps|open map|open the map)$/,'OPEN_MAPS']])if(pattern.test(q))return [intent];
      const yes=/^(yes|yes please|yeah|yep|ok|okay|sure|go ahead|confirm|open|open it)$/.test(q),no=/^(no|nope|no thanks|not now|don't|do not)$/.test(q);
      // Google Maps opens only on an explicit yes. A reply that starts with yes or no counts ("yes open it",
      // "no thank you") unless the yes is taken back ("okay stop"); anything else said at that prompt is ignored.
      if(this.awaiting==='MAPS')return yes||/^(yes|yeah|yep|sure|ok|okay)\b(?!.*\b(no|not|don't|stop|cancel|wait)\b)/.test(q)?['OPEN_MAPS']:
        no||/^(no|nope)\b/.test(q)?['MAIN_MENU']:null;
      // A stray yes or no is never taken as a search target or a destination.
      if(yes||no)return null;
      // Bare words are accepted only directly after the app asked for a target.
      if(this.awaiting&&text.length<=200)return [this.awaiting,text];
      return null;
    }
  }
  root.AssistiveWorkflow={Workflow};
  if(typeof module!=='undefined')module.exports=root.AssistiveWorkflow;
})(typeof window!=='undefined'?window:globalThis);
