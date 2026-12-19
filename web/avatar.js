/* Optional idle loop for the welcome avatar. The portrait itself is an <img> in the page, and behind it
   the CSS orb is the fallback, so nothing here is required.
   nexora-avatar-idle.webm  a silent loop of the same portrait; when present it replaces the still. */
(function(){
  if(typeof document==='undefined'||!document.querySelector)return;
  const still=document.querySelector('.avatar:not(.mini) img.art');
  // Decoration that costs battery and bandwidth: skipped for reduced motion and data saving,
  // never started with sound, and paused whenever the page is hidden.
  if(!still||matchMedia('(prefers-reduced-motion: reduce)').matches||navigator.connection?.saveData)return;
  const video=Object.assign(document.createElement('video'),{muted:true,loop:true,playsInline:true,preload:'metadata',className:'art'});
  video.setAttribute('aria-hidden','true');
  video.addEventListener('canplay',()=>{still.replaceWith(video);video.play().catch(()=>{});},{once:true});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)video.pause();else if(video.isConnected)video.play().catch(()=>{});});
  video.src='/nexora-avatar-idle.webm?v=1';
})();
