/* Theme bootstrap: resolves the Appearance preference before first paint, so a
   page never flashes the wrong theme. Loaded synchronously in every page's head;
   theme.js (loaded right after) takes over the matchMedia subscription and setter. */
(function(){try{var m=localStorage.getItem('mira-theme');var t=(m==='light'||m==='dark')?m:(window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches?'light':'dark');document.documentElement.setAttribute('data-theme',t);}catch(e){}})();
