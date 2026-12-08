(function(){
 const switcher=document.getElementById('langSwitch');
 const nav=document.getElementById('mainNav');
 const menu=document.getElementById('menuToggle');
 let lang=localStorage.getItem('researcher-site-lang')||'zh';
 function applyLanguage(){
   document.documentElement.lang=lang==='zh'?'zh-CN':'en';
   document.querySelectorAll('[data-i18n]').forEach(el=>{
     const key=el.getAttribute('data-i18n');
     const value=window.SITE_TRANSLATIONS[lang]&&window.SITE_TRANSLATIONS[lang][key];
     if(value) el.textContent=value;
   });
   switcher.textContent=lang==='zh'?'EN':'中文';
 }
 switcher.addEventListener('click',()=>{lang=lang==='zh'?'en':'zh';localStorage.setItem('researcher-site-lang',lang);applyLanguage();});
 menu.addEventListener('click',()=>{const opened=nav.classList.toggle('open');menu.setAttribute('aria-expanded',String(opened));});
 nav.querySelectorAll('a').forEach(a=>a.addEventListener('click',()=>{nav.classList.remove('open');menu.setAttribute('aria-expanded','false');}));
 document.getElementById('year').textContent=new Date().getFullYear();
 applyLanguage();
})();