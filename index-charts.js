// Index charts for NSE Market Tape
window.indexCharts = (()=>{
  'use strict';

  const $=id=>document.getElementById(id),root=$('indexPanel'),cards=$('ixCards');
  const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const slug=s=>s.toLowerCase().replaceAll('&','and').replace(/[^a-z0-9]/g,'');
  const readSaved=()=>{try{return JSON.parse(localStorage.getItem('nseChartView1')||'{}')||{}}catch{return {}}};
  const prefs=readSaved(),star=new Set(prefs.star||[]), frames=new Map(prefs.frames||[]),zoom=new Map(),wide=new Set();
  let avg=prefs.avg!==false,base=prefs.base||'D',group='All',onlyFast=false,limit=12,universe=[],filtered=[],history={},ticks={},meta=null,pending=false,needOpen=false;
  const save=()=>{try{localStorage.setItem('nseChartView1',JSON.stringify({star:[...star],frames:[...frames],base,avg}))}catch{}};
  const allTf=['15','30','60','D','W','M'],tfNames={'15':'15m','30':'30m','60':'1h',D:'Daily',W:'Weekly',M:'Monthly'};
  const fmt=n=>Number.isFinite(n)?n.toLocaleString('en-IN',{minimumFractionDigits:2,maximumFractionDigits:2}):'—';
  const sign=n=>!Number.isFinite(n)?'—':(n>0?'+':'')+n.toFixed(2)+'%';
  const tone=n=>n>0?'ixUp':n<0?'ixDn':'';
  const dateText=s=>new Date(s.slice(0,10)+'T00:00:00Z').toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'2-digit',timeZone:'UTC'})+(s.length>10?' · '+s.slice(11):'');
  const tfFor=x=>{const choice=frames.get(x.id)||base;return +choice && !x.fast?.length?'D':choice};
  const change=(a,n)=>a.length>n?100*(a.at(-1)[4]/a.at(-1-n)[4]-1):null;
  const button=(attr,v,name,pressed,title='')=>`<button type="button" class="ixBtn" data-${attr}="${esc(v)}" ${pressed==null?'':`aria-pressed="${pressed}"`} title="${esc(title||name)}">${esc(name)}</button>`;
  const tfButtons=(list,selected,attr)=>list.map(f=>button(attr,f,tfNames[f],selected===f)).join('');
  const first=['nifty50','niftybank','niftyauto','niftypharma','niftyit','niftyfinancialservices','niftymetal','niftyfmcg','niftyrealty','niftyenergy','niftypsubank','niftynext50','niftymidcap100','niftysmallcap100','nifty500','indiavix'];
  const shortlist=new Set('auto bank capitalgoods cement chemicals commercialandtransportservices commercialtransportservices construction consumerdurables consumerservices financialservices financialservices2550 financialservicesexbank finservice finservice2550 finserviceexbank fmcg healthcare healthcareindex hospitals housingfinance insurance it media metal nbfc oilandgas oilgas pharma power privatebank pvtbank psubank realty reitsandrealty retail telecommunications 500healthcare midsmallfinancialservices midsmallhealthcare midsmallitandtelecom energy commodities infra infrastructure indiadefence indiadefense indiaconsumption consumption servicessector indiatourism indiadigital indiamanufacturing indiarailwayspsu'.split(' '));
  function category(id){
    const k=id.replace(/^nifty/,'');
    if(shortlist.has(k))return 'Sectors';
    if(/^(50|next50|100|200|500|totalmarket|largemidcap250|microcap250|midcap(50|100|150|select)|smallcap(50|100|250)|midsmallcap400|500multicap502525|1000|next100|smallcap500|smeemerge|midsmallcap4005050|indiavix|midcapliquid15)$/.test(k))return 'Broad market';
    if(/bond|gsec|gilt|tbil|treasury|liquid|debt|government|overnight|maturity|duration|sdl|composite|fixedincome|50futures|50usd|1drate|targetmaturity|arbitrage|moneymarket|gold|silver|hybrid|bharat|bankingandpsu|shortterm|^nifty8|^nifty1d/i.test(k))return 'Other';
    if(/alpha|lowvol|momentum|equalweight|value|quality|growth|dividend|multifactor|shariah|inverse|lev|dynamic|enhanced|highbeta|minimumvariance|top10|top15|top20|top30|weight|exsector/.test(k))return 'Strategy';
    return 'Themes';
  }
  function collect(){
    const byId=new Map();
    for(const [name] of Object.entries(history[meta.latest]||{})){
      const id=slug(name),rank=first.indexOf(id);
      if(!id)continue;
      const aliases={nifty50:'nifty nse nifty50 nifty 50',niftybank:'bnf bank nifty banknifty niftybank',niftyfinancialservices:'fin nifty finnifty',niftymidcapselect:'midcpnifty midcap select',niftyit:'technology tech',niftypharma:'pharmaceuticals',indiavix:'volatility'};
      byId.set(id,{id,name,cat:category(id),rank:rank<0?999:rank,search:slug(name+' '+(aliases[id]||'')),daily:[],fast:ticks[id]||[]});
    }
    for(const d of Object.keys(history).sort())for(const [n,row] of Object.entries(history[d])){
      const x=byId.get(slug(n));if(!x||x.daily.at(-1)?.[0]===d)continue;
      x.daily.push([d,...row]);
    }
    universe=Array.from(byId.values());
    for(const x of universe)x.ret=Object.fromEntries([1,5,21,63,252].map(n=>[n,change(x.daily,n)]));
  }
  function aggregate(x,f){
    if(f==='D')return x.daily;
    if(f==='15')return x.fast;
    const out=[];let key, bucket,firstMinute,lastMinute,expected=0,count=0;
    function flush(){if(bucket&&(!+f||(count===expected && firstMinute+15*count===lastMinute+15)))out.push(bucket)}
    for(const b of (+f?x.fast:x.daily)){
      const s=b[0],minute=Number(s.slice(11,13))*60+Number(s.slice(14,16));
      const start=555+Math.floor((minute-555)/+f)*+f;
      const id=f==='W'?Math.floor((Date.parse(s+'T00:00:00Z')/86400000+3)/7):f==='M'?s.slice(0,7):s.slice(0,10)+':'+start;
      if(id!==key){flush();key=id;bucket=b.slice();firstMinute=minute;count=1;expected=(Math.min(start+Number(f),930)-start)/15;}
      else{count++;bucket[0]=s;bucket[4]=b[4];if(bucket[1]==null||b[1]==null)bucket[1]=bucket[2]=bucket[3]=null;else{bucket[2]=Math.max(bucket[2],b[2]);bucket[3]=Math.min(bucket[3],b[3]);}}
      lastMinute=minute;
    }
    flush();return out;
  }


  const chartData=new WeakMap();
  const sizes=new ResizeObserver(entries=>{for(const {target} of entries)if(target.isConnected)paint(target)});
  function average(a,n,ema){
    let total=0,prev;
    return a.map((r,i)=>{
      total+=r[4];if(i>=n)total-=a[i-n][4];
      if(i<n-1)return null;
      prev=ema&&prev!=null?prev+(r[4]-prev)*2/(n+1):total/n;
      return prev;
    });
  }
  function paint(c,hover=null){
    const obj=chartData.get(c);if(!obj||!c.clientWidth||!obj.a.length)return;
    const {a,ma,tf,card}=obj, W=c.clientWidth,H=c.clientHeight,ratio=Math.min(devicePixelRatio||1,2);
    if(c.width!==Math.round(W*ratio)||c.height!==Math.round(H*ratio)){c.width=Math.round(W*ratio);c.height=Math.round(H*ratio)}
    const ctx=c.getContext('2d');ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,W,H);
    const css=getComputedStyle(c),color=v=>css.getPropertyValue('--'+v).trim();
    const green=color('up'),red=color('down'),text=color('text-2'),border=color('border'),N=a.length;
    const right=W-(a.at(-1)[4]>99999?89:76),top=9,h=H-38,step=(right-8)/Math.max(5,N);
    const X=i=>right-5-(N-1-i+.5)*step;
    const prices=a.flatMap(b=>[b[2]??b[4],b[3]??b[4]]);
    for(const m of ma)for(const n of m.data)if(n!=null)prices.push(n);
    const min=Math.min(...prices),max=Math.max(...prices),span=Math.max(max-min,max*.001),Y=p=>top+8+(max-p)/span*(h-16);
    const line=(x1,y1,x2,y2,col,width=1)=>{ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.strokeStyle=col;ctx.lineWidth=width;ctx.stroke()};
    const trace=(series,col,bold)=>{ctx.beginPath();let started=false;series.forEach((v,j)=>{if(v==null){started=false;return}if(!started)ctx.moveTo(X(j),Y(v));else ctx.lineTo(X(j),Y(v));started=true});ctx.lineWidth=bold;ctx.strokeStyle=col;ctx.stroke()};
    ctx.font='11px system-ui, sans-serif';ctx.textBaseline='middle';ctx.textAlign='left';
    const last=a.at(-1)[4],ly=Y(last);
    for(let j=0;j<5;j++){
      const p=max-span*j/4,y=Y(p);line(4,y,right,y,border);ctx.fillStyle=text;
      if(Math.abs(y-ly)>16)ctx.fillText(fmt(p),right+5,y);
    }
    const lineOnly=a.some(b=>b[1]==null);
    const ticks=Math.min(N,Math.max(2,Math.floor(right/(+tf?97:78))));
    for(let j=0;j<ticks;j++){
      const i=Math.round(j*(N-1)/Math.max(1,ticks-1)),s=a[i][0];
      const label=+tf?dateText(s).slice(0,6)+' '+s.slice(11):dateText(s);
      ctx.fillStyle=text;ctx.textAlign='center';ctx.fillText(label,Math.max(37,Math.min(right-25,X(i))),H-13);
    }
    if(lineOnly)trace(a.map(b=>b[4]),color('gold'),1.9);
    else a.forEach((b,i)=>{
      const [,o,hi,lo,close]=b,col=close>=o?green:red,x=X(i),bw=Math.min(16,Math.max(.9,step*.72));
      line(x,Y(hi),x,Y(lo),col,1);ctx.fillStyle=col;ctx.fillRect(x-bw/2,Math.min(Y(o),Y(close)),bw,Math.max(1.2,Math.abs(Y(o)-Y(close))));
    });
    ma.forEach(m=>trace(m.data,m.col,1.4));
    const col=last>=(a.at(-2)?.[4]||last)?green:red;
    ctx.setLineDash([3,4]);line(4,ly,right,ly,col);ctx.setLineDash([]);ctx.fillStyle=col;ctx.fillRect(right,ly-9,W-right,18);
    ctx.textAlign='center';ctx.fillStyle='#08111c';ctx.font='bold 11px system-ui';ctx.fillText(fmt(last),right+(W-right)/2,ly);
    const idx=hover===null?N-1:Math.min(N-1,Math.max(0,Math.round((hover-X(0))/step)));
    if(hover!==null){ctx.setLineDash([3,3]);line(X(idx),top,X(idx),top+h,text);line(4,Y(a[idx][4]),right,Y(a[idx][4]),text);ctx.setLineDash([])}
    const [t,o,hi,lo,close]=a[idx];
    card.querySelector('.ixTape').textContent=dateText(t)+(o!=null?'   O '+fmt(o)+'   H '+fmt(hi)+'   L '+fmt(lo):'')+'   C '+fmt(close);
    card.querySelector('.ixLegend').innerHTML=ma.map(m=>'<span style="color:'+m.col+'">'+m.label+' '+fmt(m.data[idx])+'</span>').join('')+(lineOnly?'<span>Closing prices</span>':'');
  }
  function draw(card,x){
    const tf=tfFor(x),series=aggregate(x,tf),count=zoom.get(x.id)||({D:85,W:65,M:25}[tf]||75),a=series.slice(-count);
    const c=card.querySelector('canvas'),css=getComputedStyle(c);
    const ma=avg?[[10,true,'--ema'],[21,true,'--gold'],[50,false,'--down'],[200,false,'--sma200']].filter(([n])=>n<=series.length).map(([n,ema,col])=>({label:(ema?'EMA ':'SMA ')+n,col:css.getPropertyValue(col).trim(),data:average(series,n,ema).slice(-count)})):[];
    chartData.set(c,{a,ma,tf,card});sizes.observe(c);paint(c);
    c.onpointermove=e=>paint(c,e.clientX-c.getBoundingClientRect().left);
    c.onpointerleave=()=>paint(c);
    let pos=0;c.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();pos=Math.max(0,Math.min(c.clientWidth-76,(pos||c.clientWidth-76)+(e.key==='ArrowLeft'?-1:1)*(c.clientWidth-84)/a.length));paint(c,pos)}else if(e.key==='Escape')paint(c)};
  }


  function cardContent(x){
    const f=tfFor(x),a=aggregate(x,f),last=a.at(-1),price=last?.[4],ret=change(a,1),saved=star.has(x.id),expanded=wide.has(x.id);
    const caption=+f?' · delayed IST':f==='D'?' · close':' · through last close';
    const stats=[[1,'1D'],[5,'1W'],[21,'1M'],[63,'3M'],[252,'1Y']].map(([days,label])=>`<div>${label}<b class="${tone(x.ret[days])}">${sign(x.ret[days])}</b></div>`).join('');
    return `<div class="ixRow ixBetween"><div class="ixRow"><h3>${esc(x.name)}</h3>${button('action','fav',saved?'★':'☆',saved,'Save '+x.name)}</div>${button('action','expand',expanded?'Collapse':'Expand',expanded,'Toggle expanded chart')}</div>
      <div class="ixRow ixBetween"><div class="ixPrice">${fmt(price)} <span class="${tone(ret)}">${sign(ret)} · ${tfNames[f]}</span></div><span class="ixDim">${last?dateText(last[0])+caption:'No completed interval'}</span></div>
      <div class="ixRow ixBetween ixBar"><div class="ixRow" role="group" aria-label="${esc(x.name)} timeframe">${tfButtons(allTf.filter(v=>!+v||x.fast.length),f,'tf')}</div>
        <div class="ixRow">${button('action','out','−',null,'Show more candles')}${button('action','in','+',null,'Show fewer candles')}</div></div>
      <div class="ixTape"></div><canvas tabindex="0" class="ixCanvas" aria-label="${esc(x.name)} ${tfNames[f]} price chart. Arrow keys for prices."></canvas>
      <div class="ixLegend"></div><div class="ixStats ixDim">${stats}</div>`;
  }
  function cardView(card,x){
    const old=card.querySelector('canvas');if(old)sizes.unobserve(old);
    card.className='fund-card ixCard'+(wide.has(x.id)?' wide':'');card.dataset.id=x.id;
    card.innerHTML=cardContent(x);draw(card,x);
  }
  function appendCards(start){
    for(const x of filtered.slice(start,limit)){
      const card=document.createElement('article');cards.append(card);cardView(card,x);
    }
    $('ixMore').hidden=filtered.length<=limit;
    $('ixMore').textContent='Show more · '+Math.min(limit,filtered.length)+' of '+filtered.length;
  }
  function topControls(){
    $('ixAverages').setAttribute('aria-pressed',avg);
    $('ixFast').setAttribute('aria-pressed',onlyFast);
    $('ixAllTf').innerHTML=tfButtons(allTf,frames.size?'':base,'global');
    $('ixTotal').textContent=universe.length+' indices';
    $('ixSummary').textContent=filtered.length+' matches · '+universe.filter(x=>x.fast.length).length+' indices with intraday data. '+(frames.size?'Each chart remembers its own timeframe. ':'')+(+base?'Indices without intraday data show daily charts. ':'')+'Hover for prices. Use + or − to zoom.';
  }
  function render(reset=true){
    if(!universe.length)return;
    if(reset)limit=12;
    const q=slug($('ixSearch').value.trim()),order=$('ixSort').value;
    const pool=universe.filter(x=>(!onlyFast||x.fast.length)&&x.search.includes(q));
    const belongs=(x,k)=>k==='All'||(k==='Saved'?star.has(x.id):x.cat===k);
    $('ixGroups').innerHTML=['All','Sectors','Broad market','Themes','Strategy','Other','Saved'].map(k=>button('group',k,(k==='Saved'?'★ ':'')+k+' · '+pool.filter(x=>belongs(x,k)).length,group===k)).join('');
    filtered=pool.filter(x=>belongs(x,group));
    filtered.sort((a,b)=>{
      if(order==='priority'&&a.rank!==b.rank)return a.rank-b.rank;
      if(Number(order)){
        const n=Math.abs(+order),u=a.ret[n],v=b.ret[n];
        if((u==null)!==(v==null))return u==null?1:-1;
        if(u!==v)return (v-u)*Math.sign(+order);
      }
      return a.name.localeCompare(b.name,'en',{numeric:true});
    });
    topControls();sizes.disconnect();cards.replaceChildren();
    if(!filtered.length)cards.innerHTML='<div class="fund-card ixDim">'+(group==='Saved'&&!star.size?'Select ☆ beside an index to save its chart.':'No matches. Try All or clear the search.')+'</div>';
    appendCards(0);
  }
  root.addEventListener('click',e=>{
    const b=e.target.closest('button');if(!b)return;
    if(b.dataset.group){group=b.dataset.group;render();return}
    if(b.id==='ixMore'){const old=limit;limit+=12;appendCards(old);return}
    if(b.id==='ixFast'){onlyFast=!onlyFast;render();return}
    if(b.id==='ixAverages'){avg=!avg;save();render(false);return}
    if(b.dataset.global){base=b.dataset.global;frames.clear();zoom.clear();save();render(false);return}
    const card=b.closest('article');if(!card)return;
    const id=card.dataset.id,x=universe.find(a=>a.id===id),action=b.dataset.action;
    if(b.dataset.tf){
      if(base===b.dataset.tf)frames.delete(id);else frames.set(id,b.dataset.tf);
      zoom.delete(id);save();topControls();
    }
    if(action==='fav'){
      if(star.has(id))star.delete(id);else star.add(id);
      save();render(false);return;
    }
    if(action==='expand'){if(wide.has(id))wide.delete(id);else wide.add(id)}
    if(action==='in'||action==='out'){
      const n=chartData.get(card.querySelector('canvas')).a.length;
      zoom.set(id,Math.min(540,Math.max(8,Math.round(n*(action==='in' ? .68 : 1.5)))));
    }
    cardView(card,x);
    if(action==='expand')card.scrollIntoView({block:'nearest'});
  });
  $('ixSearch').oninput=()=>render();$('ixSort').onchange=()=>render();
  new MutationObserver(()=>{if(!root.classList.contains('hidden'))cards.querySelectorAll('canvas').forEach(c=>paint(c))}).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});


  const get=async path=>{const res=await fetch('./'+path,{cache:'no-store',signal:AbortSignal.timeout(40000)});if(!res.ok)throw Error('Missing chart feed');return res.json()};
  async function load(open=false){
    if(pending){if(open)needOpen=true;return}
    pending=true;
    try{
      const next=await get('index-status.json?t='+Date.now());
      $('m-idx').textContent=next.count;
      if(root.classList.contains('hidden'))return;
      if(!meta||next.days!==meta.days||next.latest!==meta.latest||JSON.stringify(next.fast)!==JSON.stringify(meta.fast)){
        const rev=encodeURIComponent(next.latest+'-'+next.days);
        const latestFast=Object.values(next.fast||{}).sort().at(-1)||'';
        const [days,quick]=await Promise.all([!meta||meta.latest!==next.latest||meta.days!==next.days?get('index-history.json?v='+rev):history,
          get('index-intraday.json?v='+encodeURIComponent(latestFast)).catch(()=>null)]);
        if(!days[next.latest]||Object.keys(days[next.latest]).length<20)throw Error('Updating');
        history=days;ticks=quick||ticks;meta=quick?next:{...next,fast:{}};
        collect();render(false);
      }
      const newest=Object.values(ticks).map(s=>s.at(-1)?.[0]).filter(Boolean).sort().at(-1);
      $('ixTime').textContent='NSE close · '+dateText(meta.latest)+(newest?'   /   Latest intraday bar · '+dateText(newest)+' IST':'');
    }catch(e){$('ixTime').textContent=meta?'Refresh unavailable · Last NSE close '+dateText(meta.latest):'Chart data unavailable · Retrying automatically';}
    finally{pending=false;if(needOpen){needOpen=false;load()}}
  }
  setInterval(()=>{if(!document.hidden&&!root.classList.contains('hidden'))load()},60000);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden&&!root.classList.contains('hidden'))load()});
  return {open:()=>load(true),init:()=>load()};

})();
