// IPO Setup • daily and intraday feeds are independent of the regular scan.
window.ipoScreen = (() => {
  'use strict';
  const $ = id => document.getElementById(id), panel=$('ipoPanel');
  const enc = value => String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const cash = n => n>0?'₹'+n.toLocaleString('en-IN',{maximumFractionDigits:3}):'—';
  const times = n => Number.isFinite(n)?n.toFixed(2).replace(/0$/,'')+'×':'—';
  const pct = n => (n>0?'+':'')+n.toFixed(2)+'%';
  const shortDate = s => new Date(s.slice(0,10)+'T00:00:00Z').toLocaleDateString('en-GB',{timeZone:'UTC',day:'numeric',month:'short',year:'2-digit'});
  const stamp = s => shortDate(s)+(s.length>10?' · '+s.slice(11,16):'');
  const dayNum = d => Date.parse(d.slice(0,10)+'T00:00:00Z')/86400000;
  const today = () => new Date(Date.now()+19800000).toISOString().slice(0,10);
  const frames = {'15':'15m','30':'30m','60':'1h',D:'Daily',W:'Weekly'};
  const labels = {break:'Breakout',test:'Retest',ready:'Near breakout',coil:'Tight range',bounce:'10 EMA bounce',none:'No setup',wait:'Building history',missing:'No candles',stale:'Older data'};
  const active = ['break','test','ready','coil','bounce'];
  let payload, loading=false, shown=12, results=[], lastCheck=0, status, tf='auto', mode='all';
  const maxH = a=>Math.max(...a.map(b=>b[2])), minL=a=>Math.min(...a.map(b=>b[3]));
  function bars(r,f){
    if(f==='D')return r.daily||[];
    if(f==='15')return r.intra||[];
    const weekly=f==='W', groups=new Map();
    for(const b of (weekly?r.daily:r.intra)||[]){
      const s=b[0], minute=60*Number(s.slice(11,13))+Number(s.slice(14,16));
      const start=weekly?0:555+Math.floor((minute-555)/+f)*+f;
      const key=weekly?Math.floor((dayNum(s)+3)/7):s.slice(0,10)+':'+start;
      let g=groups.get(key);
      if(!g){g={start,first:minute,end:minute,bar:b.slice(),n:1};groups.set(key,g);continue;}
      const v=g.bar;v[0]=s;v[2]=Math.max(v[2],b[2]);v[3]=Math.min(v[3],b[3]);v[4]=b[4];v[5]+=b[5];g.end=minute;g.n++;
    }
    const day=dayNum(payload.asof), week=Math.floor((day+3)/7);
    return Array.from(groups.entries()).filter(([k,g])=>weekly ? k<week || dayNum(g.bar[0])%7===1 :
      g.end+15===Math.min(930,g.start+Number(f)) && g.n*15===g.end+15-g.start && (g.first===g.start || (g.first===600 && g.bar[0].slice(0,10)===r.date)))
      .map(([,g])=>g.bar);
  }
  function classify(a,f){
    if(!a.length)return {key:'missing',detail:'No completed bars available on this timeframe'};
    if(a.length<4)return {key:'wait',detail:a.length+' of 4 bars · Try a shorter timeframe'};
    const last=a.at(-1), c=last[4], intraday=!!Number(f), weekly=f==='W';
    const depth=weekly?22:intraday?6:14, tight=weekly?9:intraday?2.5:5, near=weekly?3:intraday?1:2;
    const setup=(key,level,detail)=>({key,level,detail});
    const range=x=>100*(maxH(x)/minL(x)-1);
    const base=a.slice(-21,-1), pivot=maxH(base), gap=100*(pivot-c)/pivot;
    const vol=last[5]/(base.reduce((s,b)=>s+b[5],0)/base.length);
    if(c>pivot && range(base)>0 && range(base)<=depth)
      return setup('break',pivot,'Closed above '+base.length+'-bar high · '+vol.toFixed(1)+'× avg volume');
    for(let lag=1;lag<=Math.min(5,a.length-4);lag++){
      const prior=a.slice(-21-lag,-1-lag), level=maxH(prior);
      if(range(prior)>0 && range(prior)<=depth && a.at(-1-lag)[4]>level && last[3]<=level*(1+near/200) && last[3]>=level*(1-near/100) && c>=level && a.slice(-lag).every(b=>b[4]>=level))
        return setup('test',level,'Held the breakout level from '+lag+' bar'+(lag===1?'':'s')+' ago');
    }
    const box=a.slice(-5), width=range(box);
    if(gap>=0 && gap<=near && range(base)>0 && range(base)<=depth && c>minL(base)+(pivot-minL(base))*.6 && c>=base.at(-1)[4])
      return setup('ready',pivot,gap.toFixed(2)+'% below '+base.length+'-bar high');
    if(width>0 && width<=tight && c>=minL(box)+(maxH(box)-minL(box))*.5)
      return setup('coil',maxH(box),box.length+'-bar range · '+width.toFixed(2)+'%');
    if(a.length>=13){
      let ema=a[0][4];const values=a.map(b=>ema+=(b[4]-ema)*2/11);
      if(ema>values.at(-4) && last[3]<=ema*1.005 && last[3]>=ema*.97 && c>ema && c>last[1] && a.at(-2)[4]>=values.at(-2))
        return setup('bounce',ema,'Tested a rising 10 EMA and closed above it');
    }
    return {key:'none',detail:'No matching pattern on this timeframe'};
  }

  function chart(a,signal){
    if(!a.length)return '<div class="ipBlank">Price history unavailable for this interval</div>';
    const data=a.slice(-70), w=612,h=180,step=536/Math.max(data.length,12),x=i=>539-step*(data.length-i-.5);
    const top=maxH(data),bottom=minL(data),span=Math.max(top-bottom,top*.006),peak=Math.max(...data.map(b=>b[5]),1);
    const y=v=>10+(top-v)*126/span;
    let svg='<svg role="img" aria-label="Price and volume. '+data.length+' candles" viewBox="0 0 612 204">';
    for(let i=0;i<=3;i++){
      const v=top-span*i/3;
      svg+='<path d="M4 '+y(v)+' H540" stroke="var(--border)"/><text x="548" y="'+(y(v)+4)+'">'+v.toFixed(v>1000?1:2)+'</text>';
    }
    data.forEach(([t,o,hi,lo,c,v],i)=>{
      const col=c>=o?'var(--up)':'var(--down)',a=x(i),bw=Math.min(step*.68,13),height=32*v/peak;
      svg+='<g fill="'+col+'"><title>'+stamp(t)+' · O '+o+'  H '+hi+'  L '+lo+'  C '+c+' · Vol '+v.toLocaleString('en-IN')+'</title>'+
        '<path stroke="'+col+'" d="M'+a+' '+y(hi)+'V'+y(lo)+'"/><rect x="'+(a-bw/2)+'" y="'+Math.min(y(o),y(c))+'" width="'+bw+'" height="'+Math.max(1.5,Math.abs(y(o)-y(c)))+'"/>'+
        '<rect opacity=".45" x="'+(a-bw/2)+'" y="'+(h-height)+'" width="'+bw+'" height="'+height+'"/></g>';
    });
    if(signal.level)svg+='<path stroke="var(--gold)" stroke-dasharray="5 4" d="M4 '+y(signal.level)+'H540"/>';
    svg+='<text x="5" y="199">'+stamp(data[0][0])+'</text><text text-anchor="end" x="539" y="199">'+stamp(data.at(-1)[0])+'</text></svg>';
    return svg;
  }
  function card(x){
    const {r,a,f,signal:s,gain,age}=x, last=a.at(-1), up=gain>0, down=gain<0;
    const badge=gain==null?'Unavailable':up?'Premium':down?'Discount':'At par';
    const note=s.level?(s.key==='bounce'?'EMA ':'Pivot ')+cash(s.level):'';
    const chartUrl='https://www.tradingview.com/chart/?symbol='+encodeURIComponent('NSE:'+r.symbol)+'&interval='+({D:'1D',W:'1W'}[f]||f);
    return '<article class="fund-card ipCard"><div class="ipHead"><div><a target="_blank" rel="noopener noreferrer" href="'+chartUrl+'">'+enc(r.symbol)+' ↗</a> '+
      '<span class="ipDim">'+enc(r.board)+' · '+age+'d</span><div class="ipCompany">'+enc(r.name)+'</div></div><div class="ipRight"><b>'+cash(last?.[4])+'</b><div class="ipDim">'+frames[f]+' · '+(last?stamp(last[0]):'—')+'</div></div></div>'+
      '<div class="ipHead ipSignal"><strong class="'+(active.includes(s.key)?s.key==='break'?'ipUp':'ipGold':'ipDim')+'">'+labels[s.key]+'</strong><b class="ipGold">'+note+'</b></div>'+
      '<div class="ipExplanation">'+enc(s.detail||'')+'</div>'+chart(a,s)+
      '<div class="ipFacts"><div>QIB<b>'+(r.fixed && r.qib==null?'N/A · Fixed price':times(r.qib))+'</b></div><div>Overall<b>'+times(r.total)+'</b></div><div>Issue → open<b>'+cash(r.issue)+' → '+cash(r.opening)+'</b></div><div>'+badge+'<b class="'+(up?'ipUp':down?'ipDown':'')+'">'+(gain==null?'—':pct(gain))+'</b></div></div>'+
      '<div class="ipFoot">Listed '+shortDate(r.date)+' · '+(age===0?'Listing day':age+' days ago')+' · '+(last?'Bar '+stamp(last[0])+' IST':'Awaiting data')+'</div></article>';
  }
  function renderCards(){
    const n=Math.min(shown,results.length);
    $('ipoGrid').innerHTML=results.slice(0,n).map(card).join('')||'<div class="fund-card">No IPOs match these filters.</div>';
    if(window.setupIntervals) $('ipoGrid').querySelectorAll('.ipCard').forEach((card,i)=>{
      const {r,f,signal}=results[i];
      window.setupIntervals(card.querySelector('svg,.ipBlank'),null,r.symbol,r.daily||[],f,'IPO',signal.level);
    });
    $('ipoMore').hidden=shown>=results.length;
    $('ipoMore').textContent='Show more · '+n+' of '+results.length;
    $('ipoClear').hidden=!($('ipoQuery').value || mode!=='all'||$('ipoAge').value||$('ipoBoard').value||$('ipoListing').value||$('ipoKind').value);
  }

  function render(reset=true){
    if(!payload)return;
    if(reset)shown=12;
    const now=today(), min=(+now.slice(0,4)-2)+now.slice(4);
    const universe=payload.rows.filter(r=>r.date>=min && r.date<=now);
    const newest={};
    const pool=universe.map(r=>{
      const age=dayNum(now)-dayNum(r.date), gain=r.opening>0&&r.issue>0?(r.opening/r.issue-1)*100:null;
      const f=tf==='auto'?(r.intra?.length && (age<=14||!(r.daily?.length>=4))?'15':'D'):tf;
      const a=bars(r,f), end=a.at(-1)?.[0];
      if(end && (!newest[f]||end>newest[f]))newest[f]=end;
      return {r,f,a,age,gain,end};
    });
    const query=$('ipoQuery').value.trim().toUpperCase(),board=$('ipoBoard').value,
      days=$('ipoAge').value, kind=$('ipoKind').value, listing=$('ipoListing').value;
    const filtered=pool.filter(({r,gain,age})=>(!window.mtfPass||window.mtfPass(r.symbol))&&(!query||(r.name+' '+r.symbol).toUpperCase().includes(query))&&
      (!board||r.board===board)&&(!days||age<=+days)&&(!listing||(listing==='up'?gain>0:listing==='down'?gain<0:gain===0)));
    for(const x of filtered){
      const {f,end,a}=x;
      x.signal=end && (end.slice(0,10)<newest[f].slice(0,10) || (+f && Date.parse(newest[f].replace(' ','T')+'+05:30')-Date.parse(end.replace(' ','T')+'+05:30')>+f*60000)) ?
        {key:'stale',detail:'Last available bar · '+stamp(end)}:classify(a,f);
    }
    const matches=filtered.filter(x=>active.includes(x.signal.key));
    const counts={all:filtered.length,active:matches.length,none:filtered.filter(x=>x.signal.key==='none').length};
    counts.other=counts.all-counts.active-counts.none;
    $('ipoStatuses').innerHTML=Object.entries({all:'All IPOs',active:'Setups',none:'No setup',other:'Waiting / older'}).map(([value,title])=>
      '<button type="button" class="seg-btn '+(mode===value?'active':'')+'" data-status="'+value+'" aria-pressed="'+(mode===value)+'">'+title+' · '+counts[value]+'</button>').join('');
    results=filtered.filter(x=>{
      const key=x.signal.key, group=active.includes(key)?'active':key==='none'?'none':'other';
      return (mode==='all'||mode===group)&&(!kind||key===kind);
    });
    const sort=$('ipoSort').value;
    const val=x=>sort==='gain'?x.gain:x.r[sort];
    results.sort((a,b)=>(sort==='new'?0:sort==='setup'?Number(active.includes(b.signal.key))-Number(active.includes(a.signal.key)):(val(b)??-1000)-(val(a)??-1000))||a.age-b.age||a.r.symbol.localeCompare(b.r.symbol));
    $('ipoSummary').textContent=results.length+' shown of '+universe.length+' NSE IPOs · '+filtered.filter(x=>x.r.qib!=null).length+' of '+filtered.length+' with QIB data'+(filtered.some(x=>x.r.fixed && x.r.qib==null)?' · '+filtered.filter(x=>x.r.fixed && x.r.qib==null).length+' fixed price without separate QIB data':'');
    $('ipoFrames').querySelectorAll('button').forEach(b=>{b.classList.toggle('active',b.dataset.tf===tf);b.setAttribute('aria-pressed',b.dataset.tf===tf)});
    $('ipoFrameNote').textContent=(tf==='auto'?'Auto uses 15m for the first 14 days or fewer than 4 daily bars when available, then daily. ':frames[tf]+' candles. ')+
      'Completed bars only · Times in IST.';
    $('m-ipo').textContent=universe.length;
    renderCards();
  }
  async function refresh(force=false){
    if(loading || (!force && Date.now()-lastCheck<50000))return;
    loading=true;lastCheck=Date.now();
    const read=async path=>{const res=await fetch(path,{cache:'no-store',signal:AbortSignal.timeout(30000)});if(!res.ok)throw Error();return res.json()};
    try{
      status=await read('./ipo-status.json?check='+Date.now());$('m-ipo').textContent=status.count;
      if(!panel.classList.contains('hidden')){
        if(!payload || status.asof!==payload.asof){
          const data=await read('./ipo-data.json?v='+encodeURIComponent(status.asof));
          if(!Array.isArray(data.rows)||data.asof!==status.asof)throw Error();
          payload=data;render(false);
        }else if(force)render(false);
        $('ipoUpdate').textContent='IPO scan · '+stamp(payload.asof)+' IST · 15 min delay or more · Checked every minute';
      }
    }catch(e){$('ipoUpdate').textContent=payload?'Refresh unavailable · showing '+stamp(payload.asof)+' IST':'Waiting for IPO data · retrying automatically';}
    finally{loading=false;if(!panel.classList.contains('hidden')&&!payload&&status && !force)setTimeout(()=>refresh(true),300);}
  }
  // Only the IPO feed's timestamp applies in this view.
  const visibility = () => {
    const open = !panel.classList.contains('hidden');
    $('meta').classList.toggle('hidden',open);
    if(typeof freshness!=='undefined')freshness.classList.toggle('hidden',open);
    if(typeof refreshLine!=='undefined')refreshLine.classList.toggle('hidden',open);
  };
  new MutationObserver(visibility).observe(panel,{attributes:true,attributeFilter:['class']});
  $('ipoFrames').onclick=e=>{const v=e.target.closest('[data-tf]')?.dataset.tf;if(v){tf=v;render()}};
  $('ipoStatuses').onclick=e=>{const v=e.target.closest('[data-status]')?.dataset.status;if(v){mode=v;$('ipoKind').value='';render()}};
  $('ipoQuery').oninput=()=>render();
  for(const id of ['ipoBoard','ipoListing','ipoAge','ipoSort','ipoKind'])$(id).onchange=()=>{if(id==='ipoKind')mode='all';render()};
  $('ipoClear').onclick=()=>{for(const id of ['ipoQuery','ipoBoard','ipoAge','ipoKind','ipoListing'])$(id).value='';mode='all';render()};
  $('ipoMore').onclick=()=>{shown+=12;renderCards()};
  setInterval(()=>{if(!document.hidden&&!panel.classList.contains('hidden'))refresh()},60000);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden&&!panel.classList.contains('hidden'))refresh()});
  return {mtfRefresh:()=>{if(payload)render()},open:()=>refresh(true),init:()=>refresh()};
})();
