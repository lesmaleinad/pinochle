import {setupTheme} from "./cards.js";
if(typeof document!=="undefined")setupTheme();

const $ = id => document.getElementById(id);
const num = x => x.toLocaleString("en-US");
const colors = Array.from({length:6},(_,i)=>`var(--series-${i})`);
const dash = ["none","9 6","3 5","12 4 3 4","6 3","2 3 8 3"];
const liveStates = ["Starting","Training","Evaluating"];
const windowSize=5;
const paceIntervals=12;

export function compact(n){
  for(const [scale,suffix] of [[1e9,"B"],[1e6,"M"],[1e3,"k"]]){
    // Two-million-game evaluations must still have distinct labels past 1B.
    if(n>=scale)return +(n/scale).toFixed(scale===1e9?3:2)+suffix;
  }
  return String(Math.round(n));
}
const localClock=new Intl.DateTimeFormat(undefined,{
  hour:"numeric",minute:"2-digit",timeZoneName:"short"
});
export function runState(config,status,age){
  // A trial's final 16k-pair evaluation can take several minutes per model.
  const expiry=config.plan?.history_trial&&status.state==="Evaluating"?600:120;
  return age>expiry&&liveStates.includes(status.state)?"No updates":status.state;
}
// Use completed games per wall second, including time spent evaluating.
// Seed new tabs from a checkpoint until five minutes of polls are available.
export function recentSpeed(samples,status,evals,now,since){
  const age=Number.isFinite(now-status.now)?Math.max(0,now-status.now):0;
  const seconds=status.seconds+age;
  const matches=status.matches;
  if(!Number.isFinite(seconds)||!Number.isFinite(matches))return null;
  const last=samples.at(-1);
  if(last&&(last.seconds>seconds||last.matches>matches||seconds-last.seconds>300))samples.length=0;
  if(!samples.length){
    // A stop checkpoint predates the restart. Only seed from later work.
    const leg=evals.slice(evals.findLastIndex(p=>p.panel==="Fresh"||p.matches<=since)+1);
    const seed=leg.findLast(p=>p.seconds<=seconds-300)??leg[0];
    if(seed&&seed.seconds<seconds)samples.push({seconds:seed.seconds,matches:seed.matches});
  }
  if(samples.at(-1)?.seconds!==seconds)samples.push({seconds,matches});
  while(samples.length>1&&samples[1].seconds<=seconds-300)samples.shift();
  const elapsed=seconds-samples[0].seconds;
  return elapsed>=30?{rate:(matches-samples[0].matches)/elapsed,elapsed}:null;
}

export function pace(status,evals,target,live=null,soloAt=null){
  if(!liveStates.includes(status.state)||!(status.matches>0&&status.matches<target))return null;
  // Compare two post-evaluation timestamps. A partial interval contains
  // training but still owes its evaluation, which biases projected throughput.
  const recent=evals.slice(-paceIntervals-1);
  const leg=recent.slice(recent.findLastIndex(p=>p.panel==="Fresh")+1);
  // Never extrapolate a one-off restart delay over the remaining run.
  if(leg.length<2&&!(leg.length&&live?.rate>0&&live.elapsed>=120))return null;
  const start=leg[0],end=leg.length>1?leg.at(-1):status;
  const games=end.matches-start.matches;
  const seconds=leg.length>1?end.seconds-start.seconds:games/live.rate;
  if(!(games>0&&seconds>0))return null;
  const rate=live?.rate??games/seconds;
  let remaining=(target-status.matches)*seconds/games;
  // Once Pure freezes, Pop no longer waits for the other branch's batches
  // or evaluations. Its own active and evaluation clocks are cumulative.
  const soloSeconds=end.active-start.active+end.evaluation_seconds-start.evaluation_seconds;
  if(soloAt&&soloAt<target&&soloSeconds>0&&soloSeconds<seconds){
    remaining-=Math.min(target-status.matches,target-soloAt)*(seconds-soloSeconds)/games;
  }
  const timed=Number.isFinite(status.now);
  const nowMinute=Math.floor(status.now/60);
  const finishMinute=Math.max(nowMinute+1,Math.round((status.now+remaining)/60));
  const mins=timed?finishMinute-nowMinute:Math.ceil(remaining/60);
  const duration=mins>=60?Math.floor(mins/60)+"h "+mins%60+"m":mins+"m";
  const clock=timed?localClock.format(finishMinute*60000):"";
  return {rate,eta:clock?duration+" ("+clock+")":duration};
}
export function nextEval({config:{plan},status,evals,target,live}){
  const {state,matches}=status, {every,tables,checks=[]}=plan;
  if(!liveStates.includes(state)||!tables||!Number.isFinite(matches))return "";
  const last=evals.at(-1);
  // A restart can publish an off-schedule checkpoint. Cadence stays batch-aligned.
  const interval=every*tables;
  const due=matches===target||matches%interval===0||checks.includes(matches/tables);
  if((state==="Evaluating"||due)&&last?.matches!==matches)return "Evaluating "+compact(matches);
  if(!(matches<target))return "";
  const next=Math.min(target,interval>0?(Math.floor(matches/interval)+1)*interval:Infinity,
    ...checks.map(step=>step*tables).filter(n=>n>matches));
  const label="Next eval "+compact(next);
  const prev=evals.at(-2);
  const rate=live?.rate??(last?.matches-prev?.matches)/(last?.seconds-prev?.seconds);
  if(!(rate>0&&Number.isFinite(rate)))return label;
  // Include time for the results to publish. The final panel uses more deals.
  const cost=last?.evaluation_seconds-prev?.evaluation_seconds;
  const scale=next===target&&plan.final_groups&&last?.groups?plan.final_groups/last.groups:1;
  const seconds=(next-matches)/rate+(cost>0?cost*scale:0);
  const rounded=Math.max(5,Math.round(seconds/5)*5);
  const mins=Math.floor(rounded/60),secs=rounded%60;
  return label+" in "+(mins?mins+"m "+String(secs).padStart(2,"0"):secs)+"s";
}

export function trailing(values){
  const recent=[];
  return values.map(value=>{
    if(!Number.isFinite(value)){
      recent.length=0;
      return null;
    }
    recent.push(value);
    if(recent.length>windowSize)recent.shift();
    return recent.reduce((a,b)=>a+b,0)/recent.length;
  });
}

export function currentGroup(summary,trial=null){
  const tracked=summary.filter(r=>r.plan?.match_cap && (trial?
    r.plan.history_trial && r.plan.variants.some(v=>v.name===trial):r.plan.dashboard===true));
  const start=Math.max(...tracked.map(r=>r.start));
  let group=tracked.filter(r=>r.start===start);
  if(trial&&group.some(r=>r.plan.freeze)){
    const promoted=group.some(r=>r.plan.dashboard);
    group=group.filter(r=>r.plan.freeze&&!!r.plan.dashboard===promoted);
  }
  const order=group[0]?.plan.variants?.map(v=>v.name)??[];
  return group.sort((a,b)=>a.parameters-b.parameters||order.indexOf(a.name)-order.indexOf(b.name));
}
export function liveTrial(summary,now){
  const active=summary.filter(r=>r.plan?.history_trial&&!r.plan.dashboard&&r.plan.match_cap&&
    liveStates.includes(runState(r,r,now-r.seen)));
  const newest=active.sort((a,b)=>b.start-a.start)[0];
  if(!newest)return null;
  const group=currentGroup(summary,newest.name);
  return group.length===newest.plan.variants.length&&group.includes(newest)?group[0].name:null;
}
export function trainingTarget(config,summary){
  const {plan,name}=config;
  if(plan.freeze?.[name])return plan.freeze[name]*plan.tables;
  if(name==="Echo"){
    const pop=summary.find(r=>r.name==="Population"&&r.plan?.freeze);
    if(pop&&!pop.plan.dashboard&&pop.plan.seed===plan.seed)
      return (plan.batches-pop.plan.batches+pop.plan.freeze.Pure)*plan.tables;
  }
  return plan.batches*plan.tables;
}

export function timingWindow(config,summary){
  const {plan,name}=config;
  const pop=summary.find(r=>r.name==="Population"&&r.plan?.freeze)?.plan;
  if(!pop||pop.seed!==plan.seed||!["Echo","Pure","Population"].includes(name))return {};
  const offset=name==="Echo"?plan.batches-pop.batches:0;
  const {Shuffled,Pure}=pop.freeze;
  return {since:(offset+(pop.dashboard?Pure:Shuffled))*plan.tables,
    soloAt:name==="Population"&&!pop.dashboard?Pure*plan.tables:null};
}
function showViews(active,trial){
  $("views").hidden=!active&&!trial;
  $("experiment").hidden=!active;
  if(active)$("experiment").href="/?trial="+encodeURIComponent(active);
  if(!trial)$("training").setAttribute("aria-current","page");
  if(trial&&active)$("experiment").setAttribute("aria-current","page");
}
export function sharedPoints(models){
  if(!models.length)return [];
  return models[0].evals.map(p=>{
    const panels=models.map(m=>m.evals.find(q=>q.checkpoint===p.checkpoint&&q.matches===p.matches
      &&q.eval_seed===p.eval_seed&&q.panel===p.panel));
    return {id:p.checkpoint,games:p.matches,panels};
  }).filter(p=>p.panels.every(Boolean));
}
export async function get(path){
  const response=await fetch("/api/"+path);
  if(!response.ok) throw Error("Unavailable");
  const data=await response.json();
  const now=Date.parse(response.headers.get("Date"))/1000;
  if(data.summary)data.activeTrial=liveTrial(data.summary,now);
  if(data.status&&data.config){
    data.status.state=runState(data.config,data.status,now-data.status.now);
    if(Number.isFinite(now))data.serverNow=now;
  }
  return data;
}
export function options(el,pairs,selected){
  const key=JSON.stringify(pairs);
  if(el.dataset.key!==key){
    const items=document.createDocumentFragment();
    let group;
    for(const [value,text,label] of pairs){
      if(label&&group?.label!==label){
        group=document.createElement("optgroup");
        group.label=label;
        items.append(group);
      }
      (label?group:items).append(new Option(text,value));
    }
    el.replaceChildren(items);
    el.dataset.key=key;
  }
  el.value=selected;
}
// Keep the saved row names in API requests and replay links.
const guests={
  Student:["Student","1.16M model trained to copy Echo"],
  Shuffle:["Prime variant","Prime with some weights shuffled once"]
};
export function populationMatch(key,model="Model"){
  const [,type,role]=/^(Student|Shuffle) (partner|rival)$/.exec(key)??[];
  if(!type)return null;
  const [name,description]=guests[type], partner=role==="partner";
  return {label:(partner?"With ":"Against ")+name,
    teams:partner?model+" + "+name+" vs. Prime + Prime":model+" + Prime vs. "+name+" + Prime",
    note:name+" · "+description};
}
export function populationChoices(rows){
  const teams=[],mixed=[];
  for(const [value,key] of rows){
    if(key==="Echo 1.5B")continue;
    const match=populationMatch(key);
    if(match)mixed.push([value,match.label,"Mixed teams"]);
    else teams.push([value,"vs. "+key,"Two copies per team"]);
  }
  return [...teams,...mixed];
}
export function showMatchup(el,match){
  el.hidden=!match;
  el.querySelector("strong").textContent=match?.teams??"";
  el.querySelector("span").textContent=match?.note??"";
}
const endings={timeouts:"cutoffs",floor:"floor_ends"};
export function pairedRate(pairs,metric){
  if(!pairs)return null;
  const {both,first,second,neither}=pairs;
  const split=first+second;
  if(metric==="net"){
    const total=both+split+neither;
    return total?100*(both-neither)/total:null;
  }
  // Each split gives one loss whose reverse was a win. A double loss contributes two.
  const [wins,total]=metric==="both"?[both,both+split+neither]:[split,split+2*neither];
  return total?100*wins/total:null;
}
export function trialBaseline(history,series,metric,fixed){
  if(!fixed)return metric==="share"?{value:50,through:Infinity}:null;
  const initial=series[0]?.[0];
  if(history[0]?.games!==0||!Number.isFinite(initial)||!series.every(s=>s[0]===initial))return null;
  // The final Fresh evaluation uses different deals from checkpoint zero.
  const first=history[0].panels[0];
  const end=history.findIndex(({panels:[p]})=>p.eval_seed!==first.eval_seed||p.groups!==first.groups||p.panel!==first.panel);
  return {value:initial,through:end<0?Infinity:history[end-1].games};
}
export function measure(p,metric,rival,previous,rowName){
  if(metric==="mixed"){
    const wins=p.mixed?.wins[rowName];
    return p.mixed?.games&&Number.isFinite(wins)?100*wins/p.mixed.games:null;
  }
  if(metric==="fourth"){
    const sample=p.fourth?.[rowName];
    return sample?.won?100*sample.jumps/sample.won:null;
  }
  const counter=endings[metric];
  if(counter){
    const games=p.matches-(previous?.matches??0);
    const count=p[counter]-(previous?.[counter]??0);
    return games>0&&count>=0&&count<=games?100*count/games:null;
  }
  const r=rowName?p.rows.find(row=>row.name===rowName):p.rows[0];
  if(!r)return null;
  const a=r.auction;
  switch(metric){
    case "net":
    case "both":
    case "swap": return pairedRate(r.pairs,metric);
    case "share": return 100*r.wins/r.matches;
    case "duel": {
      const target="Vs "+rival;
      const row=p.rows.find(x=>x.name===target);
      return row ? 100*row.wins/row.matches : null;
    }
    case "margin": return r.margin;
    case "rate": return a?.opportunities ? 100*a.voluntary_bids/a.opportunities : null;
    case "made": return a?.contracts ? 100*a.made/a.contracts : null;
  }
}

let models=[], checkpoints=[], pinned=null, paused=false, pending=false, zoom=null, drag=null;

export function zoomRange(points,a,b){
  if(points.length<2)return null;
  const nearest=v=>points.reduce((p,q)=>Math.abs(p.games-v)<Math.abs(q.games-v)?p:q);
  const from=nearest(Math.min(a,b)),to=nearest(Math.max(a,b));
  return from===to?null:{from:from.games,to:to.games};
}

export function chartWindow(history,range){
  if(!range)return {start:0,points:history};
  const start=history.findIndex(p=>p.games>=range.from);
  const end=history.findLastIndex(p=>p.games<=range.to);
  return {start,points:start<0?[]:history.slice(start,end+1)};
}

export function zoomTicks(low,high){
  const ideal=Math.max(.05,(high-low)/4);
  const unit=10**Math.floor(Math.log10(ideal));
  const step=[1,2,2.5,5,10].map(s=>s*unit).find(s=>s>=ideal*.8);
  const first=Math.floor(low/step),last=Math.ceil(high/step);
  return Array.from({length:last-first+1},(_,i)=>+((first+i)*step).toFixed(4));
}

export function centeredTicks(values,center){
  const radius=Math.max(.2,...values.map(v=>Math.abs(v-center)));
  const scale=10**Math.floor(Math.log10(radius));
  const edge=[1,1.5,2,2.5,3,4,5,6,8,10].find(x=>x*scale>=radius)*scale;
  return [-1,-.5,0,.5,1].map(x=>+(center+x*edge).toFixed(4));
}

function resetZoom(){
  zoom=null;
  paused=false;
  $("plot").focus({preventScroll:true});
  drawHistory();
  poll();
}
function nameOf(m){return m.config.name;}
function displayName(m){return m.config.spec.display??nameOf(m);}
export function benchmarks(plan){
  if(!plan.benchmarks?.length)return [];
  const rows=plan.benchmarks.map(({label})=>["Vs "+label,label]);
  if(plan.rules_bot!==false)rows.unshift(["Full history","Rules bot"]);
  if(plan.previous)rows.push(["Vs previous","Previous"]);
  return rows;
}
function swatch(i){
  return '<svg width="28" height="10" aria-hidden="true"><path d="M0 5H28" stroke="'+colors[i]+'" stroke-width="3.5" stroke-dasharray="'+dash[i]+'"/></svg>';
}
export function pairs(names){
  return names.flatMap((a,i)=>names.slice(i+1).map((b,k)=>["duel:"+i+":"+(i+k+1),a+" vs "+b]));
}
export function percentLabel(n){
  if(n>0&&n<.05)return "<0.1%";
  if(n>99.95&&n<100)return ">99.9%";
  return n.toFixed(1)+"%";
}
export function rateLabel(count,total,unit){
  if(!total)return "—";
  if(!count)return "0 in "+num(total)+" "+unit;
  const pct=100*count/total;
  if(unit==="games"||pct<.1){
    const per=total/count;
    return "1 in "+num(per<10?+per.toFixed(1):Math.round(per))+" "+unit;
  }
  return pct.toFixed(pct<1?2:1)+"%";
}
const bidModes=[["play","Play"],["sampled","Sampled"]];
export function endingPoints(history,models){
  // Only compare matching game counts. A live point has no replay of its own.
  const panels=models.map(m=>m.status);
  const games=panels[0].matches;
  if(games>history.at(-1).games && panels.every(p=>p.matches===games)){
    return [...history,{id:"live",games,panels}];
  }
  return history;
}
function drawModels(snapshot=models){
  const upcoming=snapshot.length===1?nextEval(snapshot[0]):"";
  $("nextEval").hidden=!upcoming;
  $("nextEval").textContent=upcoming;
  const names=models.map(nameOf);
  const {plan}=models[0].config;
  const trial=plan.history_trial;
  const solo=!!plan.benchmarks?.length||!!trial;
  const list=$("models");
  if(list.dataset.names!==names.join(",")){
    list.dataset.names=names.join(",");
    list.classList.toggle("trio",names.length===3&&!solo);
    $("main").classList.toggle("solo",solo);
    document.querySelector(".intro").classList.toggle("sr",solo&&names.length===1);
    if(trial){
      const title=trial.population?"Population training":"Historical opponents";
      document.title="Pinochle · "+title;
      document.querySelector(".intro h1").textContent=title;
      $("trialOpponent").hidden=false;
      const fixed=Object.keys(trial.test);
      const choices=trial.population?populationChoices([...fixed,...(names.length>1?names:[])].map(n=>[n,n])):
        [["","Head-to-head"],...fixed.map(n=>[n,"vs. "+n])];
      options($("trialOpponent"),choices,choices[0][0]);
      $("trialOpponent").onchange=()=>{
        if(zoom)zoom={from:zoom.from,to:zoom.to};
        drawHistory();
      };
      $("splitLabel").textContent="Model";
    }
    const metric=$("metric");
    for(const option of metric.options){
      option.dataset.full??=option.text;
      option.text=trial?option.dataset.full.replace(" vs rules bot","").replace("Self-play ","Training "):
        solo?option.dataset.full.replace(" vs rules bot"," vs."):option.dataset.full;
    }
    for(const item of metric.querySelectorAll('[value^="duel"]'))item.remove();
    if(!trial)for(const [key,label] of pairs(names))metric.add(new Option(label,key));
    list.replaceChildren(...models.map(({config:c},i)=>{
      const el=document.createElement("section");
      el.style.setProperty("--color",colors[i]);
      el.innerHTML='<div class="modelTop"><h2><span></span></h2><b class="state"></b></div>'+
        '<div class="size">'+(c.parameters/1e6).toFixed(1)+'M parameters</div>'+
        '<div class="totals"><div><strong></strong> <span>training games</span></div><a>Replay →</a></div>';
      el.querySelector("h2 span").textContent=c.spec.display??c.name;
      if(solo && plan.batches){
        const progress=document.createElement("progress");
        progress.setAttribute("aria-label","Training games");
        const speed=document.createElement("span");
        speed.className="pace";
        el.querySelector(".totals div").append(speed,progress);
      }
      if(c.spec.description)el.querySelector(".size").append(" · "+c.spec.description);
      el.querySelector("a").href="/run?run="+encodeURIComponent(c.name);
      el.querySelector("a").setAttribute("aria-label","Watch replay with "+(c.spec.display??c.name));
      return el;
    }));
  }
  snapshot.forEach(({config,status:s,evals},i)=>{
    const card=list.children[i], state=card.querySelector(".state");
    const target=snapshot[i].target??config.plan.batches*config.plan.tables;
    state.textContent=s.state;
    state.classList.toggle("live",liveStates.includes(s.state));
    const total=card.querySelector("strong");
    total.textContent=compact(s.matches||0);
    total.title=num(s.matches||0)+" games";
    const progress=card.querySelector("progress");
    if(progress){
      progress.max=target;
      progress.value=s.matches||0;
      card.querySelector(".totals span").textContent="/ "+compact(progress.max)+" games";
      const speed=card.querySelector(".pace");
      const {since,soloAt}=snapshot[i].timing??{};
      const phase=since?evals.filter(p=>p.matches>=since):evals;
      const live=snapshot[i].live;
      const timing=pace(s,phase,progress.max,live,soloAt);
      speed.hidden=!timing&&!live;
      if(timing||live){
        speed.textContent=compact(Math.round(live?.rate??timing.rate))+" games/s"+(timing?" · ETA "+timing.eta:"");
        speed.title=live?"Last "+Math.round(live.elapsed)+" seconds, including evaluations":"Completed evaluation intervals";
      }
    }
    if(!paused)card.querySelector("a").hidden=!evals.length;
  });
}
function drawHistory(){
  drag=null;
  const [metric,first,second]=$("metric").value.split(":");
  const pair=[Number(first),Number(second)];
  const mixed=metric==="mixed",net=metric==="net";
  const visible=i=>mixed||(metric!=="duel"||pair.includes(i))&&
    !(trial?.population&&!ending&&$("trialOpponent").value===nameOf(models[i]));
  const opponent=i=>nameOf(models[pair[i===pair[0]?1:0]]);
  const ending=endings[metric];
  const fourth=metric==="fourth", timeout=metric==="timeouts";
  // Mixed tables run less often. Use their own evaluation sequence and game counts.
  const history=mixed?checkpoints.filter(p=>p.panels[0].mixed):
    fourth?checkpoints.filter(p=>p.panels[0].fourth):
    ending?endingPoints(checkpoints,models):checkpoints;
  const trial=models[0].config.plan.history_trial;
  if(trial)$("trialOpponent").hidden=!!ending||fourth||mixed;
  showMatchup($("matchup"),trial?.population&&!ending&&!fourth&&!mixed&&populationMatch($("trialOpponent").value));
  const opponents=mixed?Object.keys(history.at(-1).panels[0].mixed.wins).map(k=>[k,k]):
    fourth?bidModes:ending?[]:trial?models.map((m,i)=>
    ["Vs "+($("trialOpponent").value||nameOf(models[1-i])),displayName(m)]):benchmarks(models[0].config.plan);
  const panelFor=(p,i)=>p.panels[trial&&!mixed?i:0];
  const {start,points}=chartWindow(history,zoom);
  $("resetZoom").hidden=!zoom;
  const eligible=ending?points.filter(p=>p.games&&p.panels.every(q=>Number.isFinite(q[ending]))):points;
  const latest=eligible.at(-1);
  const plot=$("plot"), w=plot.clientWidth, h=plot.clientHeight;
  plot.removeAttribute("aria-disabled");
  if(!eligible.length){
    $("values").replaceChildren();
    $("splits").hidden=true;
    for(const link of $("models").querySelectorAll(".totals a"))link.hidden=true;
    plot.textContent="No evaluations in range";
    plot.setAttribute("aria-disabled","true");
    plot.setAttribute("aria-valuetext",plot.textContent);
    plot.onpointerdown=plot.onpointermove=plot.onpointerup=null;
    plot.onkeydown=e=>{if(e.key==="Escape"&&zoom)resetZoom();};
    return;
  }
  const selected=eligible.find(p=>p.id===pinned)??latest;
  if(selected===latest&&!paused)pinned=null;
  const following=pinned===null&&!paused;
  $("auto").setAttribute("aria-pressed",String(following));
  $("auto").title=following?"Pause live view":"Return to live view";
  const checkpoint=compact(selected.games);
  const percent=metric!=="margin";
  const fmt=n=>!Number.isFinite(n)?"—":net?(n>0?"+":n<0?"−":"")+percentLabel(Math.abs(n)):
    percent?percentLabel(n):(n>0?"+":"")+Math.round(n);
  const labels=opponents.length?opponents.map(([,label])=>label):models.map(displayName);
  // Compute differences and trailing averages before cropping the timeline.
  const full=opponents.length?opponents.map(([row],i)=>history.map(p=>measure(panelFor(p,i),metric,null,null,row))):
    models.map((m,i)=>visible(i)?history.map((p,j)=>measure(p.panels[i],metric,
    metric==="duel"?opponent(i):undefined,history[j-1]?.panels[i])):[]);
  const plan=models[0].config.plan;
  const freeze=plan.freeze?.[$("trialOpponent").value];
  const frozenAt=freeze&&!ending&&!fourth&&!mixed?{matches:freeze*plan.tables}:null;
  const reference=trial&&!ending&&!fourth&&!freeze&&!mixed&&!net?trialBaseline(history,full,metric,$("trialOpponent").value):null;
  const baseline=reference&&points[0].games<=reference.through?reference.value:null;
  const series=full.map(a=>a.slice(start,start+points.length));
  const trends=full.map(a=>trailing(a).slice(start,start+points.length));
  const idx=points.indexOf(selected);
  const paired=net||metric==="swap";
  $("splits").hidden=!paired;
  if(paired){
    const rows=selected.panels.flatMap(p=>p.rows);
    const cells=opponents.map(([name,label],i)=>{
      const pair=panelFor(selected,i).rows.find(r=>r.name===name)?.pairs;
      if(!pair)return null;
      const tr=document.createElement("tr");
      const th=document.createElement("th");
      th.scope="row";
      th.textContent=label;
      tr.append(th);
      const total=pair.both+pair.first+pair.second+pair.neither;
      for(const key of ["both","first","second","neither"]){
        const td=tr.insertCell();
        td.textContent=total?percentLabel(100*pair[key]/total):"—";
        td.title=num(pair[key])+" / "+num(total)+" pairs";
      }
      return tr;
    });
    $("splitRows").replaceChildren(...cells.filter(Boolean));
    $("splitNote").textContent="First N/S · Second E/W"+(rows.some(r=>r.pairs?.excluded)?" · Timeout pairs excluded":"");
  }
  const shown=series.filter(a=>a.length);
  const tied=shown.length>1&&shown[0].every((v,j)=>Number.isFinite(v)&&shown.every(a=>a[j]===v));
  const values=labels.map((label,i)=>{
    const item=document.createElement("div");
    item.style.color=colors[i];
    item.innerHTML=swatch(i)+'<span></span><strong></strong>';
    const value=item.querySelector("strong");
    if(mixed){
      const m=selected.panels[0].mixed;
      value.textContent=fmt(series[i][idx]);
      value.title=num(m.wins[label])+" wins / "+num(m.games)+" games · "+num(m.timeouts)+" timeouts excluded";
    }else if(fourth){
      const {jumps,won}=selected.panels[0].fourth[bidModes[i][0]];
      value.textContent=rateLabel(jumps,won,"bids");
      value.title=num(jumps)+" above minimum / "+num(won)+" winning fourth bids";
    }else if(timeout){
      const prev=history[start+idx-1]?.panels[i], cur=selected.panels[i];
      const count=cur.cutoffs-(prev?.cutoffs??0), total=cur.matches-(prev?.matches??0);
      value.textContent=Number.isFinite(series[i][idx])?rateLabel(count,total,"games"):"—";
      value.title=num(count)+" timeouts / "+num(total)+" games";
    }else{
      value.textContent=fmt(series[i][idx]);
      if(paired){
        const p=panelFor(selected,i).rows.find(r=>r.name===opponents[i][0])?.pairs;
        if(p){
          const split=p.first+p.second;
          value.title=net?"("+num(p.both)+" won both − "+num(p.neither)+" lost both) / "+num(p.both+split+p.neither)+" pairs":
            num(split)+" wins on swap / "+num(split+2*p.neither)+" losses";
        }
      }
    }
    item.querySelector("span").textContent=label;
    return item;
  }).filter((_,i)=>visible(i));
  if(baseline!==null&&selected.games<=reference.through){
    const item=document.createElement("div");
    item.className="baseline";
    item.innerHTML='<span></span><strong></strong>';
    item.querySelector("span").textContent=$("trialOpponent").value?(trial?.population?"Start":"Echo 1.5B"):"Even";
    item.querySelector("strong").textContent=fmt(baseline);
    values.push(item);
  }
  const note=tied&&points.length>1?"Tied at every evaluation":"";
  if(values.length===1&&models.length===1&&labels[0]===displayName(models[0])){
    values[0].querySelector("span").classList.add("sr");
  }
  $("values").replaceChildren(...values);
  $("values").classList.toggle("single",values.length===1);
  $("values").classList.toggle("trio",values.length===3);
  $("values").classList.toggle("four",values.length>=4);
  $("values").classList.toggle("five",values.length===5);
  $("values").classList.toggle("six",values.length===6);
  if(note){
    const text=document.createElement("span");
    text.textContent=note;
    $("values").append(text);
  }
  models.forEach((m,i)=>{
    const query=new URLSearchParams({run:nameOf(m)});
    // One branch can publish before the other. Replay the shared evaluation.
    if(trial||!following||fourth)query.set("cp",selected.id==="live"?checkpoints.at(-1).id:selected.id);
    if(metric==="duel"&&visible(i))query.set("vs",opponent(i));
    if(trial&&opponents.length&&!mixed)query.set("vs",opponents[i][0].slice(3));
    const link=$("models").children[i].querySelector("a");
    link.hidden=mixed||!visible(i);
    link.href="/run?"+query;
  });
  $("axis").textContent=mixed?"Pop games · "+num(selected.panels[0].mixed.deals)+" deals × 24 seat orders":
    net?"Training games · Won both − lost both":
    fourth?"Winning 4th bids · v5 self-play":models.length===1?"Training games":"Training games per model";
  const index=eligible.indexOf(selected);
  plot.setAttribute("aria-valuemin","0");
  plot.setAttribute("aria-valuemax",eligible.length-1);
  plot.setAttribute("aria-valuenow",index);
  const fresh=trial&&!ending&&!fourth&&selected.panels[0].panel==="Fresh";
  plot.setAttribute("aria-valuetext",(fresh?"Fresh evaluation at ":"")+num(selected.games)+" training games, "+values.map(v=>v.innerText.replace(/\s+/g," ")).join(", "));
  const {timeout_change,floor_change,unguided_change,trump_change,follow_change}=models[0].config.plan;
  const left=timeout?78:64, right=w-32, top=18, bottom=h-36;
  const firstEval=trial?models[0].config.plan.every*models[0].config.plan.tables:1;
  const origin=zoom?.from??(mixed&&points.length>1?points[0].games:0), last=zoom?.to??(points.at(-1).games||firstEval||1);
  const all=[...series,...trends].flat().filter(Number.isFinite);
  if(!all.length){plot.textContent="No results yet";return;}
  if(baseline!==null)all.push(baseline);
  const low=Math.min(...all), high=Math.max(...all);
  const center=net?0:mixed?50:null;
  const fixedTicks=zoom?.ticks??(center===null?null:centeredTicks(all,center));
  const step=[.05,.1,.25,.5,1,2,5,10,20,25,50,100,200,500,1000,2000,5000].find(s=>s*4>=high-low)||10000;
  const min=fixedTicks?.[0]??Math.min(low,percent?100-step*4:Infinity,Math.max(percent?0:-Infinity,Math.round((low+high)/(2*step)-2)*step));
  const max=fixedTicks?.at(-1)??Math.max(high,min+4*step);
  const x=v=>left+(right-left)*(v-origin)/(last-origin);
  // Early timeouts were common. Use a log scale with a defined zero so
  // differences of a few events per million remain visible today.
  const scale=v=>Math.log10(1+v*10000);
  const ticks=timeout?[0,.001,.01,.1,1,10,100]:fixedTicks??
    Array.from({length:5},(_,i)=>min+(max-min)*i/4);
  const y=v=>bottom-(bottom-top)*(timeout?scale(v)/scale(100):(v-min)/(max-min));
  let svg='<svg width="100%" height="100%" aria-hidden="true">';
  for(const v of ticks){
    const label=timeout?(v?"1 in "+compact(100/v):"0"):(+v.toFixed(2))+(percent?"%":"");
    svg+='<path d="M'+left+' '+y(v)+'H'+right+'" stroke="'+(v===center?"var(--muted)":"var(--rule)")+'"/>'+
      '<text x="'+(left-10)+'" y="'+(y(v)+4)+'" text-anchor="end">'+label+'</text>';
  }
  // Give the selected game count its own tick, even on a crowded phone axis.
  const mark=x(selected.games), radius=checkpoint.length*4.5+4;
  const labelX=Math.max(radius,Math.min(w-radius,mark));
  svg+='<text id="checkpoint" x="'+labelX+'" y="'+(bottom+24)+'" text-anchor="middle">'+checkpoint+'</text>';
  let previous=-Infinity;
  for(const v of [origin,...points.map(p=>p.games),last]){
    if(Math.abs(x(v)-labelX)<radius+32)continue;
    if(x(v)===previous||v!==last&&(x(v)-previous<65||right-x(v)<65))continue;
    previous=x(v);
    svg+='<text x="'+x(v)+'" y="'+(bottom+24)+'" text-anchor="middle">'+compact(v)+'</text>';
  }
  svg+='<path d="M'+mark+' '+top+'V'+bottom+'" stroke="var(--ink)" stroke-opacity=".65" stroke-dasharray="3 4"/>';
  for(const change of fourth?[]:[timeout_change,floor_change,unguided_change,trump_change,follow_change,frozenAt]){
    if(!change || change.matches<origin || change.matches>last)continue;
    const cut=x(change.matches);
    svg+='<path d="M'+cut+' '+top+'V'+bottom+'" stroke="#808080" stroke-width="1.5"/>';
  }
  svg+='<defs><clipPath id="chartArea"><rect x="'+(left-9)+'" width="'+(right-left+18)+'" y="'+(top-1)+'" height="'+(bottom-top+2)+'"/></clipPath></defs>';
  svg+='<g clip-path="url(#chartArea)">';
  if(baseline!==null)svg+='<path class="baseline" d="M'+left+' '+y(baseline)+'H'+x(Math.min(last,reference.through))+'" stroke="currentColor" stroke-width="1.5" stroke-dasharray="6 4"/>';
  trends.forEach((values,i)=>{
    let path="", join=false;
    values.forEach((v,j)=>{
      if(Number.isFinite(v))path+=(join?"L":"M")+x(points[j].games)+" "+y(v);
      join=Number.isFinite(v);
    });
    if(i)svg+='<path d="'+path+'" stroke="var(--page)" fill="none" stroke-width="5" stroke-dasharray="'+dash[i]+'"/>';
    svg+='<path d="'+path+'" fill="none" stroke="'+colors[i]+'" stroke-width="3" stroke-dasharray="'+dash[i]+'"/>';
  });
  svg+='</g>';
  // Dots and the selected replay always refer to individual evaluations.
  let previousMarker=-Infinity;
  const markers=points.map((point,j)=>{
    const pos=x(point.games);
    if(j!==idx && (pos-previousMarker<14 || Math.abs(pos-mark)<14))return false;
    previousMarker=pos;
    return true;
  });
  series.forEach((values,i)=>values.forEach((v,j)=>{
    if(!markers[j]||!Number.isFinite(v)||y(v)<top||y(v)>bottom)return;
    const r=idx===j?(i===0?8:6):3;
    const cx=x(points[j].games), cy=y(v);
    if(idx!==j)svg+='<g opacity=".42">';
    svg+=i===3?'<path d="M'+cx+' '+(cy-r)+'l'+r+' '+r+'-'+r+' '+r+'-'+r+'-'+r+'Z" stroke="var(--page)" fill="'+colors[i]+'"/>':
      i===2?'<path d="M'+cx+' '+(cy-r)+'l'+r+' '+(2*r)+'h'+(-2*r)+'Z" stroke="var(--page)" fill="'+colors[i]+'"/>':
      i===0?'<circle cx="'+cx+'" cy="'+cy+'" r="'+r+'" fill="'+colors[i]+'"/>':
      '<rect x="'+(cx-r*.65)+'" y="'+(cy-r*.65)+'" width="'+(r*1.3)+'" height="'+(r*1.3)+'" fill="'+colors[i]+'" stroke="var(--page)"/>';
    if(idx!==j)svg+='</g>';
  }));
  plot.innerHTML=svg+'<rect class="brush" width="0" height="0"/></svg>';
  function select(point){
    pinned=point===latest?null:point.id;
    drawHistory();
  }
  const gamesAt=px=>origin+(px-left)*(last-origin)/(right-left);
  const valueAt=py=>min+(bottom-py)*(max-min)/(bottom-top);
  function magnify(a,b,band){
    const range=zoomRange(eligible,a,b);
    if(!range)return;
    if(!timeout){
      const ticks=band?zoomTicks(band.min,band.max):zoom?.ticks;
      if(ticks){
        // A box drawn through white space still narrows the time axis.
        const inBox=(v,j)=>points[j].games>=range.from&&points[j].games<=range.to&&
          Number.isFinite(v)&&v>=ticks[0]&&v<=ticks.at(-1);
        if([...series,...trends].some(row=>row.some(inBox))){
          range.ticks=ticks;
        }
      }
    }
    zoom=range;
    paused=true;
    if(selected.games<range.from||selected.games>range.to)pinned=null;
    drawHistory();
  }
  function position(e){
    const rect=plot.getBoundingClientRect();
    return {x:Math.max(left,Math.min(right,e.clientX-rect.left)),
            y:Math.max(top,Math.min(bottom,e.clientY-rect.top))};
  }
  const brush=plot.querySelector(".brush");
  function cancelDrag(){
    drag=null;
    brush.setAttribute("width",0);
  }
  plot.onpointerdown=e=>{
    if(e.button!==0||!e.isPrimary||drag)return;
    plot.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,...position(e)};
  };
  function preview(e){
    const p=position(e);
    const width=Math.abs(drag.x-p.x),height=Math.abs(drag.y-p.y);
    const box=!timeout&&height>=24&&e.pointerType!=="touch";
    const y1=box?Math.min(drag.y,p.y):top,y2=box?Math.max(drag.y,p.y):bottom;
    brush.setAttribute("x",Math.min(drag.x,p.x));
    brush.setAttribute("y",y1);
    brush.setAttribute("width",width>=6?width:0);
    brush.setAttribute("height",y2-y1);
    return {p,width,band:box?{min:valueAt(y2),max:valueAt(y1)}:null};
  }
  plot.onpointermove=e=>{
    if(drag?.id===e.pointerId)preview(e);
  };
  plot.onpointercancel=plot.onlostpointercapture=e=>{
    if(drag?.id===e.pointerId)cancelDrag();
  };
  plot.onpointerup=e=>{
    if(drag?.id!==e.pointerId)return;
    const {p,width,band}=preview(e);
    const v=gamesAt(p.x),start=gamesAt(drag.x);
    cancelDrag();
    if(width>=6)magnify(start,v,band);
    else select(eligible.reduce((a,b)=>Math.abs(a.games-v)<Math.abs(b.games-v)?a:b));
  };
  plot.onkeydown=e=>{
    if(e.ctrlKey||e.metaKey||e.altKey)return;
    if(e.key==="Escape"&&drag){cancelDrag();return;}
    if((e.key==="Escape"||e.key==="-")&&zoom){resetZoom();return;}
    if(e.key==="+"||e.key==="="){
      e.preventDefault();
      const span=(last-origin)/2;
      const from=Math.max(origin,Math.min(last-span,selected.games-span/2));
      magnify(from,from+span);
      return;
    }
    const next={ArrowLeft:index-1,ArrowDown:index-1,ArrowRight:index+1,ArrowUp:index+1,
      Home:0,End:eligible.length-1}[e.key];
    if(next===undefined)return;
    e.preventDefault();
    select(eligible[Math.min(eligible.length-1,Math.max(0,next))]);
  };
}
function render(){
  drawModels();
  checkpoints=sharedPoints(models);
  $("history").hidden=!checkpoints.length;
  if(!checkpoints.length)return;
  const hasPairs=(models[0].config.plan.history_trial||models.length===1&&benchmarks(models[0].config.plan).length>0)&&
    checkpoints.some(p=>p.panels[0].rows.some(r=>r.pairs));
  for(const option of $("metric").querySelectorAll('[value="net"],[value="swap"]')){
    option.disabled=option.hidden=!hasPairs;
  }
  const mixed=$("metric").querySelector('[value="mixed"]');
  mixed.disabled=mixed.hidden=models.length!==1||!checkpoints.some(p=>p.panels[0].mixed);
  const fourth=$("metric").querySelector('[value="fourth"]');
  fourth.disabled=fourth.hidden=models.length!==1||!checkpoints.some(p=>p.panels[0].fourth);
  const history=endingPoints(checkpoints,models);
  for(const [metric,counter] of Object.entries(endings)){
    const option=$("metric").querySelector('[value="'+metric+'"]');
    option.disabled=option.hidden=!history.some(p=>p.games&&p.panels.every(q=>Number.isFinite(q[counter])));
  }
  if($("metric").selectedOptions[0]?.disabled)$("metric").value="share";
  drawHistory();
}
const speedSamples=new Map();
async function updateTimings(data,summary){
  // Population publishes last. Its checkpoint closes the shared cycle on
  // both dashboards. Echo and Pure count the same games from different origins.
  let clock=data.find(m=>m.config.name==="Population");
  for(const m of data){
    m.target=trainingTarget(m.config,summary);
    m.timing=timingWindow(m.config,summary);
    const {since}=m.timing;
    const key=[m.config.name,m.config.plan.start,since].join("/");
    if(!speedSamples.has(key))speedSamples.set(key,[]);
    const samples=speedSamples.get(key);
    let seed=m.evals;
    if(since&&!samples.length&&m.config.name==="Echo"){
      clock=await get("Population").catch(()=>null);
    }
    if(since&&clock&&!samples.length&&clock!==m){
      const base=timingWindow(clock.config,summary).since;
      const delta=clock.status.now-clock.status.seconds-(m.status.now-m.status.seconds);
      seed=clock.evals.map(p=>({matches:p.matches+since-base,seconds:p.seconds+delta,panel:p.panel}));
    }
    if(liveStates.includes(m.status.state)&&m.status.matches<m.target)
      m.live=recentSpeed(samples,m.status,seed,m.serverNow,since);
  }
}
async function poll(){
  if(pending||document.hidden)return;
  pending=true;
  try{
    const {summary,activeTrial}=await get("runs");
    const trial=new URLSearchParams(location.search).get("trial");
    const group=currentGroup(summary,trial);
    if(trial&&(!group.length||group[0].plan.dashboard||group.length!==group[0].plan.variants.length)){location.replace("/");return;}
    showViews(activeTrial,trial);
    const data=await Promise.all(group.map(r=>get(r.name)));
    await updateTimings(data,summary);
    if(paused||drag){
      // Freeze only the chart and replay, never the training clock.
      if(models.length&&data.length===models.length&&data.every((m,i)=>
          nameOf(m)===nameOf(models[i])&&m.config.plan.start===models[i].config.plan.start)){
        drawModels(data);
        $("main").hidden=false;
        $("error").textContent="";
      }
      return;
    }
    if(data[0]?.config.plan.start!==models[0]?.config.plan.start)pinned=null;
    models=data;
    $("main").hidden=!models.length;
    $("error").textContent=models.length?"":"No active training";
    if(models.length)render();
  }catch(e){
    $("main").hidden=!paused;
    $("error").textContent="Training data unavailable. Retrying…";
    console.error(e);
  }finally{pending=false;}
}
if(typeof document!=="undefined"&&$("plot")){
  $("resetZoom").onclick=resetZoom;
  $("auto").onclick=()=>{
    paused=!paused&&pinned===null;
    zoom=null;
    pinned=null;
    drawHistory();
    if(!paused)poll();
  };
  $("metric").onchange=()=>{
    if(zoom)zoom={from:zoom.from,to:zoom.to};
    drawHistory();
  };
  new ResizeObserver(()=>{if(checkpoints.length&&!$("main").hidden)drawHistory();}).observe($("plot"));
  document.addEventListener("visibilitychange",poll);
  poll();
  setInterval(poll,5000);
}
