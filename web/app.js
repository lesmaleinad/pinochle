import {currentGroup, get, options, populationChoices, populationMatch, showMatchup} from "./overview.js";
import {seats,suits,suitNames,card,tile,meldTable,replayFrames,bidResult} from "./cards.js";
const $ = id => document.getElementById(id);
$("trainingLink").hidden=location.pathname!=="/run";
const cards = a => a.map(card).join(" ") || "—";
const num = x => x.toLocaleString("en-US");
const shortCount = new Intl.NumberFormat("en-US",{notation:"compact",maximumFractionDigits:2});
let run = new URLSearchParams(location.search).get("run");
let preferredOpponent="Vs "+(new URLSearchParams(location.search).get("vs")||"previous");
let data, panel, games, lastKey, timer, match=0, index=0, pending=false;
let names=[];
function message(text){
  $("message").hidden=!text;
  $("message").textContent=text;
}
async function poll(){
  if(pending)return;
  pending=true;
  try{
    const list=await get("runs");
    $("playLink").hidden=!list.play;
    // Standalone CPU replay servers open this player directly at their root.
    const trial=list.summary.find(r=>r.name===run)?.plan.history_trial;
    if(trial)$("trainingLink").href="/?trial="+encodeURIComponent(run);
    names=location.pathname==="/run"?currentGroup(list.summary,trial?run:null).map(r=>r.name):list.runs;
    if(location.pathname==="/"&&!run)run=list.default;
    if(!names.length){
      $("lab").hidden=true;
      message("No active training");
      return;
    }
    if(run&&!names.includes(run)){
      location.replace(location.pathname+"?run="+encodeURIComponent(names[0]));
      return;
    }
    run ||= names[0];
    options($("run"),names.map(n=>[n,n]),run);
    data=await get(run);
    $("modelLabel").hidden=$("run").hidden=!!data.config.plan?.benchmarks?.length&&names.length===1;
    const {config,evals}=data;
    $("replayTitle").textContent=$("run").hidden?(config.spec?.display??run)+" replay":"Replay";
    if(!evals.length){
      message("Waiting for a replay…");
      return;
    }
    message("");
    $("lab").hidden=false;
    const requested=new URLSearchParams(location.search).get("cp");
    const selected=!panel&&requested!==null&&evals[Number(requested)]?requested:$("cp").value;
    options($("cp"),[["","Latest"],...evals.map(p=>[p.checkpoint,"#"+p.checkpoint+" · "+
      shortCount.format(p.matches??p.hands)+(p.matches==null?" hands":" games")])],selected);
    await selectPanel();
  }catch(e){ message("Dashboard unavailable. Retrying…"); }
  finally{pending=false;}
}
async function selectPanel(){
  const p=$("cp").value;
  panel=p===""?data.evals.at(-1):data.evals[Number(p)];
  const plan=data.config.plan;
  const frozen=plan?.history_trial?Object.keys(plan.history_trial.test):plan?.benchmarks?.map(b=>b.label)??[];
  const rows=panel.rows.flatMap((r,i)=>{
    if(r.name==="Full history")return [[i,"Rules bot"]];
    if(r.name==="Vs previous")return [[i,"Previous"]];
    if(r.name==="Vs initial")return [[i,"Starting "+run]];
    const label=r.name.slice(3);
    return r.name.startsWith("Vs ")&&(plan.history_trial?.population||names.includes(label)||frozen.includes(label))?[[i,label]]:[];
  });
  const mixed=plan.history_trial?.population;
  const choices=mixed?populationChoices(rows):rows;
  $("opponentLabel").textContent=mixed?"Matchup":"Opponent";
  $("sideLabel").textContent=mixed?"Model team":"Model seats";
  match=choices.find(([i])=>panel.rows[i].name===preferredOpponent)?.[0]??choices[0]?.[0]??0;
  options($("opponent"),choices,match);
  describeMatch();
  const key=run+"/"+panel.checkpoint;
  if(key===lastKey) return;
  pause();
  games=null;
  lastKey=key;
  $("replay").hidden=true;
  try{
    const records=await get(key);
    if(key!==lastKey) return;
    games=records;
    $("deal").value="";
    $("replay").hidden=false;
    const query=new URLSearchParams(location.search);
    if(!initialPosition && query.get("side")==="NS")$("side").selectedIndex=0;
    startHand(false);
    if(!initialPosition){
      initialPosition=true;
      const trick=Number(query.get("trick")),cardNo=Number(query.get("card")||1);
      const entry=stageMap.find(([,name])=>name==="Trick "+trick);
      if(entry&&[1,2,3,4].includes(cardNo))go(entry[0]+cardNo-1);
    }
  }catch(e){lastKey=null;message("Replay unavailable. Retrying…");}
}
const teamName=["North + South","East + West"];
const phases={Auction:"Auction",Trump:"Trump",Send:"Pass four",Return:"Return four",Meld:"Meld"};
let stageMap=[],linger=false,initialPosition=false;
function current(){
  const record=games[panel.rows[match].name][$("side").selectedIndex];
  $("dealLabel").hidden=$("deal").hidden=!record.hands;
  if(!record.hands)return {...record,frames:replayFrames(record.frames)};
  const turn=Math.min(Number($("deal").value),record.hands.length-1);
  options($("deal"),record.hands.map((h,i)=>[i,(i+1)+" of "+record.hands.length]),turn);
  const hand=record.hands[turn];
  return {...hand,frames:replayFrames(hand.frames)};
}
function pin(){ $("cp").value=panel.checkpoint; }
function startHand(lock=true){
  if(!games)return;
  pause();
  const g=current();
  const rival=$("opponent").selectedOptions[0]?.text;
  const deal=$("deal").hidden?"":"Hand "+(Number($("deal").value)+1);
  $("filters").textContent=[run+" #"+panel.checkpoint,rival,deal].filter(Boolean).join(" · ");
  stageMap=[];
  let trick=0;
  g.frames.forEach((f,i)=>{
    if(f.phase==="Play"){
      if(!f.trick.length)stageMap.push([i,"Trick "+(++trick)]);
    }else if(g.frames[i-1]?.phase!==f.phase)stageMap.push([i,phases[f.phase]]);
  });
  stageMap.push([g.frames.length,"Result"]);
  options($("stage"),stageMap,0);
  go(0,lock);
}
function openingHands(frames){
  // No cards change hands during the auction. Read only the dealt cards.
  const hands=Array(4).fill(null);
  for(const f of frames){
    if(f.phase!=="Auction")break;
    hands[f.seat]=f.hand;
  }
  return hands.every(Boolean)?hands:null;
}
function trickWinner(plays,trump){
  const lead=Math.floor(plays[0][1]/6);
  const value=c=>((Math.floor(c/6)===trump)?12:Math.floor(c/6)===lead?6:0)+c%6;
  return plays.reduce((best,p)=>value(p[1])>value(best[1])?p:best)[0];
}
function trickValue(plays,house,trickNo){
  const values=house?[0,0,5,5,10,10]:[0,0,0,1,1,1];
  return plays.reduce((total,[,c])=>total+values[c%6],trickNo===12?(house?10:1):0);
}
function go(to,lock=true){
  if(!games)return;
  if(lock)pin();
  const g=current(),total=g.frames.length;
  index=Math.min(total,Math.max(0,to));
  const end=index===total,f=g.frames[Math.min(index,total-1)];
  $("stage").value=stageMap.filter(([i])=>i<=index).at(-1)[0];
  $("slider").max=total;$("slider").value=index;
  $("position").textContent=end?"Final":(index+1)+" / "+total;
  $("back").disabled=!index;$("next").disabled=$("end").disabled=end;
  if(end)pause();
  const playing=!end&&f.phase==="Play", meld=f.phase==="Meld";
  const plays=playing?[...f.trick,[f.seat,f.action]]:[];
  linger=plays.length===4;
  const win=linger?trickWinner(plays,f.trump):-1,team=win<0?-1:win%2;
  const house=!!g.before;
  const bid=a=>a===28?"Pass":house?250+(a-29)*25:a-9;
  const auction=f.history.filter(([,a])=>a>=28);
  if(f.phase==="Auction")auction.push([f.seat,f.action]);
  const tr=f.phase==="Trump"?f.action-24:f.trump;
  $("contract").textContent=f.bidder==null||tr==null?"":seats[f.bidder]+" · "+f.bid+" "+suits[tr];
  const visibleScore=house?(end?g.after:g.before):(end?g.points:f.points);
  $("scoreboard").innerHTML=teamName.map((name,i)=>'<div class="team t'+i+(i===team?' winning':'')+'"><span>'+name+'</span><b>'+num(visibleScore[i])+'</b></div>').join("");
  const actor=seats[f.seat];
  const caption=meld?"":playing?actor+" plays "+card(f.action):
    f.phase==="Auction"?actor+(f.action===28?" passes":" bids "+bid(f.action)):
    f.phase==="Trump"?actor+" calls "+suitNames[tr]:actor+(f.phase==="Send"?" sends ":" returns ")+card(f.action);
  let content="";
  if(end){
    const record=games[panel.rows[match].name][$("side").selectedIndex];
    const finalMatch=house&&Number($("deal").value)===record.hands.length-1;
    const title=finalMatch?(record.winner==null?"Time limit":teamName[record.winner]+" win"):bidResult(f.bidder,g.scores);
    content='<div class="endResult"><strong>'+title+'</strong>'+teamName.map((name,i)=>'<div>'+name+' <b>'+signedScore(g.scores[i])+'</b></div>').join("")+'</div>';
  }else if(playing){
    content=plays.map(([s,c],i)=>'<div class="played pos'+s+(s===win?' winner':'')+(i===plays.length-1?' just':'')+'"><span class="sr">'+seats[s]+', play '+(i+1)+'</span>'+tile(c)+'<small aria-hidden="true">'+(i+1)+'</small></div>').join("");
  }else if(f.phase==="Auction"){
    content=auction.map(([s,a])=>'<div class="played pos'+s+' call">'+bid(a)+'</div>').join("");
  }else if(f.phase==="Trump"){
    content='<div class="centerLabel">Trump<strong>'+suits[tr]+'</strong></div>';
  }else if(!meld){
    content='<div class="packet"><b>'+actor+' → '+seats[f.seat^2]+'</b><div class="hand">'+[...f.sent,f.action].map(c=>tile(c)).join("")+'</div></div>';
  }
  const seatsHTML=seats.map((name,s)=>{
    const role=s===g.dealer?"Dealer":"";
    return '<div class="seat pos'+s+' t'+s%2+(s===win?' winner':!end&&!linger&&s===f.seat?' actor':'')+'"><b>'+name+'</b><small>'+role+'</small></div>';
  }).join("");
  $("table").innerHTML=meld?meldTable(f.shown,f.melds):'<div class="surface">'+seatsHTML+content+'</div>';
  const trickNo=playing?13-f.hand.length:0;
  const points=trickValue(plays,house,trickNo);
  $("action").innerHTML=end?"Hand points":linger?'<strong class="won"><span class="sr">'+caption+'. </span>'+seats[win]+' wins trick '+trickNo+' · +'+points+'<span class="sr"> for '+teamName[team]+'</span></strong>':'<strong>'+caption+'</strong>';
  const sideResults=teamName.map((name,i)=>'<div><b>'+name+(house?" · "+num(g.before[i])+" → "+num(g.after[i]):"")+'</b><p>'+g.points[i]+' trick points · '+
    (f.melds[i]+f.melds[i+2])+' meld</p></div>').join("");
  const holding=f.hand.map((c,i)=>tile(c,c===f.action&&i===f.hand.indexOf(c)?"pick":playing&&!f.legal.includes(c)?"dim":"")).join("");
  const dealt=["Auction","Trump"].includes(f.phase)&&openingHands(g.frames);
  $("replay").classList.toggle("opening",!!dealt);
  $("holding").innerHTML=dealt?dealt.map((hand,s)=>{
    const call=auction.findLast(([seat])=>seat===s);
    return '<div class="dealRow t'+s%2+'"'+(s===f.seat?' aria-current="step"':'')+'>'+
      '<h2>'+seats[s]+(s===g.dealer?'<small>Dealer</small>':'')+
      (call?'<b class="dealBid">'+bid(call[1])+'</b>':'')+'</h2>'+
      '<div class="dealCards">'+hand.map(c=>tile(c)).join("")+'</div></div>';
  }).join(""):end?sideResults:'<h2>'+actor+'’s hand</h2><div class="hand">'+holding+'</div>'+
    (playing?'<p class="note">Shaded cards unavailable</p>':"");
  if(meld)$("holding").innerHTML='<h2>Partnership meld</h2>'+teamName.map((name,i)=>
    '<div class="team t'+i+'"><span>'+name+'</span><b>'+(f.melds[i]+f.melds[i+2])+'</b></div>').join("");
  $("estimate").hidden=meld||!!dealt||end||!f.expected;
  $("estimate").innerHTML=!end&&f.expected?'<b>'+seats[f.seat^2]+'’s cards before the move</b><table><thead><tr><th aria-label="Card counts"></th>'+
    suits.map((s,i)=>'<th aria-label="'+suitNames[i]+'" class="'+([1,2].includes(i)?"red":"")+'">'+s+'</th>').join("")+'</tr></thead><tbody>'+
    '<tr><td>Predicted</td>'+f.expected.map(x=>"<td>"+x.toFixed(1)+"</td>").join("")+'</tr><tr><td>Actual</td>'+
    f.actual.map(x=>"<td>"+x+"</td>").join("")+'</tr></tbody></table>':"";
  $("more").innerHTML='<div>Dealer · '+seats[g.dealer]+'</div><div>'+auction.map(([s,a])=>seats[s]+" "+bid(a)).join(" · ")+'</div>'+
    (f.phase==="Play"?f.shown.map((a,s)=>'<div>'+seats[s]+' ('+f.melds[s]+') '+cards(a)+'</div>').join(""):"")+
    '<div>'+actor+' sent '+cards(f.sent)+' · Received '+cards(f.received)+'</div>';
}
function signedScore(n){return n>0?"+"+n:String(n);}
function pause(){clearTimeout(timer);timer=null;$("play").textContent="Play";}
function jump(to){pause();go(to);}
function advance(){
  timer=setTimeout(()=>{
    go(index+1);
    if(timer)advance();
  },$("stage").selectedOptions[0]?.text==="Meld"?4500:linger?2450:1000);
}
function describeMatch(){
  showMatchup($("matchup"),data.config.plan.history_trial?.population&&
    populationMatch(panel.rows[match].name.slice(3),run));
}
function switchMatch(i){
  if(!games)return;
  match=i;
  preferredOpponent=panel.rows[i].name;
  describeMatch();
  $("deal").value="";
  startHand();
}
$("filters").onclick=()=>{
  const button=$("filters");
  button.setAttribute("aria-expanded",button.getAttribute("aria-expanded")!=="true");
};
$("opponent").onchange=e=>switchMatch(Number(e.target.value));
$("cp").onchange=selectPanel;
$("run").onchange=()=>location.search="?run="+$("run").value;
$("side").onchange=()=>startHand();
$("deal").onchange=()=>startHand();
$("stage").onchange=e=>jump(Number(e.target.value));
$("slider").oninput=e=>jump(Number(e.target.value));
$("back").onclick=()=>jump(index-1);
$("next").onclick=()=>jump(index+1);
$("end").onclick=()=>jump(Infinity);
$("play").onclick=()=>{
  if(timer)return pause();
  if(index===current().frames.length)go(0);
  pin();$("play").textContent="Pause";advance();
};
poll();setInterval(()=>{if(!timer&&!document.hidden)poll();},5000);
