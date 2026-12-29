import {seats,seatLabels,suits,suitNames,card,cardName,tile,meldTable,setupTheme,bidResult} from "./cards.js";
setupTheme();
const online=document.documentElement.hasAttribute("data-online")?await import("./online.js"):null;

const $=id=>document.getElementById(id);
const defaultBot="pop-best";
let models=online?[[defaultBot,"Pop","Pop","Best"]]:[["best","Echo · Best","Echo","Best"]];
const modelLabel=key=>models.find(([k])=>k===key)?.[2]||"Unavailable";
const botName=(r,i)=>r.botNames?.[i]||"Echo";
const botIcon='<svg class="botIcon" role="img" aria-label="Bot" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5">'+
  '<rect x="2" y="4" width="12" height="10" rx="3"/><path d="M8 1v3M6 8v3m4-3v3M0 8v2m16-2v2"/></svg>';
const escape=text=>String(text).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const options=(list,value)=>list.map(([v,label])=>'<option value="'+escape(v)+'"'+(v===value?' selected':'')+'>'+escape(label)+'</option>').join("");
function picker(key,seat=null,disabled=false){
  const title=seat===null?"":seats[seat]+" ";
  const families=[...new Set(models.map(m=>m[2]))].map(name=>[name,name]);
  if(seat!==null)families.unshift(["","Default"]);
  const selected=models.find(m=>m[0]===key);
  const family=key?selected?.[2]:"";
  if(key&&!selected)families.unshift(["missing","Unavailable"]);
  const choices=family?models.filter(m=>m[2]===family).map(m=>[m[0],m[3]]):
    [["",key?"Unavailable":modelLabel(state.default)]];
  const field=(label,kind,list,value,off)=>{
    const select='<select data-picker="'+kind+'" aria-label="'+title+label+'"'+
      (off?' disabled':'')+'>'+options(list,value)+'</select>';
    return seat===null?'<label>'+label+select+'</label>':select;
  };
  if(online)return field("Bot model","family",families,family??"missing",disabled);
  return field("Bot model","family",families,family??"missing",disabled)+
    field("Checkpoint","checkpoint",choices,key,disabled||!family);
}
function pickerKey(el){
  if(el.dataset.picker==="checkpoint")return el.value;
  return models.find(m=>m[2]===el.value)?.[0]??"";
}
const homeKey=()=>online?pickerKey($("homeBot").querySelector("select")):
  $("homeBot").querySelector('[data-picker="checkpoint"]')?.value||models[0][0];
function selectBot(value){
  $("homeBot").innerHTML=picker(value);
}
async function refreshModels(preferred){
  try{
    const res=await fetch("/play-models");
    if(!res.ok)return;
    const next=await res.json();
    if(!next.length||next[0].length<4)return;
    const current=preferred??homeKey();
    models=next;
    selectBot(models.some(([k])=>k===current)?current:models[0][0]);
    if(state?.phase==="Lobby")lobby(state);
  }catch{ /* Keep the current choices while reconnecting. */ }
}
const button=(label,op,extra="",cls="")=>'<button class="'+cls+'" data-op="'+op+'" '+extra+'>'+label+'</button>';
const bid=a=>a===28?"Pass":250+(a-29)*25;
const signed=x=>x>0?"+"+x:x;
let state=null, code=location.hash.slice(1).toUpperCase(), key, timer, generation=0;
let picked=[], editing, revealed=false, queue=Promise.resolve();
let preview=null;

function newKey(){
  return Array.from(crypto.getRandomValues(new Uint8Array(24)),v=>v.toString(16).padStart(2,"0")).join("");
}
function notice(msg){
  $("notice").hidden=!msg;
  $("notice").textContent=msg;
}
function home(){
  preview=null;
  online?.disconnect();
  generation++;
  clearTimeout(timer);
  state=null;
  code="";
  history.replaceState(null,"","/play");
  document.querySelectorAll("dialog[open]").forEach(d=>d.close());
  $("home").hidden=false;
  $("room").hidden=$("leave").hidden=true;
  refreshModels();
}
function send(op,fields={}){
  if(online){
    if(op==="skip")$("skip").disabled=true;
    return online.send({op,rev:state?.rev,gate:op==="ready"?state.gate:undefined,...fields});
  }
  const turn=generation, clickedRev=state?.rev, gate=op==="ready"?state.gate:undefined;
  queue=queue.then(async()=>{
    if(turn!==generation)return;
    // Speed applies to the whole table even if a queued poll just advanced it.
    const rev=op==="speed"?state?.rev:clickedRev;
    clearTimeout(timer);
    try{
      const res=await fetch("/play-api",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({op,code,key,rev,gate,...fields})});
      if(!res.ok)throw Error();
      const r=await res.json();
      if(turn!==generation)return;
      if(r.error){
        rollback();
        if(op==="speed")$("speed").value=state.speed;
        if(!state||r.error.startsWith("Room closed"))home();
        else if(state.phase==="Lobby"){recoverLobby();refreshModels();}
        notice(r.error);
        return;
      }
      if(r.closed){home();notice("");return;}
      if(r.unchanged){
        if($("notice").textContent==="Connection lost. Retrying…")notice("");
        return;
      }
      notice("");
      if(!state){
        code=r.code;
        localStorage.setItem("pin.room."+code,key);
        history.replaceState(null,"","/play#"+code);
      }
      if(op==="undo"||state?.active!==r.active||state?.phase!==r.phase||state?.seat!==r.seat){
        picked=[];
        revealed=false;
      }
      if(r.speed!==undefined&&r.speed!==state?.speed&&Number($("speed").value)!==r.speed){
        $("speed").value=r.speed;
      }
      state=r;
      // Playback settings don't change the turn. Leave any pending bid intact.
      if(op==="speed"||op==="pause")playback(r);
      else render();
    }catch(error){
      rollback();
      console.error(error);
      if(op==="speed")$("speed").value=state.speed;
      if(op==="model"&&state?.phase==="Lobby")recoverLobby();
      notice(code?"Connection lost. Retrying…":"Connection lost. Try again.");
    }finally{
      if(turn===generation&&code)timer=setTimeout(()=>send("sync"),
        state?.phase==="Lobby"?950:state?.speed>1?150:330);
    }
  });
}

function recoverLobby(){
  // A lost reply may or may not have committed. Require a full sync before Start.
  state.rev=undefined;
  lobby(state);
  $("start").disabled=true;
}

function enter(op,roomCode="",model=homeKey()){
  generation++;
  code=roomCode;
  const name=$("name").value.trim()||"Player";
  localStorage.setItem("pin.name",name);
  if(online)return online.connect({op,code,name,model},receive,notice);
  key=code&&localStorage.getItem("pin.room."+code)||newKey();
  send(op,{name,model});
}
function receive(r){
  if(r.offline){rollback();return;}
  if(r.closed){home();notice(r.error||"");return;}
  if(r.hint){
    if(state?.rev===r.rev){state.suggestion=r.hint;showHints();}
    return;
  }
  if(r.error){
    rollback();
    if(r.refresh)receive(r.refresh);
    if(!state)home();
    notice(r.error);
    return;
  }
  notice("");
  if(!state){
    code=r.code;
    history.replaceState(null,"","/#"+code);
  }
  if(r.reply==="undo"||state?.active!==r.active||state?.phase!==r.phase||state?.seat!==r.seat){
    picked=[];revealed=false;
  }
  if(r.speed!==undefined&&Number($("speed").value)!==r.speed)$("speed").value=r.speed;
  if(preview&&r.playbackOnly&&r.rev===state.rev){
    state.speed=r.speed;
    state.paused=r.paused;
    playback({...preview,paused:r.paused});
    return;
  }
  const settings=state&&r.phase===state.phase&&r.active===state.active&&
    r.seat===state.seat&&r.playbackOnly;
  if(settings&&state.suggestion)r.suggestion=state.suggestion;
  state=r;
  if(settings&&!preview){playback(r);showHints();}else render();
  if(r.reply==="skip"&&r.automatic&&!["Meld","Result"].includes(r.phase))send("skip");
}
function share(id){
  if(online)return online.share($(id),code,button);
  const url=state.invite||location.href;
  $(id).innerHTML='<h2>Invite players</h2>'+
    (state.invite?'<img class="qr" alt="Scan to join" src="/invite/'+code+'.svg">':'')+
    (id==="share"?"":'<b class="roomCode">'+code+'</b>')+
    '<div class="copy"><input aria-label="Invitation link" readonly value="'+escape(url)+'">'+button("Copy","copy")+'</div>'+
    '<p class="note">'+(state.invite?"Same home network":"This computer only")+'</p>';
}
function render(){
  const r=state;
  const previous=preview;
  preview=null;
  $("home").hidden=true;
  $("room").hidden=$("leave").hidden=false;
  $("leave").textContent=r.private?"New game":"Leave";
  $("heading").closest(".roomBar").hidden=r.private;
  $("heading").textContent="Room "+code;
  $("role").textContent=r.mine.length?r.mine.map(i=>seats[i]).join(" + "):r.host?"Host":"Spectator";
  $("invite").hidden=r.private||r.phase==="Lobby";
  $("closeRoom").hidden=!r.host||r.private;
  $("game").hidden=r.phase==="Lobby";
  $("lobby").hidden=r.phase!=="Lobby";
  if(r.phase==="Lobby")lobby(r);
  else table(r,previous);
}
function lobby(r){
  const focused=document.activeElement;
  const group=focused.closest("#lobby .picker");
  const control=focused.dataset.picker;
  $("defaultBot").innerHTML=picker(r.default,null,!r.host);
  $("start").hidden=!r.host;
  $("start").disabled=r.rev===undefined||[r.default,...r.overrides].some(key=>key&&!models.some(m=>m[0]===key));
  if(r.host&&models.some(m=>m[0]===r.default))selectBot(r.default);
  $("hint").textContent=r.host?"Bots fill open seats.":"Waiting for the host";
  $("chairs").innerHTML=seats.map((seat,i)=>{
    const mine=r.mine.includes(i), name=r.names[i], attr='data-seat="'+i+'"';
    const named=name&&name!=="Player";
    return '<div class="chair t'+i%2+'"><b>'+escape(named?name:seat)+'</b><span class="who">'+
      (name?(named?seat:"Player")+(mine?" · You":""):r.host?"":escape(modelLabel(r.overrides[i]||r.default)))+'</span>'+
      (r.host&&(!name||r.overrides[i])?'<div class="picker" '+attr+'>'+picker(r.overrides[i],i)+'</div>':"")+
      (!name?button("Take seat","claim",attr):mine?button("Rename","rename",attr):"")+
      (name&&(mine||r.host)?button("Release","release",attr):"")+'</div>';
  }).join("");
  if(group&&control){
    const target=group.id?"#defaultBot":'#chairs .picker[data-seat="'+group.dataset.seat+'"]';
    document.querySelector(target+' [data-picker="'+control+'"]')?.focus({preventScroll:true});
  }
  share("share");
}
function table(r,previous){
  const final=r.ended&&!!r.scorePath;
  $("finalScore").hidden=!final;
  if(final)import("./score.js").then(({resultOf,renderScore})=>{
    if(state===r)renderScore($("finalScore"),resultOf(r),false,r.invite?.split("#")[0]);
  });
  const mine=r.mine.includes(r.active), exchange=["Send","Return"].includes(r.phase);
  const open=mine&&(r.mine.length===1||revealed);
  const names=seatLabels(r.names), labels=names.map(escape);
  const teams=[0,1].map(i=>names[i]+" + "+names[i+2]);
  const totals=[0,1].map(i=>r.melds[i]+r.melds[i+2]);
  const showing=r.phase==="Meld";
  const result=r.phase==="Result";
  const trick=r.phase==="Trick";
  const win=trick?r.trickWinner:null;
  $("number").textContent="Hand "+r.handNo;
  $("contract").textContent=r.phase==="Auction"||r.bidder==null?"":names[r.bidder]+" · "+r.bid+(r.trump==null?"":" "+suits[r.trump]);
  $("scoreboard").innerHTML=teams.map((name,i)=>{
    const won=trick&&win%2===i||result&&r.winner===i;
    const info=showing?totals[i]+" meld":result||trick||r.phase==="Play"?
      r.points[i]+" pts + "+(result&&!r.tricks[i]?0:totals[i])+" meld":"";
    return '<div class="team t'+i+(won?" winning":"")+'"><span>'+escape(name)+
      (info?'<small>'+info+'</small>':"")+'</span><b>'+r.scores[i].toLocaleString("en-US")+'</b></div>';
  }).join("");
  const seatsHTML=labels.map((label,s)=>{
    const meta=r.names[s]?(r.mine.length===1&&r.mine[0]===s?"You":""):
      '<span>'+botIcon+escape(botName(r,s))+'</span>';
    const subtitle=meta+(s===r.dealer?'<span class="dealerChip" role="img" aria-label="Dealer" title="Dealer">D</span>':"");
    return '<div class="seat pos'+s+' t'+s%2+(s===win?' winner':s===r.active?' actor':'')+'"><b>'+label+'</b>'+
      (subtitle?'<small>'+subtitle+'</small>':"")+'</div>';
  }).join("");
  let content="";
  if(result){
    const title=r.ended?(r.winner==null?"Time limit":teams[r.winner]+" win"):bidResult(r.bidder,r.delta,names);
    content='<div class="endResult"><strong>'+escape(title)+'</strong>'+teams.map((name,i)=>'<div>'+escape(name)+' <b>'+signed(r.delta[i])+'</b></div>').join("")+'</div>';
  }else if(r.phase==="Auction"){
    content=r.auction.map(([s,a])=>'<div class="played pos'+s+' call">'+bid(a)+'</div>').join("");
  }else if(exchange){
    const from=r.active, to=from^2;
    const suit=suitNames[r.trump];
    const description=suit+" are trump. "+labels[from]+(r.phase==="Send"?" passes to ":" returns to ")+labels[to]+".";
    content='<div class="passCue" role="img" aria-label="'+description+'">'+
      '<span class="passSuit'+(r.trump===1||r.trump===2?' red':'')+'">'+suits[r.trump]+'</span>'+
      '<span class="passName">'+suit+'</span>'+
      '<svg class="passArrow to'+to+'" aria-hidden="true" viewBox="0 0 48 20">'+
      '<path d="M2 10H45M36 2l9 8-9 8"/></svg></div>';
  }else{
    const last=r.trick.at(-1);
    const confirmed=previous&&last?.[0]===previous.seat&&last[1]===previous.trick.at(-1)[1];
    content=r.trick.map(([s,c],i)=>'<div class="played pos'+s+(s===win?' winner':'')+(i===r.trick.length-1&&!confirmed?' just':'')+'"><span class="sr">'+labels[s]+', play '+(i+1)+'</span>'+tile(c)+'<small aria-hidden="true">'+(i+1)+'</small></div>').join("");
  }
  $("table").innerHTML=showing?meldTable(r.shown,r.melds,labels):'<div class="surface">'+seatsHTML+content+'</div>';
  const trickNum=r.tricks[0]+r.tricks[1];
  const prompt={Auction:"Your bid",Trump:"Choose trump",Send:"Select four to pass",Return:"Select four to return",Play:"Your play"};
  $("turn").textContent=final?(r.winner==null?"Hand limit":teams[r.winner]+" win"):
    showing?"Meld":result?(r.ended?"Game over":"Hand complete"):
    trick?names[win]+" wins trick "+trickNum:open?prompt[r.phase]:
    r===preview?"Trick "+(trickNum+1):
    mine?"Pass to "+names[r.active]:names[r.active]+" · "+(r.phase==="Play"?"Trick "+(trickNum+1):r.phase);
  let actions="";
  if(result||showing){
    if(r.ended){
      if(r.host)actions=r.private?button("Play again","again","","primary"):button("Back to lobby","lobby","","primary");
    }else if(r.mine.length){
      actions=r.ready?"Waiting for players":button(result?"Next hand":"Continue","ready","","primary");
    }
  }else if(mine&&!open)actions=button("Show hand","reveal","","primary");
  else if(open){
    if(r.phase==="Auction"){
      const bids=r.legal.filter(a=>a!==28);
      if(bids.length)actions='<select id="bid" aria-label="Bid amount">'+options(bids.map(a=>[a,bid(a)]),bids[0])+'</select>'+button("Bid","bid","","primary");
      if(r.legal.includes(28))actions+=button("Pass","pass");
    }
    if(r.phase==="Trump")actions=suits.map((s,i)=>button(s,"trump",'aria-label="'+suitNames[i]+'" data-suit="'+i+'"',"trump"+(i===1||i===2?" red":""))).join("");
    if(exchange)actions=button(r.phase==="Send"?"Pass four":"Return four","give",'id="give" disabled',"primary");
  }
  $("actions").innerHTML=actions;
  const showHand=r.hand?.length&&(r.mine.length===1||open);
  $("cards").innerHTML=showHand?'<div class="rack">'+r.hand.map((c,i)=>{
    const valid=open&&r.legal.includes(c);
    const cls=open&&r.phase==="Play"&&!valid?"dim":"";
    return valid?button(tile(c),"card",'data-index="'+i+'" aria-label="'+cardName(c)+'"'+(exchange?' aria-pressed="false"':"")):tile(c,cls);
  }).join("")+'</div>':"";
  if(exchange&&open)highlight();
  if(r===preview)$("echoBid").hidden=true;
  else showHints();
  const line=(a,b)=>'<div class="line"><span>'+a+'</span><b>'+b+'</b></div>';
  const expanded=new Set([...$("details").querySelectorAll("details[open]")].map(el=>el.querySelector("summary").textContent));
  const extra=r.host?r.names.map((name,i)=>name&&!r.mine.includes(i)?button(labels[i]+" → "+escape(botName(r,i)),"replace",'data-seat="'+i+'"',"tiny"):"").filter(Boolean).join(" "):"";
  $("details").innerHTML=(final?'<h3>Last hand · '+escape($("contract").textContent)+'</h3>':"")+
    (r.phase==="Auction"?"":'<details><summary>Auction</summary>'+r.auction.map(([i,a])=>line(labels[i],bid(a))).join("")+'</details>')+
    (final?teams.map((team,i)=>line(escape(team),signed(r.delta[i]))).join(""):"")+
    (r.last.length&&!trick?'<details><summary>Last trick</summary>'+r.last.map(([s,c])=>line(labels[s],card(c)+(s===r.trickWinner?" ✓":""))).join("")+'</details>':"")+
    (showHand&&(r.received.length||r.sent.length)?'<details><summary>Exchange</summary>'+
      (r.received.length?line("Received",r.received.map(card).join(" ")):"")+
      (r.sent.length?line("Sent",r.sent.map(card).join(" ")):"")+"</details>":"")+
    (!showing&&["Play","Trick","Result"].includes(r.phase)?'<details><summary>Meld</summary>'+r.shown.map((a,s)=>line(labels[s]+" · "+r.melds[s],a.map(card).join(" "))).join("")+'</details>':"")+
    (extra&&!r.ended?'<details><summary>Replace player</summary>'+extra+'</details>':"");
  for(const panel of $("details").querySelectorAll("details")){
    panel.open=expanded.has(panel.querySelector("summary").textContent);
  }
  playback(r);
}
function playback(r){
  $("undo").hidden=r.canUndo===undefined;
  $("undo").disabled=!r.canUndo;
  $("botTools").hidden=!r.host||(r.ended&&!r.canUndo);
  $("playback").hidden=!r.host||r.ended;
  $("pause").textContent=r.paused?"Resume":"Pause";
  $("step").disabled=!r.automatic;
  $("skip").hidden=!r.private;
  $("skip").disabled=!r.automatic||r.phase==="Result"||r.phase==="Meld";
  $("skip").textContent=r.mine.length?"My turn":"Skip ahead";
}

function highlight(){
  $("cards").querySelectorAll("button").forEach(b=>{
    const on=picked.includes(Number(b.dataset.index));
    b.setAttribute("aria-pressed",String(on));
    b.firstElementChild.classList.toggle("pick",on);
  });
  $("give").disabled=picked.length!==4;
  $("give").textContent=(state.phase==="Send"?"Pass":"Return")+" "+picked.length+"/4";
}
function hintKey(){
  return state.mine.length===1?"pin.hints":"pin.hints."+state.code+"."+state.seat;
}
function showHints(){
  if(preview)return;
  const r=state, toggle=$("echoHints");
  const advisor=botName(r,r.seat);
  $("hintLabel").textContent=advisor+" hints";
  // A single player can opt in between hands. A shared screen needs a revealed seat.
  toggle.hidden=r.ended||!(r.mine.length===1||(revealed&&r.mine.includes(r.active)));
  const enabled=!toggle.hidden&&localStorage.getItem(hintKey())==="on";
  toggle.setAttribute("aria-pressed",String(enabled));
  toggle.firstElementChild.textContent=enabled?"★":"☆";
  if(online&&enabled&&r.legal?.length&&!r.suggestion&&!r.requested){
    r.requested=true;
    send("hint");
  }
  const remaining=enabled&&r.suggestion?r.suggestion.slice():[];
  $("echoBid").hidden=!remaining.length||r.phase!=="Auction";
  $("echoBid").textContent=$("echoBid").hidden?"":advisor+" · "+bid(remaining[0]);
  const buttons=[...document.querySelectorAll("#cards button, #actions .trump")];
  // A selected duplicate already fills one slot in the recommended packet.
  const selected=b=>Number(picked.includes(Number(b.dataset.index)));
  for(const b of buttons.sort((a,b)=>selected(b)-selected(a))){
    const trump=b.dataset.suit!==undefined;
    const c=trump?24+Number(b.dataset.suit):r.hand[Number(b.dataset.index)];
    const i=remaining.indexOf(c);
    if(i>=0)remaining.splice(i,1);
    b.classList.toggle("echoPick",i>=0);
    const label=trump?suitNames[c-24]:cardName(c);
    b.setAttribute("aria-label",label+(i>=0?" · "+advisor+" suggests":""));
  }
}
$("echoHints").onclick=()=>{
  localStorage.setItem(hintKey(),$("echoHints").getAttribute("aria-pressed")==="true"?"off":"on");
  showHints();
};
function move(cards){send("move",{cards});}
function rollback(){
  if(!preview)return;
  preview=null;
  render();
}
function playCard(index){
  if(preview)return;
  const r=state,card=r.hand[index];
  if(!r.legal.includes(card)||send("move",{cards:[card]})===false)return;
  if(!r.private||r.mine.length!==1)return;
  // Predict only our own visible card. Scores, winners and legal moves wait
  // for the server. Keep the accepted state intact for rejection or rejoin.
  preview={...r,hand:r.hand.filter((_,i)=>i!==index),legal:[],
    trick:[...r.trick,[r.seat,card]],active:null,automatic:false,canUndo:false};
  table(preview);
}
document.addEventListener("click",async e=>{
  const b=e.target.closest("[data-op]");
  if(!b)return;
  const op=b.dataset.op, seat=Number(b.dataset.seat);
  switch(op){
    case "copy":{
      const input=b.previousElementSibling;
      input.select();
      try{await navigator.clipboard.writeText(input.value);b.textContent="Copied";}
      catch{b.textContent=document.execCommand("copy")?"Copied":"Select link";}
      break;
    }
    case "claim":case "rename":
      editing={op,seat};
      $("nameTitle").textContent=seats[seat];
      $("nickname").value=op==="rename"?state.names[seat]:state.mine.length?"":$("name").value;
      $("naming").showModal();
      $("nickname").select();
      break;
    case "replace":case "release":
      if(state.mine.includes(seat)||confirm("Remove "+state.names[seat]+" from "+seats[seat]+"?"))send(op,{seat});
      break;
    case "reveal":revealed=true;render();break;
    case "card":{
      const i=Number(b.dataset.index);
      if(state.phase==="Play")playCard(i);
      else{
        if(picked.includes(i))picked=picked.filter(j=>j!==i);
        else if(picked.length<4)picked.push(i);
        highlight();
        showHints();
      }
      break;
    }
    case "bid":move([Number($("bid").value)]);break;
    case "pass":move([28]);break;
    case "trump":move([24+Number(b.dataset.suit)]);break;
    case "give":move(picked.map(i=>state.hand[i]));break;
    case "again":{
      const mode=state.mine.length?"solo":"watch";
      const model=state.default;
      await refreshModels();
      if(!models.some(([k])=>k===model)){
        notice("Checkpoint retired. Choose New game to switch models.");
        break;
      }
      selectBot(model);
      await send("close");
      if(!state)enter(mode,"",model);
      break;
    }
    default:send(op);
  }
});
$("nameForm").onsubmit=e=>{
  e.preventDefault();
  $("naming").close();
  send(editing.op,{seat:editing.seat,name:$("nickname").value});
};
$("room").onchange=e=>{
  const el=e.target;
  if(el.id==="speed")send("speed",{speed:Number(el.value)});
  if(!el.dataset.picker)return;
  const group=el.closest(".picker");
  const model=pickerKey(el);
  const seat=group.dataset.seat;
  $("start").disabled=true;
  send("model",seat===undefined?{model}:{seat:Number(seat),model});
};
$("name").value=localStorage.getItem("pin.name")||"";
$("homeBot").onchange=e=>{
  selectBot(pickerKey(e.target));
  $("homeBot").querySelector('[data-picker="'+e.target.dataset.picker+'"]').focus({preventScroll:true});
};
await refreshModels(defaultBot);
if(!$("homeBot").querySelector("select"))selectBot(models[0][0]);
for(const op of ["create","solo","watch"])$(op).onclick=()=>enter(op);
$("join").onsubmit=e=>{e.preventDefault();enter("sync",$("code").value.trim().toUpperCase());};
$("start").onclick=()=>send("start");
$("invite").onclick=()=>{share("dialogShare");$("sharing").showModal();};
$("leave").onclick=()=>{
  if(state.private){
    if(state.ended||confirm("End this game?"))send("close");
  }else if(!state.mine.length&&!state.host||confirm("Leave the room? Bots will take your seats. Hosting passes to another player, or the room closes if empty."))send("leave");
};
$("closeRoom").onclick=()=>{if(confirm("Close this room for everyone?"))send("close");};
if(location.hash.startsWith("#score=")){
  const {readScore,renderScore}=await import("./score.js");
  const result=readScore(location.hash);
  if(result){
    $("home").hidden=true;
    $("sharedScore").hidden=false;
    renderScore($("sharedScore"),result,true);
  }else notice("Invalid score link.");
}else if(code)enter("sync",code);
