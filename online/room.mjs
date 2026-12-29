import {act,advance,legal,replay,reveal,sorted,start,valid,winner} from "./game.mjs";
import {observe,remember} from "./features.mjs";

export const models=[["best","Echo","Echo","#794"],["pop-best","Pop","Pop","#49"]];
const model=k=>models.find(([id])=>id===k);
const seats=[0,1,2,3];
export class Invalid extends Error{}
function check(ok,message="That action is unavailable."){
  if(!ok)throw new Invalid(message);
}
function player(name){
  check(typeof name==="string"&&/^[\p{L}\p{N} .'-]{1,16}$/u.test(name)&&/[\p{L}\p{N}]/u.test(name),"Enter a name of 1–16 characters.");
  return name.trim();
}
export function create(code,who,body){
  check(["create","solo","watch"].includes(body.op)&&model(body.model));
  const r={code,host:who,private:body.op!=="create",rev:0,default:body.model,
    owners:seats.map(()=>null),names:seats.map(()=>""),overrides:seats.map(()=>""),
    ready:[],speed:1,paused:false,round:0,undoSince:0,g:null};
  if(body.op==="solo"&&body.clientPaced===true)r.clientPaced=true;
  if(body.op!=="watch"){r.owners[2]=who;r.names[2]=player(body.name);}
  if(r.private)r.g=start();
  return r;
}
export class Table{
  constructor(data,infer){
    this.r=data;
    this.infer=infer;
    this.rebuild(false);
  }
  rebuild(undo){
    this.memory=[];
    const r=this.r;
    if(r.g)r.g=replay(r.g,(h,before)=>this.memory.push(remember(h,before)),undo);
  }
  automatic(){
    const {g,owners}=this.r;
    if(!g)return false;
    if(["Result","Meld"].includes(g.h.phase))return !g.done&&!owners.some(Boolean);
    return g.h.phase==="Trick"||!owners[g.h.seat];
  }
  delay(){
    if(this.r.clientPaced)return 0;
    const h=this.r.g.h;
    return ({Trick:2100,Meld:3600,Result:3200,Return:1100}[h.phase]||830)/this.r.speed;
  }
  async choice(){
    const {g,overrides,default:key}=this.r;
    const allowed=legal(g.h);
    if(allowed.length===1)return allowed;
    return this.infer(overrides[g.h.seat]||key,observe(g,this.memory));
  }
  play(cards,human=false){
    const {g}=this.r;
    act(g,cards,human);
    if(g.h.delta){
      this.memory.push(remember(g.h,g.path[g.count-1]));
      if(g.done)this.r.resultNames=this.r.names.slice();
    }
    this.r.ready=[];
  }
  next(){
    advance(this.r.g);
    this.r.ready=[];
  }
  async tick(){
    check(this.automatic());
    if(reveal(this.r.g.h))this.next();
    else this.play(await this.choice());
  }
  gate(){
    const r=this.r;
    return [r.g.count,r.g.h.phase,r.round];
  }
  async command(who,b){
    const r=this.r,{op,seat:s}=b,g=r.g,h=g?.h,host=r.host===who;
    const gate=h&&["Meld","Result"].includes(h.phase)&&!g.done;
    const same=op==="ready"&&gate&&JSON.stringify(b.gate)===JSON.stringify(this.gate());
    if(op==="leave"||op==="close"){
      if(op==="close"){check(host);return "close";}
      if(!host&&!r.owners.includes(who))return "leave";
      for(const i of seats)if(r.owners[i]===who){r.owners[i]=null;r.names[i]="";}
      if(host)r.host=r.owners.find(Boolean);
      if(!r.host)return "close";
      r.ready=r.ready.filter(id=>id!==who);
      if(gate&&r.owners.every(id=>!id||r.ready.includes(id)))this.next();
      r.rev++;
      return "leave";
    }
    if(op==="undo"){
      check(host&&r.private&&g&&r.owners[2]===who&&g.moves.some(a=>a[0]));
      check(Number.isInteger(b.rev)&&b.rev>=r.undoSince&&b.rev<=r.rev);
      this.rebuild(true);
      r.ready=[];r.round=r.undoSince=++r.rev;
      return;
    }
    check(same||b.rev===r.rev,"Table updated. Check the current turn.");
    if(["claim","rename","release","replace"].includes(op)||(op==="model"&&s!==undefined))check(seats.includes(s));
    if(!g){
      if(op==="claim"){
        check(!r.owners[s],"Seat taken.");
        r.names[s]=player(b.name);r.owners[s]=who;
      }else if(op==="rename"){
        check(r.owners[s]===who);r.names[s]=player(b.name);
      }else if(op==="release"){
        check(host||r.owners[s]===who);r.names[s]="";r.owners[s]=null;
      }else if(op==="model"){
        check(host&&(model(b.model)||(s!==undefined&&b.model==="")));
        if(s===undefined)r.default=b.model;else r.overrides[s]=b.model;
      }else{
        check(host&&op==="start");
        r.g=start();r.round=r.rev+1;r.ready=[];r.paused=false;this.memory=[];
      }
    }else if(op==="move"){
      check(!reveal(h)&&r.owners[h.seat]===who,"Wait for your turn.");
      check(valid(h,b.cards),"Choose a legal move.");
      this.play(b.cards,true);r.undoSince=r.rev+1;
    }else if(op==="ready"){
      check(same&&r.owners.includes(who)&&!r.ready.includes(who));
      r.ready.push(who);
      if(r.owners.every(id=>!id||r.ready.includes(id)))this.next();
    }else{
      check(host);
      if(op==="replace"){
        check(r.owners[s]&&r.owners[s]!==who&&!g.done);
        r.owners[s]=null;r.names[s]="";
        if(gate&&r.owners.every(id=>!id||r.ready.includes(id)))this.next();
      }else if(op==="lobby"){
        check(g.done&&h.phase==="Result"&&!r.private);r.g=null;this.memory=[];
      }else if(op==="pause")r.paused=!r.paused;
      else if(op==="speed"){check([1,2,4].includes(b.speed));r.speed=b.speed;}
      else if(op==="step")await this.tick();
      else if(op==="skip"){
        check(r.private&&this.automatic()&&!["Meld","Result"].includes(h.phase));
        // Bound inference calls per event. The client continues a watch skip if needed.
        for(let i=0;i<36&&this.automatic()&&!["Meld","Result"].includes(h.phase);i++)await this.tick();
      }else check(false);
    }
    r.rev++;
  }
  view(who){
    const r=this.r,g=r.g,mine=seats.filter(i=>r.owners[i]===who);
    const state={code:r.code,rev:r.rev,host:r.host===who,mine,names:r.names,private:r.private,
      default:r.default,overrides:r.overrides};
    if(!g)return {...state,phase:"Lobby"};
    const h=g.h,active=reveal(h)?null:h.seat,seat=mine.length===1?mine[0]:mine.includes(active)?active:null;
    const bots=r.overrides.map(k=>model(k||r.default));
    const ended=h.phase==="Result"&&g.done;
    Object.assign(state,{phase:h.phase,seat,active,botNames:bots.map(m=>m[1]),checkpoints:bots.map(m=>+m[3].slice(1)),
      paused:r.paused,speed:r.speed,automatic:this.automatic(),ready:r.ready.includes(who),ended,
      winner:ended?g.winner:null,handNo:g.count+(h.delta?0:1),dealer:h.dealer,scores:g.scores,
      delta:h.phase==="Result"?h.delta:null,bid:h.bid,bidder:h.bidder,trump:h.trump,auction:h.log.slice(0,4),
      points:h.points,tricks:h.tricks,melds:h.melds,shown:h.shown,trick:h.phase==="Trick"?h.last:h.trick,
      last:h.last,trickWinner:h.last.length?winner(h.last,h.trump):null});
    if(ended)Object.assign(state,{scorePath:g.path,resultNames:r.resultNames});
    if(["Meld","Result"].includes(h.phase))state.gate=this.gate();
    if(r.private&&mine.length)state.canUndo=g.moves.some(a=>a[0]);
    if(r.clientPaced)state.clientPaced=true;
    if(seat!==null)Object.assign(state,{hand:h.hands[seat],sent:sorted(h.sent[seat]),received:sorted(h.sent[seat^2]),
      legal:seat===active?legal(h):[]});
    return state;
  }
}
