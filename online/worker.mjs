import {DurableObject} from "cloudflare:workers";
import wasm from "./dist/matvec.wasm";
import {policy} from "./policy.mjs";
import {Table,create,Invalid,models} from "./room.mjs";

const alphabet="ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const hex=bytes=>Array.from(bytes,c=>c.toString(16).padStart(2,"0")).join("");
const random=n=>crypto.getRandomValues(new Uint8Array(n));
const owner=async(code,token)=>hex(new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(code+":"+token))));
const idle=6*3600000;
const closed="Room closed or not found.";
const failure=e=>e instanceof Invalid?e.message:"Connection lost. Retrying…";
// Only project server-owned fields. Never log messages, views or seat credentials.
function roomEvent(event,r){
  return {event,roomCode:r.code,revision:r.rev,phase:r.g?.h.phase??"Lobby"};
}
function send(ws,data){
  try{ws.send(JSON.stringify(data));}catch{ /* Reconnect restores the latest revision. */ }
}

export class Bot extends DurableObject{
  async decide(key,input,roomCode){
    const path=key==="best"?"echo-794":"pop-49";
    if(!this.pending){
      this.pending=policy(wasm,async i=>{
        const res=await this.env.ASSETS.fetch("https://internal.invalid/"+path+"-"+i+".bin");
        if(!res.ok)throw Error("Weights unavailable");
        return res.arrayBuffer();
      }).catch(e=>{this.pending=null;console.error({event:"model_load_failed",model:path,roomCode});throw e;});
    }
    const run=await this.pending;
    clearTimeout(this.expiry);
    this.expiry=setTimeout(()=>{this.pending=null;},45000);
    return run(input);
  }
}

export class Room extends DurableObject{
  queue=Promise.resolve();
  serial(fn){
    const job=this.queue.then(fn);
    this.queue=job.catch(()=>{});
    return job;
  }
  make(data){
    return new Table(data,(key,x)=>this.env.BOTS.getByName(key).decide(key,x,data.code));
  }
  async load(){
    if(!this.table){
      const saved=await this.ctx.storage.get("room");
      if(saved)this.table=this.make(JSON.parse(saved));
    }
    return this.table;
  }
  async save(){
    const r=this.table.r;
    r.touched=Date.now();
    await this.ctx.storage.put("room",JSON.stringify(r));
    this.hint=null;
  }
  async open(code,who,body){
    return this.serial(async()=>{
      if(await this.load())return {error:"Try creating another room."};
      try{
        this.table=this.make(create(code,who,body));
        await this.ctx.storage.setAlarm(Date.now()+idle);
        await this.save();
        console.log(roomEvent("room_created",this.table.r));
        return {code};
      }catch(e){
        if(!(e instanceof Invalid))console.error({event:"room_open_failed",roomCode:code});
        this.table=null;return {error:failure(e)};
      }
    });
  }
  async remove(reason="room_closed"){
    clearTimeout(this.timer);
    clearTimeout(this.handoff);
    await this.ctx.storage.deleteAll();
    if(this.table)console.log(roomEvent(reason,this.table.r));
    this.table=this.hint=null;
    for(const ws of this.ctx.getWebSockets()){
      send(ws,{closed:true});
      try{ws.close(4004,closed);}catch{}
    }
  }
  async alarm(){
    await this.serial(async()=>{
      const t=await this.load();
      if(!t||t.r.touched+idle<=Date.now())return this.remove("room_expired");
      await this.ctx.storage.setAlarm(t.r.touched+idle);
    });
  }
  async fetch(request){
    return this.serial(async()=>{
      const who=request.headers.get("X-Seat-Token");
      const pair=new WebSocketPair(),ws=pair[1],t=await this.load();
      const sockets=this.ctx.getWebSockets();
      this.ctx.acceptWebSocket(ws);
      if(!t||!who||t.r.touched+idle<=Date.now()||(t.r.private&&t.r.host!==who)){
        ws.close(4004,closed);
      }else if(sockets.length>=20){
        ws.close(4008,"Room full.");
      }else{
        ws.serializeAttachment({who});
        send(ws,t.view(who));
        console.log(roomEvent("room_connected",t.r));
        this.checkHost();
        this.schedule();
      }
      return new Response(null,{status:101,webSocket:pair[0]});
    });
  }
  broadcast(sender,op){
    this.checkHost();
    for(const ws of this.ctx.getWebSockets()){
      const who=ws.deserializeAttachment()?.who;
      if(!who)continue;
      send(ws,{...this.table.view(who),reply:ws===sender?op:undefined,
        playbackOnly:op==="speed"||op==="pause"});
    }
  }
  successor(){
    const r=this.table?.r;
    if(!r||r.private)return;
    const connected=new Set(this.ctx.getWebSockets().filter(ws=>ws.readyState===1)
      .map(ws=>ws.deserializeAttachment()?.who));
    if(!connected.has(r.host))return r.owners.find(id=>id&&connected.has(id));
  }
  checkHost(){
    if(!this.successor()){
      clearTimeout(this.handoff);this.handoff=null;
    }else if(!this.handoff){
      this.handoff=setTimeout(()=>this.serial(async()=>{
        this.handoff=null;
        const next=this.successor();
        if(!next)return;
        // Transfer table controls only. The former host keeps their own seat.
        this.table.r.host=next;
        this.table.r.rev++;
        await this.save();
        console.log(roomEvent("host_transferred",this.table.r));
        this.broadcast();
      }),45000);
    }
  }
  schedule(retry=false){
    if(this.timer||!this.table?.automatic()||this.table.r.paused||!this.ctx.getWebSockets().length)return;
    const rev=this.table.r.rev;
    const roomCode=this.table.r.code;
    this.timer=setTimeout(()=>this.serial(async()=>{
      this.timer=null;
      try{
        const t=await this.load();
        if(!t||!this.ctx.getWebSockets().length)return;
        if(t.r.rev===rev&&!t.r.paused&&t.automatic()){
          await t.tick();
          t.r.rev++;
          await this.save();
          this.broadcast();
          this.failures=0;
        }
        this.schedule();
      }catch{
        this.failures=(this.failures||0)+1;
        console.warn({event:"bot_turn_failed",roomCode,revision:rev,attempt:this.failures});
        this.table=null;
        await this.load();
        if(this.failures<4)this.schedule(true);
        else{
          if(this.table){this.table.r.paused=true;this.table.r.rev++;await this.save();this.broadcast();}
          for(const ws of this.ctx.getWebSockets())send(ws,{error:"Bots paused. Tap Resume to retry."});
        }
      }
    }),retry?2000:this.table.delay());
  }
  async webSocketMessage(ws,msg){
    if(typeof msg!=="string"||msg.length>1024){ws.close(4002,"Invalid message");return;}
    // Per connection burst limit, including rejected messages.
    this.rates??=new WeakMap();
    const now=Date.now();
    let rate=this.rates.get(ws);
    if(!rate||now-rate.start>=10000){rate={start:now,n:0};this.rates.set(ws,rate);}
    if(++rate.n>100){ws.close(4008,"Too many actions.");return;}
    await this.serial(async()=>{
      const who=ws.deserializeAttachment()?.who;
      const t=await this.load();
      if(!t||!who||t.r.touched+idle<=now){ws.close(4004,closed);return;}
      let b;
      try{b=JSON.parse(msg);}catch{return;}
      if(!b||typeof b.op!=="string")return;
      try{
        if(b.op==="hint"){
          const view=t.view(who);
          if(view.rev!==b.rev||!view.legal?.length)return;
          this.hint??=await t.choice();
          send(ws,{hint:this.hint,rev:t.r.rev});
          return;
        }
        const action=await t.command(who,b);
        if(action==="close")return await this.remove();
        if(action==="leave"){
          ws.serializeAttachment(null);
          send(ws,{closed:true});ws.close(1000,"Left");
        }
        await this.save();
        if(b.op==="start")console.log(roomEvent("match_started",t.r));
        this.broadcast(ws,b.op);
        clearTimeout(this.timer);this.timer=null;this.failures=0;
        this.schedule();
      }catch(e){
        if(!(e instanceof Invalid)){
          console.error(roomEvent("room_action_failed",t.r));
          this.table=null;this.hint=null;await this.load();
        }
        send(ws,{error:e instanceof Invalid?e.message:"Action failed. Try again.",refresh:this.table?.view(who)});
        this.schedule();
      }
    });
  }
  async webSocketClose(ws,code){
    try{ws.close(code===1000?1000:4000,"Disconnected");}catch{}
    await this.serial(async()=>{
      const t=await this.load();
      if(t&&ws.deserializeAttachment()?.who)console.log(roomEvent("room_disconnected",t.r));
      this.checkHost();
    });
  }
  webSocketError(ws){return this.webSocketClose(ws,4000);}
}

const files=new Set(["/","/play","/play.js","/cards.js","/score.js","/play.css","/style.css","/online.js","/pace.js","/qr.js","/theme.js"]);
const json=data=>Response.json(data,{headers:{"Cache-Control":"no-store"}});
const missing=()=>new Response("Not found",{status:404});
export default {
  async fetch(req,env){
    const url=new URL(req.url),path=url.pathname;
    if(req.method==="GET"&&files.has(path)){
      // Reconstruct the asset URL from the allowlist, never forward arbitrary asset paths.
      const asset=path==="/play"?"/":path;
      const src=await env.ASSETS.fetch("https://internal.invalid"+asset);
      const res=new Response(src.body,src);
      res.headers.set("Content-Security-Policy","default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' wss://"+url.host+"; base-uri 'none'; form-action 'self'; frame-ancestors 'none'");
      res.headers.set("X-Content-Type-Options","nosniff");
      res.headers.set("Referrer-Policy","no-referrer");
      res.headers.set("Cache-Control","public, no-cache, no-transform");
      return res;
    }
    if(req.method==="GET"&&path==="/play-models")return json(models);
    if(req.headers.get("Origin")!==url.origin)return missing();
    const ip=req.headers.get("CF-Connecting-IP")||"local";
    const token=/(?:^|;\s*)__Host-pin=([0-9a-f]{64})(?:;|$)/.exec(req.headers.get("Cookie")||"")?.[1];
    if(path==="/session"&&req.method==="POST"&&req.headers.get("Content-Type")==="application/json"){
      if(!Number.isInteger(Number(req.headers.get("Content-Length")))||!req.headers.has("Content-Length")||Number(req.headers.get("Content-Length"))>1024)return missing();
      if(!(await env.OPENS.limit({key:ip})).success)return json({error:"Please wait a minute before joining another game."});
      const b=await req.json().catch(()=>null);
      if(!b||!["create","watch","solo","sync"].includes(b.op))return missing();
      const key=token||hex(random(32));
      let result={code:b.code};
      if(b.op!=="sync"){
        const code=Array.from(random(10),n=>alphabet[n%32]).join("");
        result=await env.ROOMS.getByName(code).open(code,await owner(code,key),b);
      }
      const res=json(result);
      if(!token)res.headers.append("Set-Cookie","__Host-pin="+key+"; Path=/; Secure; HttpOnly; SameSite=Strict; Max-Age=2592000");
      return res;
    }
    // Allow already-open tabs to reconnect using the original endpoint.
    const code=path==="/table"?url.searchParams.get("roomKey"):path.startsWith("/table/")?path.slice(7):null;
    if(token&&req.headers.get("Upgrade")?.toLowerCase()==="websocket"&&code&&/^[A-HJ-NP-Z2-9]{10}$/.test(code)){
      if(!(await env.SOCKETS.limit({key:ip})).success)return new Response(null,{status:429});
      return env.ROOMS.getByName(code).fetch("https://internal.invalid/",{headers:{Upgrade:"websocket","X-Seat-Token":await owner(code,token)}});
    }
    return missing();
  }
};
