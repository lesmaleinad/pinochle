import qrcode from "./qr.js";
import {playbackQueue} from "./pace.js";
// Opening a second invitation in the same tab can be a fragment-only navigation.
window.addEventListener("hashchange",()=>location.reload());
for(const button of document.querySelectorAll("[data-dismiss]"))button.onclick=()=>button.closest("dialog").close();
let socket,epoch=0,timeout,again,playback;
export function disconnect(){
  playback?.reset();
  epoch++;
  clearTimeout(timeout);
  socket?.close();
  socket=null;
  again?.();again=null;
}
export function send(body){
  if(socket?.readyState!==WebSocket.OPEN)return false;
  body=playback.command(body);
  if(!body)return;
  socket.send(JSON.stringify(body));
  if(body.op==="close")return new Promise(resolve=>{again=resolve;});
}
export async function connect(body,receive,notice){
  disconnect();
  const current=epoch;
  let code,tries=0;
  if(body.op==="sync"&&!/^[A-HJ-NP-Z2-9]{10}$/.test(body.code))return receive({error:"Check the room code."});
  try{
    if(body.op==="solo")body.clientPaced=true;
    const res=await fetch("/session",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    if(current!==epoch)return;
    const r=await res.json();
    if(current!==epoch)return;
    if(r.error)return receive(r);
    code=r.code;
    if(!code)throw Error();
  }catch{
    if(current===epoch)receive({error:"Connection lost. Try again."});
    return;
  }
  playback=playbackQueue(receive);
  const open=()=>{
    // Workers Logs redact the query string, but retain the request path.
    const ws=socket=new WebSocket((location.protocol==="https:"?"wss:":"ws:")+"//"+location.host+"/table?roomKey="+encodeURIComponent(code));
    ws.onmessage=e=>{
      if(current!==epoch||socket!==ws)return;
      tries=0;
      playback.push(JSON.parse(e.data));
    };
    ws.onclose=e=>{
      if(current!==epoch||socket!==ws)return;
      playback.suspend();
      receive({offline:true});
      if(e.code===4004||e.code===4008)return receive({closed:true,error:e.reason});
      if(++tries>6){
        notice("Connection lost. Reload to rejoin.");
        return;
      }
      notice("Connection lost. Retrying…");
      timeout=setTimeout(open,Math.min(8000,400*2**tries));
    };
  };
  open();
}
export function share(node,code,button){
  const url=location.origin+"/#"+code;
  const qr=qrcode(0,"M");
  qr.addData(url);qr.make();
  node.innerHTML='<h2>Invite players</h2><div class="qr">'+qr.createSvgTag({cellSize:4,scalable:true})+'</div>'+
    '<b class="roomCode">'+code+'</b><div class="copy"><input aria-label="Invitation link" readonly>'+button("Copy","copy")+'</div>';
  node.querySelector("input").value=url;
}
