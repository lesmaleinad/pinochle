const status=document.querySelector("#status"), results=document.querySelector("#results");
const clock=()=>performance.now();
function stats(values){
  const sorted=values.slice().sort((a,b)=>a-b);
  const p=q=>+sorted[Math.ceil(sorted.length*q)-1].toFixed(3);
  return {n:values.length,p50:p(.5),p95:p(.95)};
}
function request(worker,input){
  return new Promise((resolve,reject)=>{
    worker.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data);
    worker.onerror=e=>reject(Error(e.message));
    worker.postMessage(input);
  });
}

// Two local peers. No signaling, STUN or TURN traffic leaves the benchmark.
async function loopback(run){
  const a=new RTCPeerConnection({iceServers:[]}),b=new RTCPeerConnection({iceServers:[]});
  const guest=a.createDataChannel("room");
  const open=new Promise(resolve=>guest.onopen=resolve);
  const timeout=setTimeout(()=>{guest.close();a.close();b.close();status.textContent="Connection timeout";},15000);
  try{
    const connected=new Promise(resolve=>b.ondatachannel=e=>resolve(e.channel));
    const left=[],right=[];
    a.onicecandidate=e=>{if(e.candidate)b.remoteDescription?b.addIceCandidate(e.candidate):left.push(e.candidate);};
    b.onicecandidate=e=>{if(e.candidate)a.remoteDescription?a.addIceCandidate(e.candidate):right.push(e.candidate);};
    await a.setLocalDescription(await a.createOffer());
    await b.setRemoteDescription(a.localDescription);
    for(const c of left)await b.addIceCandidate(c);
    await b.setLocalDescription(await b.createAnswer());
    await a.setRemoteDescription(b.localDescription);
    for(const c of right)await a.addIceCandidate(c);
    const host=await connected;
    await open;
    clearTimeout(timeout);
    await run(guest,host);
  }finally{clearTimeout(timeout);guest.close();a.close();b.close();}
}

async function execute(guest,host){
  const config=await (await fetch("cases.json")).json();
  const states=new Float16Array(await (await fetch("states.bin")).arrayBuffer());
  const summary={agent:navigator.userAgent,checkpoint:config.checkpoint,python:config.cpu_ms,
    games:config.games,rules:config.rules};
  let reply;
  host.onmessage=async e=>{
    try{host.send(JSON.stringify(await reply(JSON.parse(e.data))));}
    catch(e){host.send(JSON.stringify({error:String(e)}));}
  };
  function remote(sequence){
    return new Promise((resolve,reject)=>{
      guest.onmessage=e=>{
        const result=JSON.parse(e.data);
        if(result.error||result.sequence!==sequence)reject(Error(result.error||"Unexpected response"));
        else resolve(result);
      };
      guest.send(JSON.stringify({op:"move",sequence,seat:1,cards:[12]}));
    });
  }
  const rtts=[];
  reply=({sequence})=>({sequence,phase:"Play",seat:2,card:8});
  for(let i=0;i<300;i++){
    const t=clock();
    await remote(i);
    rtts.push(clock()-t);
  }
  summary.localRTC=stats(rtts);
  for(const [name,bits] of Object.entries(config.formats)){
    status.textContent=name;
    const runs=[],times={single:[],firstSeat:[],packet:[],playRTC:[],compute:[],project:[]};
    let mismatches=0;
    for(let iteration=0;iteration<3;iteration++){
      const t=clock(), worker=new Worker("worker.js");
      try{
        const load=await request(worker,{name,bits,cached:iteration>0});
        load.ready=clock()-t;
        runs.push(load);
        if(iteration===1){
          if(await request(worker,{digest:true})!==config.digests[name])throw Error(name+" decoding failed");
          continue;
        }
        for(const [sequence,row] of config.inputs.entries()){
          const start=clock();
          const {x,seat,turn,phase,legal,shift,history}=row;
          const input={seat,turn,phase,legal,shift,x:states.slice(x,x+768)};
          if(history!==undefined)input.history=states.slice(history,history+turn*256);
          let output;
          const rtc=iteration===2&&phase==="Play"&&history===undefined;
          if(rtc){
            reply=async ({sequence})=>{
              output=await request(worker,input);
              return {sequence,phase,seat,card:output.actions[0]};
            };
            const echo=await remote(sequence);
            if(echo.card!==output.actions[0])throw Error("Incorrect response");
          }else output=await request(worker,input);
          const elapsed=clock()-start;
          if(sequence===0)load.first=clock()-t;
          if(iteration===0||rtc){
            const key=rtc?"playRTC":row[name].length===4?"packet":history!==undefined?"firstSeat":"single";
            times[key].push(elapsed);
            if(history!==undefined&&turn)times.project.push(output.project);
            if(key==="single")times.compute.push(output.compute);
          }
          if(output.actions.join()!==row[name].join())mismatches++;
        }
      }finally{worker.terminate();}
    }
    summary[name]={loads:runs,mismatches,requests:config.inputs.length*2,
      ...Object.fromEntries(Object.entries(times).map(([k,v])=>[k,stats(v)]))};
    results.textContent=JSON.stringify(summary,null,2);
    if(mismatches)throw Error(name+" disagreed with Python on "+mismatches+" requests");
  }
}
try{
  await loopback(execute);
  status.textContent="Complete";
}catch(e){status.textContent=String(e);console.error(e);}
