// Single-threaded CPU policy. Cache one match-history projection per seat per hand.
let memory, matvec, offset, layers, context, state, prior, hidden, logits;
const shapes=[[768,1024],[1024],[1024,1024],[1024],[1024,1024],[1024],[1024,144],[144],[16128,1024]];
const clock=()=>performance.now();
function allocate(n){
  const view=new Float32Array(memory.buffer,offset,n);
  offset+=n*4;
  return view;
}

// Expand four bit-plane entries into the low bit of four consecutive bytes.
const spread=Uint32Array.from({length:16},(_,i)=>
  (i>>>3)|((i&4)<<6)|((i&2)<<15)|((i&1)<<24));

function unpack(buffer,[body,history]){
  const raw=new Uint8Array(buffer);
  let cursor=0;
  function halves(n){
    const view=new Float16Array(buffer,cursor,n);
    cursor+=n*2;
    return view;
  }
  const weights=shapes.map(([rows,cols],index)=>{
    const bits=index===8?history:body;
    const n=rows*(cols||1), out=allocate(n);
    if(!cols||bits===16){
      out.set(halves(n));
      return out;
    }
    const low=new Float32Array(halves(n/32)), step=new Float32Array(halves(n/32));
    const stride=n/8;
    // Use the unused tail of the output as scratch. Consume it before overwriting.
    const scratch=out.byteOffset+3*n;
    const codes=new Uint8Array(out.buffer,scratch,n);
    const words=new Uint32Array(out.buffer,scratch,n/4);
    for(let i=0;i<stride;i++){
      let hi=0,lo=0;
      for(let b=0;b<bits;b++){
        const byte=raw[cursor+b*stride+i];
        hi|=spread[byte>>>4]<<b;
        lo|=spread[byte&15]<<b;
      }
      words[2*i]=hi;
      words[2*i+1]=lo;
    }
    const rounded=new Float16Array(cols*32);
    for(let block=0;block<low.length;block+=cols){
      const start=block*32;
      for(let row=0;row<rounded.length;row+=cols){
        for(let j=0;j<cols;j++){
          rounded[row+j]=low[block+j]+codes[start+row+j]*step[block+j];
        }
      }
      out.set(rounded,start);
    }
    cursor+=bits*stride;
    return out;
  });
  if(cursor!==buffer.byteLength)throw Error("Unexpected weight length");
  return weights;
}

async function init({name,bits,cached}){
  if(typeof Float16Array==="undefined"||!Math.f16round)throw Error("Float16 support required");
  const started=clock();
  const wasm=WebAssembly.instantiateStreaming(fetch("matvec.wasm"));
  const res=await fetch(name+".bin",{cache:cached?"force-cache":"reload"});
  if(!res.ok)throw Error("Missing policy");
  const data=await res.arrayBuffer();
  const received=clock();
  ({memory,matvec}=(await wasm).instance.exports);
  offset=memory.buffer.byteLength;
  memory.grow(Math.ceil((19549328+4*1024+768+16128+2048+144)*4/65536));
  const expand=clock();
  layers=unpack(data,bits);
  context=Array.from({length:4},()=>allocate(1024));
  prior=allocate(16128);
  state=allocate(768);
  hidden=[allocate(1024),allocate(1024)];
  logits=allocate(144);
  const entry=performance.getEntriesByName(res.url).at(-1);
  return {bytes:data.byteLength,heap:memory.buffer.byteLength,fetch:received-started,
    transfer:entry?.transferSize,unpack:clock()-expand,init:clock()-started};
}

function project(history,turn,dest){
  if(!turn){dest.fill(0);return;}
  if(history.length!==turn*256)throw Error("Incomplete history");
  const divisor=Math.sqrt(turn);
  for(let i=0;i<history.length;i++)
    prior[i]=Math.f16round(history[(turn-1-(i>>>8))*256+(i&255)]/divisor);
  matvec(prior.byteOffset,layers[8].byteOffset,dest.byteOffset,history.length,1024);
  for(let i=0;i<1024;i++)dest[i]=Math.f16round(dest[i]);
}

function choose(legal,shift,ctx){
  if(legal.length===1)return legal[0];
  let input=state;
  for(let k=0;k<=6;k+=2){
    const y=k===6?logits:hidden[(k>>>1)%2], bias=layers[k+1];
    matvec(input.byteOffset,layers[k].byteOffset,y.byteOffset,input.length,y.length);
    for(let j=0;j<y.length;j++){
      const t=Math.f16round(y[j])+bias[j]+(k===0?ctx[j]:0);
      y[j]=Math.f16round(k===6?t:Math.max(0,t));
    }
    input=y;
  }
  let best, score=-Infinity;
  for(const a of legal){
    const z=logits[a>28?a-shift:a];
    if(z>score){score=z;best=a;}
  }
  if(best===undefined)throw Error("No choice");
  return best;
}

function decide({seat,turn,history,x,phase,legal,shift}){
  const start=clock(), ctx=context[seat];
  if(history!==undefined)project(history,turn,ctx);
  const projected=clock();
  state.set(x);
  const packet=phase==="Send"||phase==="Return", actions=[];
  for(let j=0;j<(packet?4:1);j++){
    const a=choose(legal,shift,ctx);
    actions.push(a);
    if(packet&&j<3){
      state[a]--;
      state[24+a]++;
      if(!state[a]){
        state[336+a]=0;
        legal=legal.filter(c=>c!==a);
      }
      state[748+j]=0;
      state[749+j]=1;
    }
  }
  return {actions,project:projected-start,compute:clock()-projected};
}
async function digest(){
  const first=layers[0].byteOffset;
  const last=layers.at(-1);
  const view=new Uint8Array(memory.buffer,first,last.byteOffset+last.byteLength-first);
  const hash=await crypto.subtle.digest("SHA-256",view);
  return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,"0")).join("");
}

onmessage=async ({data})=>{
  try{postMessage(data.digest?await digest():data.name?await init(data):decide(data));}
  catch(e){postMessage({error:String(e)});}
};
