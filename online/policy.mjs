// One FP16 model per object. Inputs always include the acting player's own
// history. No cached hand or seat information is shared between games.
export async function policy(wasm,get){
  const {memory,matvec}=new WebAssembly.Instance(wasm).exports;
  const size=19549328;
  let offset=memory.buffer.byteLength;
  memory.grow(Math.ceil((size+16128+1024+768+2048+144)*4/65536));
  function alloc(n){
    const view=new Float32Array(memory.buffer,offset,n);
    offset+=4*n;
    return view;
  }
  const all=new Float32Array(memory.buffer,offset,size);
  for(let part=0;part<2;part++){
    const data=await get(part);
    if(data.byteLength!==size)throw Error("Invalid FP16 asset");
    all.set(new Float16Array(data),part*size/2);
  }
  const w=[768*1024,1024,1024*1024,1024,1024*1024,1024,1024*144,144,16128*1024].map(alloc);
  const prior=alloc(16128),ctx=alloc(1024),state=alloc(768),hidden=[alloc(1024),alloc(1024)],out=alloc(144);
  const half=Math.f16round;
  function project(hist){
    const turn=hist.length/256;
    if(!turn){ctx.fill(0);return;}
    const divisor=Math.sqrt(turn);
    for(let i=0;i<hist.length;i++)prior[i]=half(hist[(turn-1-(i>>>8))*256+(i&255)]/divisor);
    matvec(prior.byteOffset,w[8].byteOffset,ctx.byteOffset,hist.length,1024);
    for(let j=0;j<1024;j++)ctx[j]=half(ctx[j]);
  }
  function choose(legal,shift){
    if(legal.length===1)return legal[0];
    let x=state;
    for(let k=0;k<=6;k+=2){
      const y=k===6?out:hidden[(k/2)%2];
      matvec(x.byteOffset,w[k].byteOffset,y.byteOffset,x.length,y.length);
      for(let j=0;j<y.length;j++){
        const t=half(y[j])+w[k+1][j]+(k===0?ctx[j]:0);
        y[j]=half(k===6?t:Math.max(0,t));
      }
      x=y;
    }
    const value=a=>out[a>28?a-shift:a];
    return legal.reduce((a,b)=>value(b)>value(a)?b:a);
  }
  return ({x,history,legal,phase,shift})=>{
    project(new Float16Array(history));
    state.set(new Float16Array(x));
    const actions=[],count=phase==="Send"||phase==="Return"?4:1;
    for(let j=0;j<count;j++){
      const a=choose(legal,shift);
      actions.push(a);
      if(j+1<count){
        state[a]--;state[24+a]++;
        if(!state[a]){state[336+a]=0;legal=legal.filter(c=>c!==a);}
        state[748+j]=0;state[749+j]=1;
      }
    }
    return actions;
  };
}
