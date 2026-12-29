// Solo bots run to the next human decision. Preserve each visible step even
// when the socket delivers the entire sequence in one burst.
export function playbackQueue(receive){
  const frames=[];
  let shown,since,timer,steps,skipping;
  let speed=1,paused=false;
  function reset(){
    clearTimeout(timer);
    frames.length=0;
    shown=null;
    steps=0;
    skipping=false;
  }
  function schedule(){
    clearTimeout(timer);
    if(!frames.length||paused||skipping)return;
    const dwell=(shown.phase==="Trick"?2000:1000)/speed;
    timer=setTimeout(()=>show(frames.shift()),Math.max(0,dwell-(performance.now()-since)));
  }
  function show(r){
    since=performance.now();
    shown=r;
    receive({...r,speed,paused});
    schedule();
  }
  function push(r){
    if(r.hint)return receive(r);
    if(r.error&&r.refresh){
      reset();
      push(r.refresh);
      return receive({error:r.error});
    }
    if(!r.clientPaced||r.paused){
      // A server-side failure can still pause bots. Let Resume reach it.
      reset();
      if(r.paused)paused=false;
      return receive(r);
    }
    const last=frames.at(-1)??shown;
    if(frames.length&&r.code===last.code&&r.rev===last.rev){
      // A reconnect returned the same snapshot we already buffered.
      receive({...shown,speed,paused,playbackOnly:true});
      return schedule();
    }
    if(!last?.automatic||r.reply||r.code!==last.code||r.rev!==last.rev+1){
      reset();
      return show(r);
    }
    if(skipping){
      if(!r.automatic){reset();show(r);}
      else frames.push(r);
    }else if(steps){
      steps--;
      show(r);
    }else{
      frames.push(r);
      schedule();
    }
  }
  function command(body){
    if(!shown)return body;
    switch(body.op){
      case "pause":paused=!paused;steps=0;skipping=false;break;
      case "speed":speed=body.speed;break;
      case "step":
        skipping=false;
        if(frames.length)show(frames.shift());
        else steps++;
        return null;
      case "skip":{
        steps=0;
        const last=frames.at(-1);
        if(last&&!last.automatic){reset();show(last);}
        else{clearTimeout(timer);skipping=true;}
        return null;
      }
      default:return body;
    }
    receive({...shown,speed,paused,playbackOnly:true,reply:body.op});
    schedule();
    return null;
  }
  return {push,command,reset,suspend:()=>clearTimeout(timer)};
}
