import test from "node:test";
import assert from "node:assert/strict";
import {playbackQueue} from "../online/pace.js";
import {Table,create} from "../online/room.mjs";

function setup(t){
  t.mock.timers.enable({apis:["setTimeout","Date"]});
  t.mock.method(performance,"now",()=>Date.now());
  const seen=[];
  const q=playbackQueue(r=>seen.push(r));
  const frame=(rev,phase="Play",automatic=true)=>({code:"solo",clientPaced:true,rev,phase,automatic});
  const burst=()=>{
    q.push(frame(1));
    q.push(frame(2,"Trick"));
    q.push(frame(3,"Play",false));
  };
  return {q,frame,seen,burst,tick:ms=>t.mock.timers.tick(ms)};
}
test("Only opted-in solo games produce moves without animation waits",()=>{
  for(const op of ["watch","solo","create"]){
    for(const clientPaced of [true,false]){
      const t=new Table(create("room","host",{op,model:"best",name:"Player",clientPaced}));
      const fast=op==="solo"&&clientPaced;
      assert.equal(!!t.view("host").clientPaced,fast);
      if(op!=="create")assert.equal(t.delay()===0,fast);
    }
  }
});
for(const speed of [1,2,4])test("Burst playback at "+speed+"x",t=>{
  const {q,seen,burst,tick}=setup(t);
  burst();
  assert.equal(q.command({op:"speed",speed}),null);
  tick(1000/speed-1);
  assert.equal(seen.at(-1).rev,1);
  tick(1);
  assert.equal(seen.at(-1).phase,"Trick");
  tick(2000/speed-1);
  assert.equal(seen.at(-1).rev,2);
  tick(1);
  assert.equal(seen.at(-1).rev,3);
  assert.equal(seen.at(-1).speed,speed);
});
test("Pause and Step preserve every buffered frame through the human turn",t=>{
  const {q,seen,burst,frame,tick}=setup(t);
  burst();
  q.command({op:"pause"});
  q.suspend();
  q.push(frame(3,"Play",false));
  tick(5000);
  assert.equal(seen.at(-1).rev,1);
  q.command({op:"step"});
  assert.equal(seen.at(-1).phase,"Trick");
  tick(5000);
  assert.equal(seen.at(-1).rev,2);
  q.command({op:"step"});
  assert.equal(seen.at(-1).rev,3);
  assert.equal(seen.at(-1).paused,true);
});
test("Step clicks wait for late frames in order",t=>{
  const {q,seen,frame,tick}=setup(t);
  q.push(frame(1));
  q.command({op:"pause"});
  q.command({op:"step"});
  q.command({op:"step"});
  q.push(frame(2));
  q.push(frame(3));
  q.push(frame(4));
  tick(5000);
  assert.equal(seen.at(-1).rev,3);
});
test("My turn, undo and reconnect invalidate the right frames",t=>{
  const {q,seen,burst,frame,tick}=setup(t);
  burst();
  q.command({op:"skip"});
  assert.equal(seen.at(-1).rev,3);
  q.push(frame(4));
  q.command({op:"skip"});
  q.push(frame(5));
  q.push(frame(6,"Play",false));
  assert.equal(seen.at(-1).rev,6);
  q.push(frame(7));
  q.push(frame(8));
  q.push({...frame(9,"Play",false),reply:"undo"});
  tick(5000);
  assert.equal(seen.at(-1).rev,9);
  burst();
  q.reset();
  tick(5000);
  assert.equal(seen.at(-1).rev,1);
});
