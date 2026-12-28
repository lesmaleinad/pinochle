// Run with "node tests/test_replay.cjs" to audit the actual UI helpers against stored deals.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const script = fs.readFileSync(path.join(__dirname, "..", "web/app.js"), "utf8");
const functions = script.slice(script.indexOf("function openingHands("), script.indexOf("function go("));
const {openingHands,trickWinner,trickValue} = vm.runInNewContext(functions + "\n({openingHands,trickWinner,trickValue})");
assert.equal(openingHands([{phase:"Auction",seat:1,hand:[1]}]),null);
const deck=Array.from({length:48},(_,i)=>i>>1);
assert.equal(trickWinner([[1, 17], [2, 17], [3, 12], [0, 13]], 3), 1);
assert.equal(trickWinner([[1, 17], [2, 18], [3, 17], [0, 23]], 3), 0);
let hands=0, tricks=0, duplicates=0;
function check(hand) {
  if(hand.before){
    const dealt=openingHands(hand.frames);
    assert.equal(hand.frames[0].phase,"Auction");
    for(const f of hand.frames.slice(0,4)){
      assert.equal(dealt[f.seat],f.hand);
      assert.equal(dealt[f.seat].length,12);
    }
    assert.deepEqual(Array.from(dealt.flat()).sort((a,b)=>a-b),deck);
  }
  const moves=hand.frames.filter(f=>f.phase==="Play");
  assert.equal(moves.length,48);
  const totals=[0,0];
  for(let i=0;i<48;i+=4){
    const f=moves[i+3], cards=[...f.trick,[f.seat,f.action]];
    const win=trickWinner(cards,f.trump);
    if(i+4<48)assert.equal(win,moves[i+4].seat);
    const value=trickValue(cards,!!hand.before,i/4+1);
    totals[win%2]+=value;
    assert.deepEqual(totals,i+4<48?moves[i+4].points:hand.points);
    if(new Set(cards.map(p=>p[1])).size<4)duplicates++;
    tricks++;
  }
  hands++;
}
const base=path.join(__dirname,"..","runs");
if(fs.existsSync(base))for(const folder of fs.readdirSync(base,{withFileTypes:true})){
  if(!folder.isDirectory())continue;
  const run=path.join(base,folder.name);
  for(const file of fs.readdirSync(run).filter(s=>/^replay-\d+\.json$/.test(s))){
    for(const pair of Object.values(JSON.parse(fs.readFileSync(path.join(run,file),"utf8")))){
      for(const record of pair)for(const hand of record.hands||[record])check(hand);
    }
  }
}
console.log({hands,tricks,duplicates});
