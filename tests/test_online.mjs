// Run from the repository root under Node 24 with the lab environment active.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {start,act,advance,reveal,legal,replay} from '../online/game.mjs';
import {observe,remember} from '../online/features.mjs';
import {create,Table} from '../online/room.mjs';

const child=spawn(process.env.PYTHON||'python',['-B','-m','tests.online_cases',process.argv[2]||'12'],{stdio:['ignore','pipe','inherit']});
const exit=new Promise(resolve=>child.on('exit',resolve));
let g,memory,matches=0,hands=0,moves=0;
for await(const line of createInterface({input:child.stdout})){
  const d=JSON.parse(line);
  if(!g||g.done){
    g=start(d.dealer,d.hands);
    memory=[];
  }else{
    g.deals[g.count]=d.hands;
    advance(g);
  }
  const digest=createHash('sha256');
  const h=g.h;
  assert.equal(h.dealer,d.dealer);
  for(const [phase,seat,allowed,cards] of d.steps){
    while(reveal(h))advance(g);
    assert.equal(h.phase,phase);
    assert.equal(h.seat,seat);
    assert.deepEqual(legal(h),allowed);
    digest.update(new Uint8Array(observe(g,memory).x));
    act(g,cards,seat===2);
    moves++;
  }
  const rows=remember(h,g.path[g.count-1]);
  for(const row of rows)digest.update(new Uint8Array(row.buffer));
  memory.push(rows);
  for(const k of ['melds','shown','points','delta'])assert.deepEqual(h[k],d[k]);
  for(const k of ['scores','winner','done'])assert.deepEqual(g[k],d[k]);
  assert.equal(digest.digest('hex'),d.digest);
  advance(g);
  if(g.done){
    assert.deepEqual(replay(g,()=>{}),g);
    matches++;
  }
  hands++;
}
assert.equal(await exit,0);
assert.ok(matches>0);
console.log({matches,hands,moves});

const t=new Table(create('example','host',{op:'create',name:'South',model:'best'}));
const cmd=(id,op,params={})=>t.command(id,{op,rev:t.r.rev,...params});
await cmd('guest','claim',{seat:0,name:'Partner'});
await assert.rejects(cmd('guest','start'));
await assert.rejects(cmd('other','claim',{seat:0,name:'Other'}));
await cmd('host','start');
assert.equal(t.view('other').hand,undefined);
assert.equal(t.view('other').legal,undefined);
await assert.rejects(cmd('other','move',{cards:[29]}));
await assert.rejects(cmd('guest','replace',{seat:2}));
await assert.rejects(cmd('other','pause'));
await assert.rejects(cmd('guest','close'));
await assert.rejects(cmd('host','undo'));
await assert.rejects(cmd('host','speed',{rev:t.r.rev-1,speed:2}));
await cmd('host','leave');
assert.equal(t.view('guest').host,true);
console.log('Room permissions passed');
