// Run with node tests/test_dashboard.mjs
import assert from "node:assert/strict";
import {bidResult, meldTable, replayFrames, seatLabels} from "../web/cards.js";
import {chart, resultOf, scoreHash, readScore} from "../web/score.js";
import {currentGroup, liveTrial, sharedPoints, trialBaseline, populationChoices, populationMatch, trainingTarget, measure, pairs, percentLabel, endingPoints, benchmarks,
        compact, runState, pace, recentSpeed, nextEval, timingWindow, trailing, rateLabel, zoomRange, chartWindow, zoomTicks, centeredTicks} from "../web/overview.js";

assert.equal(bidResult(2,[375,420]),"South made the bid");
assert.equal(bidResult(3,[220,-325]),"West went set");
assert.equal(bidResult(null,[0,0]),"Hand result");
const labels=seatLabels(["River","","Sam","Player"]);
assert.deepEqual(labels,["River","East","Sam","West"]);
assert.equal(bidResult(2,[375,420],labels),"Sam made the bid");
assert.deepEqual(seatLabels(["Jo","jo","West",""]),["Jo (N)","jo (E)","West (S)","West"]);

{
  const rows=["Echo Prime","Echo 1.5B","Student partner","Student rival","Shuffle partner",
              "Shuffle rival","Pure","Population","Shuffled"];
  const options=populationChoices(rows.map((name,i)=>[i,name]));
  assert.deepEqual(options.map(([i])=>i),[0,6,7,8,2,3,4,5]);
  assert.equal(populationMatch("Shuffled"),null);
  assert.equal(populationMatch("Student partner").teams,"Model + Student vs. Prime + Prime");
  assert.equal(populationMatch("Student rival","Pure").teams,"Pure + Prime vs. Student + Prime");
  assert.equal(populationMatch("Shuffle partner").label,"With Prime variant");
  assert.equal(populationMatch("Shuffle rival").label,"Against Prime variant");
}

{
  const names=["Pure","Population","Shuffled"];
  const plan={match_cap:64,history_trial:{population:true},variants:names.map(name=>({name}))};
  const runs=names.map(name=>({name,plan,start:2,seen:100,state:"Training"}));
  runs.push({name:"Echo",plan:{dashboard:true,match_cap:64},start:1});
  assert.equal(liveTrial(runs,101),"Pure");
  assert.deepEqual(currentGroup(runs,"Population").map(r=>r.name),names);
  assert.deepEqual(currentGroup(runs).map(r=>r.name),["Echo"]);
  assert.equal(liveTrial(runs.slice(1),101),null);
  const [pure,pop,shuff,echo]=runs;
  shuff.state="Stopped";
  echo.plan={...echo.plan,batches:218750,tables:8000,seed:1};
  pop.plan=pure.plan={...plan,batches:31250,tables:8000,seed:1,variants:plan.variants.slice(0,2),
    freeze:{Shuffled:10250,Pure:12500}};
  assert.equal(liveTrial(runs,101),"Pure");
  assert.deepEqual(currentGroup(runs,"Pure"),[pure,pop]);
  assert.equal(trainingTarget(echo,runs),1.6e9);
  assert.equal(trainingTarget(pure,runs),1e8);
  assert.equal(trainingTarget(pop,runs),2.5e8);
  assert.equal(timingWindow(pure,runs).since,82e6);
  assert.equal(timingWindow(echo,runs).since,1582e6);
  assert.deepEqual(timingWindow(pop,runs),{since:82e6,soloAt:100e6});
  pure.state="Stopped";
  pop.plan={...pop.plan,dashboard:true,variants:[plan.variants[1]]};
  assert.equal(liveTrial(runs,101),null);
  assert.deepEqual(currentGroup(runs),[pop]);
  assert.deepEqual(currentGroup(runs,"Population"),[pop]);
  assert.deepEqual(timingWindow(pop,runs),{since:100e6,soloAt:null});
}

{
  const plan={match_cap:64,history_trial:{},variants:[{name:"Mix50"},{name:"Solo50"}]};
  const runs=[{name:"Echo",start:1,plan:{dashboard:true,match_cap:64}},
    ...["Solo50","Mix50"].map(name=>({name,start:2,plan}))];
  assert.deepEqual(currentGroup(runs).map(x=>x.name),["Echo"]);
  assert.deepEqual(currentGroup(runs,"Mix50").map(x=>x.name),["Mix50","Solo50"]);
  const [,solo,mix]=runs;
  for(const run of runs)Object.assign(run,{seen:1000,state:"Training"});
  assert.equal(liveTrial(runs,1001),"Mix50");
  assert.equal(liveTrial(runs.slice(0,2),1001),null);
  assert.equal(liveTrial(runs,1200),null);
  mix.state="Complete";
  solo.state="Evaluating";
  assert.equal(liveTrial(runs,1200),"Mix50");
  assert.equal(liveTrial(runs,1700),null);
  for(const state of ["Complete","Stopped","Failed"]){
    solo.state=state;
    assert.equal(liveTrial(runs,1001),null);
  }
}

{
  const history=[0,5e6].map(games=>({games,panels:[{eval_seed:7,groups:1024,panel:"Validation"}]}));
  const scores=[[12,14],[12,15]];
  assert.deepEqual(trialBaseline(history,scores,"both","Echo 1B"),{value:12,through:Infinity});
  const fresh={games:10e6,panels:[{eval_seed:8,groups:16384,panel:"Fresh"}]};
  assert.deepEqual(trialBaseline([...history,fresh],scores,"both","Echo 1B"),{value:12,through:5e6});
  assert.equal(trialBaseline(history.slice(1),scores,"both","Echo 1B"),null);
  assert.equal(trialBaseline(history,[[12],[13]],"both","Echo 1B"),null);
  assert.equal(trialBaseline(history,scores,"both",""),null);
  assert.deepEqual(trialBaseline(history,scores,"share",""),{value:50,through:Infinity});
}
const play={phase:"Play",action:4,shown:[[2,2,3,3],[],[12],[]],melds:[40,0,10,0]};
const original=[{phase:"Return"},play,{...play,action:5}];
const expanded=replayFrames(original);
assert.deepEqual(expanded.map(f=>f.phase),["Return","Meld","Play","Play"]);
assert.equal(expanded[1].action,null);
assert.equal(expanded[2].action,4);
assert.equal(original.length,3);
const reveal=meldTable(expanded[1].shown,expanded[1].melds);
assert.match(reveal,/North<\/b> <strong>40/);
assert.match(reveal,/West<\/b> <strong>0/);
assert.equal(reveal.match(/role="img"/g).length,5);
assert.equal(reveal.match(/aria-label="Q of clubs"/g).length,2);

const matchResult=resultOf({
  names:["","","",""],resultNames:["André","","Mae",""],checkpoints:[13,13,13,13],
  winner:1,scorePath:[[0,0],[-300,45],[750,2000],[500,2425]],key:"private",code:"ABCDEF"
});
assert.deepEqual(matchResult,[["André + Mae","Echo"],1,[[0,0],[-300,45],[750,2000],[500,2425]]]);
assert.deepEqual(readScore(scoreHash(matchResult)),matchResult);
assert.deepEqual(resultOf({names:["","","",""],checkpoints:[15,15,15,27],
  botNames:["Guide","Drift","Guide","Wild"]})[0],["Guide","Drift + Wild"]);
assert.equal(readScore("#score=broken"),null);
assert.equal(readScore(scoreHash([["A","B"],2,[[0,0],[50,50]]])),null);
assert.equal(readScore(scoreHash([["A","B"],0,[[0,0],[50,"50"]]])),null);
for(const mobile of [false,true]){
  const plot=chart(matchResult,mobile);
  assert.equal(plot.match(/<polyline/g).length,2);
  assert.match(plot,/2,425/);
  assert.match(plot,/−500/);
  const onBid=chart([["A","B"],1,[[0,0],[2140,2010]]],mobile);
  assert.match(onBid,/A 2,140, B 2,010 wins/);
  assert.match(onBid,/Won on bid · 2,000\+/);
  assert.doesNotMatch(plot,/NaN|Infinity/);
  const timeout=chart([["A","B"],null,Array.from({length:65},()=>[0,0])],mobile);
  assert.match(timeout,/Hand limit/);
  assert.doesNotMatch(timeout,/Winner|NaN/);
  const floor=chart([["<img>","B"],1,[[0,0],[-2000,50]]],mobile);
  assert.match(floor,/−2,000 loss/);
  assert.doesNotMatch(floor,/<img>/);
}

assert.deepEqual([0,1,1250,1e6,100760000,1e9].map(compact),["0","1","1.25k","1M","100.76M","1B"]);
assert.deepEqual([1e9,1002e6,1004e6,1500e6].map(compact),["1B","1.002B","1.004B","1.5B"]);
const running={state:"Training",matches:120000,seconds:110};
{
  const plan={tables:8000,every:625,checks:[250],final_groups:4096};
  const evals=[{matches:220e6,seconds:600,evaluation_seconds:100},
               {matches:225e6,seconds:1250,evaluation_seconds:115,groups:1024}];
  const clock=(matches,state="Training")=>nextEval({config:{plan},target:250e6,evals,
    status:{matches,state},live:{rate:8000}});
  assert.equal(clock(227.8e6),"Next eval 230M in 4m 50s");
  assert.equal(clock(230e6,"Evaluating"),"Evaluating 230M");
  assert.equal(clock(249.6e6),"Next eval 250M in 1m 50s");
  assert.equal(clock(250e6,"Evaluating"),"Evaluating 250M");
  assert.equal(clock(250e6,"Complete"),"");
  assert.equal(clock(228e6,"No updates"),"");
  assert.equal(nextEval({config:{plan},status:running,target:250e6,evals:[]}),"Next eval 2M");
}
{
  const samples=[];
  const start={matches:82e6,seconds:100,active:20,evaluation_seconds:10};
  const restart={state:"Training",matches:82.04e6,seconds:136};
  assert.equal(recentSpeed([],restart,[start],undefined,82e6),null);
  assert.equal(recentSpeed([],restart,[{...start,panel:"Fresh"}]),null);
  assert.equal(pace(restart,[start],250e6,{elapsed:36,rate:1111}),null);
  const end={matches:85e6,seconds:1100,active:490,evaluation_seconds:40};
  const leg=[start,end];
  const now={state:"Training",matches:86.6e6,seconds:1500,now:10000};
  assert.deepEqual(recentSpeed(samples,now,leg,10000),{rate:4000,elapsed:400});
  const live=recentSpeed(samples,{...now,matches:87.8e6,seconds:1800,now:10300},leg,10300);
  assert.deepEqual(live,{rate:4000,elapsed:300});
  // Evaluation pauses count as wall time even when the status file hasn't changed.
  const paused=recentSpeed(samples,{...now,matches:87.8e6,seconds:1800,now:10300},leg,10320);
  assert.equal(paused.rate,3750);
  // 3M games sharing at 3k/s, then 6M solo at 6k/s. Displayed speed is independent.
  const both=pace({state:"Training",matches:85e6},leg,94e6,live,88e6);
  assert.deepEqual(both,{rate:4000,eta:"34m"});
  assert.equal(recentSpeed(samples,{matches:0,seconds:0},[],0),null);
}
const times=Array.from({length:5},(_,i)=>({matches:20000+i*20000,seconds:100+2*i}));
assert.deepEqual(pace(running,times,36130000),{rate:10000,eta:"1h 1m"});
assert.deepEqual(pace({...running,state:"Evaluating"},times,720000),{rate:10000,eta:"1m"});
assert.equal(pace({...running,state:"No updates"},times,720000),null);
assert.equal(pace(running,times,running.matches),null);
assert.equal(pace(running,[running],720000),null);
// An evaluation takes 20 seconds at the end of each 200-second cycle.
const cycles=Array.from({length:14},(_,i)=>({matches:2e6*i,seconds:200*i}));
cycles[0].seconds=-900;
const beforeEval={state:"Evaluating",matches:28e6,seconds:2780};
const afterEval={...beforeEval,state:"Training",seconds:2800};
assert.equal(pace(beforeEval,cycles,500e6).rate,10000);
assert.equal(pace(afterEval,[...cycles,afterEval],500e6).rate,10000);
assert.equal(pace({...beforeEval,matches:27e6,seconds:2690},cycles,500e6).rate,10000);
const handoff=[{panel:"Fresh",matches:1e9,seconds:0},
  {matches:1002e6,seconds:320},{matches:1004e6,seconds:520}];
assert.equal(pace({state:"Training",matches:1005e6,seconds:610},handoff,1.5e9).rate,10000);
assert.equal(pace(running,[],720000),null);
assert.equal(pace({state:"Training",matches:1e9+8000,seconds:43.79},handoff.slice(0,1),1.5e9),null);
assert.equal(pace({state:"Training",matches:1003e6,seconds:410},handoff.slice(0,2),1.5e9),null);
// The projected clock time stays fixed as the current minute rolls over.
const epoch=Date.parse("2026-12-27T18:00:00Z")/1000;
const rollover=[{matches:0,seconds:0},{matches:100000,seconds:10}];
const localTime=ms=>new Intl.DateTimeFormat(undefined,{hour:"numeric",minute:"2-digit",timeZoneName:"short"}).format(ms);
for(const sec of [59,61]){
  const result=pace({state:"Training",seconds:sec,now:epoch+sec,matches:sec*10000},rollover,36120000);
  assert.ok(result.eta.endsWith("("+localTime((epoch+3600)*1000)+")"));
}
assert.equal(runState({},running,121),"No updates");
assert.equal(runState({},{state:"Complete"},300),"Complete");
for(const date of ["2026-12-27T18:00:00Z","2026-07-27T17:00:00Z"]){
  const status={...running,now:Date.parse(date)/1000};
  assert.equal(pace(status,times,36120000).eta,"1h 0m ("+localTime(Date.parse(date)+3600000)+")");
}
assert.deepEqual(trailing([null,1,2,3,4,5,6,null,9]),[null,1,1.5,2,2.5,3,4,null,9]);
assert.deepEqual(trailing([0,0,-3]),[0,0,-1]);
const timeline=[0,100,200,300,400,500].map(games=>({games}));
const narrow=zoomRange(timeline,385,192);
assert.deepEqual(narrow,{from:200,to:400});
assert.deepEqual(zoomRange(timeline,192,385),narrow);
assert.equal(zoomRange(timeline,195,210),null);
const windowed=chartWindow(timeline,narrow);
assert.deepEqual(windowed,{start:2,points:timeline.slice(2,5)});
assert.deepEqual(zoomRange(windowed.points,100,307),{from:200,to:300});
assert.deepEqual(chartWindow([timeline[0],timeline[3],timeline[5]],narrow),{start:1,points:[timeline[3]]});
assert.deepEqual(chartWindow([timeline[0],timeline[5]],narrow).points,[]);
assert.deepEqual(chartWindow([timeline[0]],narrow).points,[]);
assert.deepEqual(chartWindow(timeline,null).points,timeline);
assert.deepEqual(trailing([0,10,20,30,40,50]).slice(windowed.start,5),[10,15,20]);
for(const [a,b] of [[4.3,24],[-200,500],[0,.04],[88.2,92.6]]){
  const ticks=zoomTicks(a,b);
  assert.ok(ticks.length>=2&&ticks[0]<=a&&ticks.at(-1)>=b);
  assert.ok(ticks.every((t,i)=>!i||t>ticks[i-1]));
}

const model=(name,start,parameters=3,plan={dashboard:true,match_cap:64})=>
  ({name,start,parameters,plan});
const runs=[
  model("archive",1),model("large",2,12),model("small",2),
  model("pilot",3,3,{match_cap:64}),model("hand",4,3,{dashboard:true})
];
assert.deepEqual(currentGroup(runs).map(r=>r.name),["small","large"]);
assert.deepEqual(currentGroup(runs.slice(3)),[]);
const names=["Guide","Drift","Wild"];
const trio=names.map(name=>model(name,5,3,{dashboard:true,match_cap:64,variants:names.map(name=>({name}))}));
assert.deepEqual(currentGroup([...runs,...trio.reverse()]).map(r=>r.name),names);
assert.deepEqual(pairs(names),[["duel:0:1","Guide vs Drift"],["duel:0:2","Guide vs Wild"],
                              ["duel:1:2","Drift vs Wild"]]);
const first={checkpoint:0,matches:0,panel:"Validation",eval_seed:123,rows:[
  {matches:10,wins:6,cutoffs:2,share:.7,margin:-15,auction:{
    voluntary_bids:8,opportunities:40,contracts:20,made:15
  }},
  {name:"Partner bids hidden",wins:10,matches:10},
  {name:"Vs initial",wins:4,matches:10},
  {name:"Vs large",wins:5,matches:10}
]};
const next={...first,checkpoint:1,matches:4096};
const ready={evals:[first,next]};
for(const evals of [[first],[first,{...next,eval_seed:234}],[first,{...next,matches:2048}]]){
  assert.deepEqual(sharedPoints([ready,{evals}]).map(p=>p.games),[0]);
}
assert.deepEqual(sharedPoints([ready]).map(p=>p.games),[0,4096]);
assert.equal(measure(first,"share"),60);
const paired={rows:[{pairs:{both:5,first:2,second:1,neither:2,excluded:1}}]};
assert.equal(measure(paired,"net"),30);
assert.equal(measure({rows:[{pairs:{both:1,first:2,second:1,neither:4}}]},"net"),-37.5);
assert.equal(measure({rows:[{pairs:{both:0,first:0,second:0,neither:0}}]},"net"),null);
assert.deepEqual(centeredTicks([-2,3],0),[-3,-1.5,0,1.5,3]);
assert.deepEqual(centeredTicks([43,50,52],50),[42,46,50,54,58]);
assert.deepEqual(centeredTicks([0],0),[-.2,-.1,0,.1,.2]);
const mixedHistory=[2,4,null,null,9,5,6,3].filter(wins=>wins!==null).map(wins=>
  measure({mixed:{games:10,wins:{Pop:wins}}},"mixed",null,null,"Pop"));
assert.deepEqual(trailing(mixedHistory),[20,30,50,50,52,54]);
const mixedPanel={mixed:{games:20,wins:{Pop:11,Student:0},timeouts:4}};
assert.equal(measure(mixedPanel,"mixed",null,null,"Pop"),55);
assert.equal(measure(mixedPanel,"mixed",null,null,"Student"),0);
assert.equal(measure(mixedPanel,"mixed",null,null,"other"),null);
assert.equal(measure(paired,"both"),50);
assert.equal(measure(paired,"swap"),100*3/7);
assert.equal(measure(first,"both"),null);
assert.equal(measure({rows:[{pairs:{both:3,first:0,second:0,neither:0}}]},"swap"),null);
assert.equal(measure({rows:[{pairs:{both:0,first:0,second:0,neither:0}}]},"both"),null);
assert.equal(percentLabel(100/2048),"<0.1%");
assert.equal(percentLabel(100*2047/2048),">99.9%");
assert.equal(percentLabel(0),"0.0%");
assert.equal(measure(first,"margin"),-15);
assert.equal(measure(first,"rate"),20);
assert.equal(measure(first,"made"),75);
assert.equal(rateLabel(17,2000000,"games"),"1 in 117,647 games");
assert.equal(rateLabel(0,8000,"games"),"0 in 8,000 games");
assert.equal(rateLabel(1,1001,"bids"),"1 in 1,001 bids");
assert.equal(rateLabel(1,1000,"bids"),"0.10%");
assert.equal(rateLabel(56,9583,"bids"),"0.58%");
assert.equal(rateLabel(0,0,"bids"),"—");
const fourth={fourth:{play:{hands:100,won:25,jumps:2},sampled:{hands:100,won:0,jumps:0}}};
assert.equal(measure(fourth,"fourth",null,null,"play"),8);
assert.equal(measure(fourth,"fourth",null,null,"sampled"),null);
assert.equal(measure(first,"fourth",null,null,"play"),null);
assert.equal(measure(first,"duel","large"),50);
assert.equal(measure(first,"duel","other"),null);
const frozen=benchmarks({benchmarks:[{label:"Guide"},{label:"Drift"},{label:"Old Wild"}]});
const echoSeries=benchmarks({rules_bot:false,previous:true,benchmarks:[
  {label:"Wild"},{label:"Guide"},{label:"Drift"},{label:"Echo 500M",after:261},{label:"Echo 1B",after:511}
]});
assert.deepEqual(echoSeries.slice(3),[["Vs Echo 500M","Echo 500M"],["Vs Echo 1B","Echo 1B"],["Vs previous","Previous"]]);
const versus=(name,both)=>({name,pairs:{both,first:40,second:40,neither:20-both}});
const before={rows:[versus("Vs Echo 500M",20),versus("Vs previous",10)]};
const after={rows:[before.rows[0],versus("Vs Echo 1B",12),before.rows[1]]};
assert.deepEqual(echoSeries.slice(3).map(([row])=>trailing([before,after].map(
  panel=>measure(panel,"both",null,null,row)))),[[20,20],[null,12],[10,10]]);
assert.deepEqual(benchmarks({rules_bot:false,previous:true,benchmarks:[{label:"Wild"}]}),
  [["Vs Wild","Wild"],["Vs previous","Previous"]]);
assert.deepEqual(frozen,[["Full history","Rules bot"],["Vs Guide","Guide"],["Vs Drift","Drift"],["Vs Old Wild","Old Wild"]]);
const solo={rows:[{...first.rows[0],name:"Full history"},
  ...frozen.slice(1).map(([name],i)=>({name,wins:i+1,matches:10,cutoffs:3,margin:i-2}))]};
assert.deepEqual(frozen.map(([row])=>measure(solo,"share",null,null,row)),[60,10,20,30]);
assert.equal(measure(solo,"margin",null,null,"Vs Guide"),-2);
assert.equal(measure(solo,"share",null,null,"Vs missing"),null);
assert.equal(measure(first,"timeouts"),null);
const old={checkpoint:12,matches:900,cutoffs:900};
const boundary={checkpoint:13,matches:1000,cutoffs:1000};
const current={checkpoint:14,matches:1100,cutoffs:1002,floor_ends:60};
assert.equal(measure(boundary,"floor",null,old),null);
assert.equal(measure(current,"floor",null,boundary),60);
assert.equal(measure(current,"timeouts",null,boundary),2);
assert.equal(measure({...current,matches:1200,floor_ends:65},"floor",null,current),5);
assert.equal(measure(current,"floor",null,current),null);
const history=sharedPoints([{evals:[old,boundary]}]);
const live=endingPoints(history,[{status:current}]);
assert.equal(live.at(-1).id,"live");
assert.equal(live.at(-1).games,1100);
assert.equal(endingPoints(history,[{status:boundary}]),history);
assert.equal(endingPoints(history,[{status:current},{status:boundary}]),history);
assert.equal(history.length,2);
assert.equal(measure({...next,cutoffs:256},"timeouts",null,{matches:3072,cutoffs:128}),12.5);
assert.equal(measure({rows:[{auction:{contracts:0}}]},"made"),null);
console.log("Dashboard checks passed");
