// single-48-match-v5. Cards and actions match game.py and house.py.
const four=fn=>Array.from({length:4},(_,i)=>fn(i));
const suits=four(i=>i);
const range=(lo,hi)=>Array.from({length:Math.max(0,hi-lo)},(_,i)=>lo+i);
export const sorted=cards=>[...cards].sort((a,b)=>a-b);
export const suit=c=>Math.floor(c/6);
export const exchange=h=>h.phase==="Send"||h.phase==="Return";
export const reveal=h=>["Trick","Result","Meld"].includes(h.phase);
export function random(n){
  const a=new Uint32Array(1);
  do{crypto.getRandomValues(a);}while(a[0]>=4294967296-4294967296%n);
  return a[0]%n;
}
export function deal(){
  const deck=[...range(0,24),...range(0,24)];
  for(let i=47;i;i--){
    const j=random(i+1);
    [deck[i],deck[j]]=[deck[j],deck[i]];
  }
  return four(i=>sorted(deck.slice(i*12,i*12+12)));
}
export function meld(cards,trump){
  const n=Array(24).fill(0), shown=n.slice();
  for(const c of cards)n[c]++;
  function show(ids,single,double){
    const count=Math.min(...ids.map(i=>n[i]));
    for(const i of ids)shown[i]=Math.max(shown[i],count);
    return [0,single,double][count];
  }
  const t=6*trump;
  let total=show([t],10,20)+show([20,7],40,300);
  for(const [rank,value] of [[5,100],[3,80],[2,60],[1,40]])
    total+=show(suits.map(i=>6*i+rank),value,value*10);
  for(const i of suits){
    const v=i===trump?40:20;
    total+=show([6*i+2,6*i+3],v,2*v);
  }
  total+=show(range(t+1,t+6),110,1420);
  return [total,shown.flatMap((m,i)=>Array(m).fill(i))];
}
export function winner(trick,trump){
  const lead=suit(trick[0][1]);
  const value=c=>(suit(c)===trump?12:suit(c)===lead?6:0)+c%6;
  return trick.reduce((a,b)=>value(b[1])>value(a[1])?b:a)[0];
}
export function legal(h){
  if(h.phase==="Auction")return [...(h.log.length?[28]:[]),...range(h.bid?30+(h.bid-250)/25:29,60)];
  if(h.phase==="Trump")return [24,25,26,27];
  if(reveal(h))return [];
  const all=[...new Set(h.hands[h.seat])];
  if(exchange(h)||!h.trick.length)return all;
  for(const color of [suit(h.trick[0][1]),h.trump]){
    const required=all.filter(c=>suit(c)===color);
    if(!required.length)continue;
    const high=Math.max(-1,...h.trick.map(([,c])=>suit(c)===color?c:-1));
    const higher=required.filter(c=>c>high);
    return higher.length?higher:required;
  }
  return all;
}
export function hand(dealer,hands=deal()){
  return {hands:hands.map(sorted),dealer,seat:(dealer+1)%4,phase:"Auction",bid:0,bidder:null,trump:null,
    sent:four(()=>[]),log:[],trick:[],last:[],melds:four(()=>0),shown:four(()=>[]),points:[0,0],tricks:[0,0]};
}
export function start(dealer=random(4),hands=deal()){
  return {h:hand(dealer,hands),dealer,deals:[hands],moves:[],scores:[0,0],path:[[0,0]],done:false,winner:null,count:0};
}
function finish(g){
  const h=g.h, team=h.bidder%2;
  h.delta=h.points.map((v,i)=>v+(h.tricks[i]?h.melds[i]+h.melds[i+2]:0));
  if(h.delta[team]<h.bid)h.delta[team]=-h.bid;
  g.scores=g.scores.map((v,i)=>Math.max(-2000,v+h.delta[i]));
  g.path.push(g.scores);
  g.count++;
  if(g.scores[team]<=-2000)g.winner=1-team;
  else if(h.delta[team]>=h.bid&&g.scores[team]>=2000)g.winner=team;
  g.done=g.winner!==null||g.count===64;
}
export function valid(h,cards){
  if(!Array.isArray(cards)||!cards.every(Number.isInteger))return false;
  if(!exchange(h))return cards.length===1&&legal(h).includes(cards[0]);
  const held=h.hands[h.seat].slice();
  return cards.length===4&&cards.every(c=>{
    const i=held.indexOf(c);
    if(i<0)return false;
    held.splice(i,1);
    return true;
  });
}
export function act(g,cards,human=false){
  const h=g.h,s=h.seat,a=cards[0];
  if(g.done||!valid(h,cards))throw Error("Illegal play");
  g.moves.push([human?1:0,...cards]);
  if(exchange(h)){
    for(const c of cards)h.hands[s].splice(h.hands[s].indexOf(c),1);
    h.sent[s]=cards.slice();
    h.hands[s^2]=sorted([...h.hands[s^2],...cards]);
    h.seat=h.bidder;
    if(h.phase==="Send")h.phase="Return";
    else{
      for(const i of suits)[h.melds[i],h.shown[i]]=meld(h.hands[i],h.trump);
      h.phase="Meld";
    }
    return;
  }
  h.log.push([s,a]);
  h.seat=(s+1)%4;
  if(h.phase==="Auction"){
    if(a!==28){h.bidder=s;h.bid=250+(a-29)*25;}
    if(h.log.length===4){h.seat=h.bidder;h.phase="Trump";}
  }else if(h.phase==="Trump"){
    h.trump=a-24;h.seat=s^2;h.phase="Send";
  }else{
    h.hands[s].splice(h.hands[s].indexOf(a),1);
    h.trick.push([s,a]);
    if(h.trick.length===4){
      h.last=h.trick;h.trick=[];h.phase="Trick";
      h.seat=winner(h.last,h.trump);
      const team=h.seat%2;
      h.tricks[team]++;
      for(const [,c] of h.last)h.points[team]+=[0,0,5,5,10,10][c%6];
      if(h.log.length===53){h.points[team]+=10;finish(g);}
    }
  }
}
export function advance(g){
  const h=g.h;
  if(h.phase==="Result"&&!g.done){
    g.deals[g.count]??=deal();
    g.h=hand((h.dealer+1)%4,g.deals[g.count]);
  }else if(h.phase==="Meld"||h.phase==="Trick")h.phase=h.delta?"Result":"Play";
  else throw Error("No reveal");
}
// Persist the original deals and accepted decisions. Rebuild private model memory
// on cold start and undo without asking any model to replay a past choice.
export function replay(saved,remember,undo=false){
  const g=start(saved.dealer,saved.deals[0]);
  g.deals=saved.deals;
  const end=undo?saved.moves.findLastIndex(a=>a[0]):saved.moves.length;
  if(end<0)throw Error("No decision");
  for(const move of saved.moves.slice(0,end)){
    while(reveal(g.h))advance(g);
    act(g,move.slice(1),!!move[0]);
    if(g.h.delta)remember(g.h,g.path[g.count-1]);
  }
  while(undo?reveal(g.h):g.h.phase!==saved.h.phase)advance(g);
  return g;
}
