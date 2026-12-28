// Keep the seat-relative encodings identical to echo_player.py.
import {suit,legal,sorted,winner} from "./game.mjs";
function card(row,k,c){
  row[k]=(suit(c)+1)/4;row[k+1]=(c%6+1)/6;
}
export function remember(h,before){
  return [0,1,2,3].map(s=>{
    const row=new Float16Array(256),rel=p=>(p+4-s)%4;
    for(const [p,a] of h.log.slice(0,4))if(a>28)row[rel(p)]=(250+25*(a-29))/1000;
    row[4+rel(h.dealer)]=row[8+rel(h.bidder)]=row[12+h.trump]=1;
    for(let i=0;i<4;i++){
      const p=(i+s)%4;
      row[16+i]=h.melds[p]/300;
      for(const c of h.shown[p])row[160+24*i+c]++;
    }
    for(let i=0;i<2;i++){
      const team=(i+s)%2;
      row[20+i]=h.points[team]/250;row[22+i]=h.delta[team]/1000;
      row[24+i]=before[team]/2000;row[26+i]=h.tricks[team]/12;
      sorted(h.sent[s^(2*i)]).forEach((c,j)=>card(row,32+8*i+2*j,c));
    }
    h.log.slice(5).forEach(([p,c],j)=>{
      card(row,48+24*rel(p)+2*Math.floor(j/4),c);
      if(j%4===0)row[144+j/4]=(rel(p)+1)/4;
    });
    row[156+rel(h.seat)]=1;
    return row;
  });
}
export function observe(g,memory){
  const h=g.h,s=h.seat,rel=p=>(p+4-s)%4,x=new Float16Array(768),allowed=legal(h);
  for(const [i,cards] of [h.hands[s],h.sent[s],h.sent[s^2]].entries())
    for(const c of cards)x[24*i+c]++;
  for(let i=0;i<4;i++){
    const p=(s+i)%4;
    for(const c of h.shown[p])x[72+24*i+c]++;
    x[578+i]=h.melds[p]/300;
  }
  x[560+rel(h.dealer)]=1;
  if(h.bidder!==null)x[564+rel(h.bidder)]=1;
  for(const [p,a] of h.log.slice(0,4)){
    if(a>28)x[432+4*(a-29)+rel(p)]=1;
    else x[556+rel(p)]=1;
  }
  let lead;
  h.log.slice(5).forEach(([p,c],j)=>{
    const i=rel(p);
    x[168+24*i+c]++;
    card(x,640+24*i+2*Math.floor(j/4),c);
    if(j%4===0){lead=suit(c);x[736+j/4]=(i+1)/4;}
    else if(suit(c)!==lead){
      x[600+4*i+lead]=1;
      if(suit(c)!==h.trump)x[600+4*i+h.trump]=1;
    }
  });
  h.trick.forEach(([,c],i)=>x[264+24*i+c]=1);
  for(const c of allowed)if(c<24)x[336+c]=1;
  if(h.trump!==null){
    x.fill(1,408+6*h.trump,414+6*h.trump);x[568+h.trump]=1;
  }
  x[572+["Auction","Trump","Send","Return","Play"].indexOf(h.phase)]=1;
  x[577]=h.bid/1000;x[748]=1;
  if(h.trick.length){
    x[596+rel(winner(h.trick,h.trump))]=1;x[752+suit(h.trick[0][1])]=1;
  }
  x[756+h.trick.length]=1;x[760]=Number(!!h.bid);
  for(let i=0;i<2;i++){
    const team=(s+i)%2;
    x[582+i]=h.points[team]/250;
    x[761+i]=Number(h.tricks[team]>0);
    x[763+i]=h.tricks[team]/12;
    x[765+i]=g.scores[team]/2000;
  }
  x[767]=(64-g.count)/64;
  const history=new Float16Array(memory.length*256);
  memory.forEach((rows,i)=>history.set(rows[s],256*i));
  return {x:x.buffer,history:history.buffer,legal:allowed,phase:h.phase,
    shift:h.phase==="Auction"&&h.bid?(h.bid-250)/25+1:0};
}
