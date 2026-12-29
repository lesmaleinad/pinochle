export function setupTheme(){
  const root=document.documentElement;
  const button=document.createElement("button");
  button.type="button";
  button.id="theme";
  const render=()=>{
    const light=root.dataset.theme==="light";
    button.title=light?"Switch to dark mode":"Switch to light mode";
    button.setAttribute("aria-label",button.title);
    button.innerHTML='<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8">'+
      (light?'<path d="M21 13A9 9 0 0 1 11 3a7.5 7.5 0 0 0 10 10Z"/>':
        '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>')+'</svg>';
  };
  button.onclick=()=>{
    root.dataset.theme=root.dataset.theme==="light"?"dark":"light";
    try{localStorage.setItem("pinochle-theme",root.dataset.theme)}catch{}
    render();
  };
  const sync=()=>{
    try{root.dataset.theme=localStorage.getItem("pinochle-theme")==="light"?"light":"dark"}catch{}
    render();
  };
  window.addEventListener("storage",event=>{
    if(event.key==="pinochle-theme"||event.key===null)sync();
  });
  window.addEventListener("pageshow",event=>{if(event.persisted)sync()});
  render();
  document.querySelector("header .line").append(button);
}

export const seats=["North","East","South","West"], suits=[..."♣♦♥♠"];
export const suitNames=["clubs","diamonds","hearts","spades"];
const rank=c=>["9","J","Q","K","10","A"][c%6];
export const card=c=>rank(c)+suits[Math.floor(c/6)];
export const cardName=c=>rank(c)+" of "+suitNames[Math.floor(c/6)];
export function seatLabels(names){
  // Both servers store "Player" when the name field is left blank.
  const labels=seats.map((seat,i)=>names[i]&&names[i]!=="Player"?names[i]:seat);
  const keys=labels.map(name=>name.toLowerCase());
  return labels.map((name,i)=>name!==seats[i]&&keys.some((key,j)=>i!==j&&key===keys[i])
    ?name+" ("+seats[i][0]+")":name);
}
export function bidResult(bidder,scores,labels=seats){
  if(bidder==null)return "Hand result";
  return labels[bidder]+(scores[bidder%2]<0?" went set":" made the bid");
}
export function tile(c,cls=""){
  return '<span role="img" aria-label="'+cardName(c)+'" class="card '+cls+([1,2].includes(Math.floor(c/6))?' red':'')+'"><b>'+rank(c)+'</b><i>'+suits[Math.floor(c/6)]+'</i></span>';
}
export function meldTable(shown,melds,labels=seats){
  return '<div class="surface meldTable">'+labels.map((name,s)=>
    '<div class="meldSeat t'+s%2+' pos'+s+'"><div><b>'+name+'</b> <strong>'+melds[s]+'</strong></div>'+
    '<div class="meldCards">'+shown[s].map(c=>tile(c)).join("")+'</div></div>'
  ).join("")+'</div>';
}
export function replayFrames(frames){
  const i=frames.findIndex(f=>f.phase==="Play");
  if(i<0||!frames[i].shown)return frames;
  return [...frames.slice(0,i),{...frames[i],phase:"Meld",action:null},...frames.slice(i)];
}
