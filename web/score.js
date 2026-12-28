// Only the public result travels in the link. No room ID, device key or cards.
export function resultOf(r){
  const names=r.resultNames||r.names;
  const player=i=>names[i]||(r.botNames?.[i]||"Echo")+" #"+r.checkpoints[i];
  const teams=[0,1].map(i=>!names[i]&&!names[i+2]&&player(i)===player(i+2)
    ?player(i):player(i)+" + "+player(i+2));
  if(teams[0]===teams[1])teams.forEach((s,i)=>teams[i]=s+(i?" · E/W":" · N/S"));
  return [teams,r.winner,r.scorePath];
}

export function scoreHash(result){
  const bytes=new TextEncoder().encode(JSON.stringify(result));
  return "#score="+btoa(String.fromCharCode(...bytes)).replaceAll("+","-").replaceAll("/","_").replace(/=+$/,"");
}

export function readScore(hash){
  if(!/^#score=[\w-]{1,3000}$/.test(hash))return null;
  try{
    const bytes=atob(hash.slice(7).replaceAll("-","+").replaceAll("_","/"));
    const data=JSON.parse(new TextDecoder().decode(Uint8Array.from(bytes,c=>c.charCodeAt(0))));
    const [teams,winner,rows]=data;
    if(!Array.isArray(data)||data.length!==3||![null,0,1].includes(winner)||
      !Array.isArray(teams)||teams.length!==2||!teams.every(t=>typeof t==="string"&&t.length>0&&t.length<=80&&!/[\x00-\x1f]/.test(t))||
      !Array.isArray(rows)||rows.length<2||rows.length>65||
      !rows.every(row=>Array.isArray(row)&&row.length===2&&row.every(n=>Number.isInteger(n)&&n>=-2000&&n<=500000&&n%5===0))||
      rows[0].some(n=>n!==0))return null;
    return data;
  }catch{return null;}
}

const fmt=n=>n.toLocaleString("en-US").replace("-","−");
const esc=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const colors=["#94c5ff","#ffa294"],gold="#f4c274",light="#fffaf0",muted="#c2c5d2";
function mark(i,x,y,r){
  return i===0?'<circle cx="'+x+'" cy="'+y+'" r="'+r+'"/>':
    '<path d="M'+x+' '+(y-r*1.22)+'l'+r*1.22+' '+r*1.22+' -'+r*1.22+' '+r*1.22+' -'+r*1.22+' -'+r*1.22+'Z"/>';
}

export function chart([teams,winner,path],mobile=false){
  const W=mobile?400:720,H=mobile?418:480,pad=mobile?18:30;
  const total=path.length-1,final=path.at(-1);
  const low=Math.min(0,...path.flat()),high=Math.max(2000,...path.flat());
  const step=[500,1000,2000,2500,5000,10000,20000,50000,100000].find(k=>(high-low)/k<=6.5);
  const bottom=H-46,top=mobile?169:198,left=mobile?57:78,right=W-pad-3;
  const min=Math.floor(low/step)*step,max=high+step*.16;
  const x=h=>left+(right-left)*h/total, y=p=>bottom-(bottom-top)*(p-min)/(max-min);
  const text=(a,b,s,size,color=muted,anchor="start",weight=500,extra="")=>
    `<text x="${a}" y="${b}" fill="${color}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}" ${extra}>${esc(String(s))}</text>`;
  const desc=teams.map((t,i)=>t+" "+fmt(final[i])+(winner===i?" wins":"")).join(", ");
  let svg=`<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${esc(desc)}" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Segoe UI,Arial,sans-serif">
   <rect width="100%" height="100%" fill="#18233a"/>
   <path d="M${pad} 53H${W-pad}" stroke="#465167"/>`;
  svg+=text(pad,34,"♠",24,gold)+text(pad+25,34,"Pinochle",21,light,"start",650,'font-family="Georgia,serif" font-style="italic"');
  svg+=text(W-pad,33,(winner===null?"Hand limit  ·  ":"")+total+(total===1?" hand":" hands"),mobile?15:17,muted,"end",600);
  teams.forEach((name,i)=>{
    const a=pad+i*(W/2-pad/2),b=mobile?80:88,size=mobile?15:19,slot=W/2-pad*1.5-22;
    const fit=name.length*size*.58>slot?`textLength="${slot}" lengthAdjust="spacingAndGlyphs"`:"";
    svg+=`<g fill="${colors[i]}">${mark(i,a+6,b-5,5)}</g>`+text(a+19,b,name,size,colors[i],"start",650,fit);
    const digits=fmt(final[i]),fs=Math.min(mobile?36:46,(slot-14)/(.6*digits.length));
    svg+=text(a,b+(mobile?40:51),digits,fs,light,"start",700);
    if(i===winner){
      const reason=final[1-winner]<=-2000?"Rivals’ −2,000 loss":"Won on bid · 2,000+";
      svg+=text(a,b+(mobile?61:77),reason,mobile?14:17,gold,"start",600);
      const end=a+Math.min(slot+12,fs*(digits.length*.57-(digits.includes(",")?.28:0))+14);
      svg+=`<g transform="translate(${end} ${b+(mobile?15:21)}) scale(${mobile?.8:1})" fill="${gold}"><title>Winner</title><path d="M0 4l8 6 6-10 6 10 8-6-4 16H4ZM4 23H24V26H4Z"/></g>`;
    }
  });
  const grid=new Set([0,2000]);
  for(let p=min;p<=high;p+=step)if(Math.abs(y(p)-y(2000))>17&&Math.abs(y(p)-y(0))>17)grid.add(p);
  for(const p of grid){
    const pos=y(p),goal=p===2000;
    svg+=`<path d="M${left} ${pos}H${right}" stroke="${goal?gold:p===0?"#828ca4":"#39475f"}" ${goal?'stroke-dasharray="5 5" stroke-opacity=".72"':""}/>`;
    svg+=text(left-10,pos+4,fmt(p),mobile?13:15,goal?gold:muted,"end");
  }
  const gap=Math.ceil(total/(mobile?6:10));
  svg+=text(left-10,H-16,"Hand",mobile?13:15,muted,"end",600);
  for(let h=0;h<=total;h++){
    if(h&&h!==total&&(h%gap!==0||total-h<gap*.7))continue;
    svg+=text(x(h),H-16,h,mobile?13:15,muted,"middle");
  }
  for(const i of [0,1]){
    const points=path.map((v,h)=>[x(h),y(v[i])]);
    svg+=`<polyline points="${points.map(q=>q.join(",")).join(" ")}" fill="none" stroke="${colors[i]}" stroke-width="${mobile?3:3.6}" stroke-linejoin="round" stroke-linecap="round"/>`;
    svg+=`<g stroke="#18233a" stroke-width="1.5" fill="${colors[i]}">`;
    points.forEach(([a,b],h)=>{
      if(h===total||total<=(mobile?24:40))svg+=mark(i,a,b,h===total?6:mobile?3.5:4);
    });
    svg+="</g>";
  }
  return svg+"</svg>";
}

export function renderScore(node,result,standalone=false,linkBase=location.origin+"/play"){
  const [teams,,rows]=result;
  node.innerHTML='<div class="matchPlot">'+chart(result)+chart(result,true)+'</div>'+
    '<div class="export"><button type="button" data-save>Save image</button>'+
    (standalone?'<a href="/play">Play</a>':'<button type="button" data-share>Copy link</button>')+'</div>'+
    '<details><summary>Scores by hand</summary><table><thead><tr><th>Hand</th>'+
    teams.map(s=>'<th scope="col">'+esc(s)+'</th>').join("")+'</tr></thead><tbody>'+
    rows.map(([a,b],h)=>'<tr><th scope="row">'+h+'</th><td>'+fmt(a)+'</td><td>'+fmt(b)+'</td></tr>').join("")+'</tbody></table></details>';
  const save=node.querySelector("[data-save]");
  save.onclick=async()=>{
    try{
      const img=new Image();
      img.src="data:image/svg+xml;charset=utf-8,"+encodeURIComponent(chart(result));
      await img.decode();
      const canvas=document.createElement("canvas");
      canvas.width=img.naturalWidth*3;canvas.height=img.naturalHeight*3;
      canvas.getContext("2d").drawImage(img,0,0,canvas.width,canvas.height);
      const a=document.createElement("a");
      a.download="Pinochle-"+rows.at(-1).join("-")+".png";
      a.href=canvas.toDataURL("image/png");
      a.click();
    }catch{save.textContent="Save failed · Retry";}
  };
  const copy=node.querySelector("[data-share]");
  if(copy)copy.onclick=async()=>{
    const url=linkBase+scoreHash(result);
    try{await navigator.clipboard.writeText(url);}
    catch{
      const input=document.createElement("input");
      input.value=url;copy.after(input);input.select();
      if(!document.execCommand("copy")){copy.textContent="Select link";return;}
      input.remove();
    }
    copy.textContent="Copied";
  };
}
