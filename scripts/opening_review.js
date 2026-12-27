"use strict";

class ReviewWorkspace {
  constructor() { this.collection = null; this.report = null; this.revision = 0; }
  replace(collection) {
    if (!collection || collection.schema !== 1 || !Array.isArray(collection.games) ||
        collection.games.length < 1 || collection.games.length > 128 ||
        collection.games.some(game => !game || typeof game !== "object" || Array.isArray(game)))
      throw new Error("Use schema 1 with 1–128 game objects");
    this.collection = collection; this.changed();
  }
  changed() { this.revision++; this.report = null; }
  accept(report, revision) {
    if (revision !== this.revision) return false;
    if (!report || !Array.isArray(report.games) || report.games.length !== this.collection.games.length)
      throw new Error("Validation response does not match this collection");
    this.report = report; return true;
  }
}
if (typeof module !== "undefined") module.exports = { ReviewWorkspace };

if (typeof document !== "undefined") {
  const el = id => document.getElementById(id);
  const workspace = new ReviewWorkspace(), checks = ["source_layout","action_order","coordinates","public_information"];
  const colors = ["#2589c8","#dc6755","#e2a63b","#696c7d"];
  const terrains = {wood:"#287b53",sheep:"#a0c46d",wheat:"#eacb67",brick:"#c47755",ore:"#a7b5b7",desert:"#ddcfb0"};
  let geometry = null, selected = 0, position = 0;
  const proofs = new Map();
  const contentKey = game => JSON.stringify(Object.fromEntries(Object.entries(game).filter(([key])=>key!=="review"&&key!=="split")));
  const canvas = el("board"), ctx = canvas.getContext("2d");
  const text = (id, value) => { el(id).textContent = value; };
  function message(value, warning = false) { text("message",value);el("message").className=warning?"warning":"good"; }
  function current() { return workspace.collection && workspace.collection.games[selected]; }
  function xy(point) { return [450+point[0]*55,285+point[1]*55]; }
  function label(value, point, size, color) {
    ctx.fillStyle=color;ctx.font="600 "+size+"px system-ui";ctx.textAlign="center";ctx.textBaseline="middle";ctx.fillText(String(value),...point);
  }
  function render() {
    const game = current(), report = workspace.report && workspace.report.games[selected];
    text("review-blocks",report?(report.error||report.blocks.join(" · ")||"Reviewed content is eligible."):"Validate this draft to see its review requirements.");
    text("position",position+" / "+(report && report.trace ? report.trace.length : 0)+" actions");
    el("moves").replaceChildren(); el("evidence").replaceChildren();
    text("hand",report && report.expert_hand?"Reconstructed expert starting hand (wood, sheep, wheat, brick, ore): "+report.expert_hand.join(", "):"Validate the prefix to inspect its reconstructed state.");
    ctx.clearRect(0,0,900,590);
    if (!game || !geometry || !report || !report.trace) {
      label("Validate a game to inspect its board",[450,280],20,"#5b7063");return;
    }
    const trace = report.trace, state = position ? trace[position-1] : null, board = game.board;
    geometry.tile_vertices.forEach((vertices,tile)=>{
      ctx.beginPath(); vertices.forEach((v,i)=>{const p=xy(geometry.vertex_positions[v]);if(i)ctx.lineTo(...p);else ctx.moveTo(...p);});
      ctx.closePath();ctx.fillStyle=terrains[board.resources[tile]]||"#ccc";ctx.fill();ctx.strokeStyle="white";ctx.stroke();
      label(board.numbers[tile]||"D",xy(geometry.tile_positions[tile]),19,[6,8].includes(board.numbers[tile])?"#9d1c25":"#183b32");
    });
    geometry.port_positions.forEach((p,i)=>label(board.ports[i],xy(p),12,"#183b32"));
    geometry.edge_vertices.forEach(([a,b],edge)=>{
      if(!state || state.roads[edge]<0)return;
      ctx.beginPath();ctx.moveTo(...xy(geometry.vertex_positions[a]));ctx.lineTo(...xy(geometry.vertex_positions[b]));ctx.strokeStyle=colors[state.roads[edge]];ctx.lineWidth=7;ctx.stroke();
    });
    geometry.vertex_positions.forEach((p,v)=>{
      const point=xy(p);
      if(state && state.vertices[v]>=0){ctx.beginPath();ctx.arc(...point,8,0,Math.PI*2);ctx.fillStyle=colors[state.vertices[v]];ctx.fill();ctx.strokeStyle="#183b32";ctx.lineWidth=1;ctx.stroke();}
      label(v,[point[0],point[1]-13],9,"#183b32");
    });
    trace.forEach(move=>{
      const button=document.createElement("button");
      button.textContent=move.step+" · P"+(move.seat+1)+" "+move.kind+" "+move.location+(move.expert?" · expert":"");
      if(move.step===position)button.className="current";
      button.addEventListener("click",()=>{position=move.step;render();});el("moves").append(button);
    });
    for(const evidence of Array.isArray(game.source.evidence)?game.source.evidence:[]){
      if(!evidence || typeof evidence.seconds!=="number" || !Number.isFinite(evidence.seconds) || typeof evidence.scope!=="string")continue;
      const row=document.createElement("div"), link=document.createElement("a");
      const url=new URL(game.source.url);
      if(url.protocol!=="https:")continue;
      if(["www.youtube.com","youtube.com","youtu.be","m.youtube.com"].includes(url.hostname))url.searchParams.set("t",String(Math.floor(evidence.seconds))+"s");
      link.href=url.toString();link.target="_blank";link.rel="noopener noreferrer";link.textContent=evidence.seconds+"s";
      row.append(link,document.createTextNode(" · "+evidence.scope));el("evidence").append(row);
    }
  }
  function selectGame() {
    const game=current(); if(!game)return;
    position=0; const review=game.review || {};
    el("split").value=game.split || "development";el("reviewer").value=review.reviewer || "";el("notes").value=review.notes || "";
    for(const key of checks)el(key).checked=review[key]===true;
    render();
  }
  function replace(data) {
    workspace.replace(data);selected=0;
    el("game").replaceChildren();
    data.games.forEach((game,i)=>{const option=document.createElement("option");option.value=String(i);option.textContent=String(game.id || "Unnamed game");el("game").append(option);});
    el("json").value=JSON.stringify(data,null,2);selectGame();message("Loaded draft. Validate before inspecting or exporting.");
  }
  function editReview() {
    const game=current();if(!game)return;
    game.split=el("split").value;game.review={reviewer:el("reviewer").value,notes:el("notes").value,reviewed_at:new Date().toISOString(),content_hash:proofs.get(contentKey(game))||""};
    for(const key of checks)game.review[key]=el(key).checked;
    workspace.changed();el("json").value=JSON.stringify(workspace.collection,null,2);
    message("Review changed. Validate again to refresh eligibility.");render();
  }
  el("game").addEventListener("change",()=>{selected=Number(el("game").value);selectGame();});
  for(const id of [...checks,"split","reviewer","notes"])el(id).addEventListener("change",editReview);
  el("attest").addEventListener("click",editReview);
  el("json").addEventListener("input",()=>{workspace.changed();message("Unapplied JSON edits. Apply them before validation.",true);});
  el("parse").addEventListener("click",()=>{try{replace(JSON.parse(el("json").value));}catch(error){message(error.message,true);}});
  el("file").addEventListener("change",async()=>{
    try{const file=el("file").files[0];if(!file)return;if(file.size>2000000)throw new Error("Use a file smaller than 2 MB");replace(JSON.parse(await file.text()));}
    catch(error){message(error.message,true);}
  });
  el("validate").addEventListener("click",async()=>{
    try {
      // Apply editor text as the single source of truth before submitting it.
      const previousSelection=selected;
      replace(JSON.parse(el("json").value));
      selected=Math.min(previousSelection,workspace.collection.games.length-1);el("game").value=String(selected);selectGame();
      const revision=workspace.revision;
      const response=await fetch("/api/review/validate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(workspace.collection)});
      const report=await response.json();if(!response.ok)throw new Error(report.error || "Validation failed");
      if(!workspace.accept(report,revision))return;
      proofs.clear();
      report.games.forEach((game,i)=>{if(game.content_hash)proofs.set(contentKey(workspace.collection.games[i]),game.content_hash);});
      message(report.games.map(game=>game.id+": "+game.status+(game.error?" — "+game.error:game.blocks.length?" ("+game.blocks.length+" review requirements)":"")).join("\n")+"\n"+(report.exportable?"Eligible for explicit offline export. No training started.":"Export blocked until every game is resolved. Select a game to see its requirements."),!report.exportable);
      render();
    }catch(error){message(error.message,true);}
  });
  el("previous").addEventListener("click",()=>{position=Math.max(0,position-1);render();});
  el("next").addEventListener("click",()=>{const r=workspace.report&&workspace.report.games[selected];if(r&&r.trace){position=Math.min(r.trace.length,position+1);render();}});
  el("save").addEventListener("click",()=>{
    try{const data=JSON.parse(el("json").value);const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));const link=document.createElement("a");link.href=url;link.download="catan-opening-annotations.json";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
    catch(error){message(error.message,true);}
  });
  canvas.addEventListener("click",event=>{
    if(!geometry)return;const rect=canvas.getBoundingClientRect(),x=(event.clientX-rect.left)*900/rect.width,y=(event.clientY-rect.top)*590/rect.height;
    let best=null,distance=20;geometry.vertex_positions.forEach((p,v)=>{const point=xy(p),d=Math.hypot(point[0]-x,point[1]-y);if(d<distance){distance=d;best=v;}});
    if(best!==null)text("vertex-readout","Engine vertex "+best+". Adjacent edges: "+geometry.edge_vertices.map((pair,e)=>pair.includes(best)?e:null).filter(e=>e!==null).join(", ")+".");
  });
  fetch("/api/review/source").then(async response=>{const data=await response.json();if(!response.ok)throw new Error(data.error);geometry=data.geometry;if(data.collection)replace(data.collection);else message("Open an annotation JSON file to begin.");}).catch(error=>message(error.message,true));
}
