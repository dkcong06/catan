const test = require("node:test");
const assert = require("node:assert/strict");
const { ReplayTimeline, sessionDiagnostics } = require("../scripts/game_viewer.js");

test("rewinding changes playback only and preserves the recorded future", () => {
  const replay = new ReplayTimeline({step:0});
  replay.append({step:1,event:{label:"first"}});
  replay.append({step:2,event:{label:"second"}});
  assert.equal(replay.seek(0).step, 0);
  assert.equal(replay.frames.length, 3);
  assert.equal(replay.seek(1).event.label, "first");
  assert.equal(replay.seek(2).event.label, "second");
  replay.append({step:3,terminated:true,winner:1});
  assert.equal(replay.current.winner, 1);
});

test("duplicate/out-of-order frames and invalid seeks cannot corrupt history", () => {
  const replay = new ReplayTimeline({step:0});
  replay.append({step:1});
  for(const frame of [{step:1},{step:3},null])assert.throws(()=>replay.append(frame));
  for(const index of [-1,2,0.5,NaN])assert.throws(()=>replay.seek(index));
  assert.equal(replay.frames.length,2);
  assert.equal(replay.current.step,1);
});

test("terminal wins and action caps both close the replay", () => {
  for(const closure of [{terminated:true},{truncated:true}]){
    const replay=new ReplayTimeline({step:0});
    replay.append({step:1,...closure});
    assert.throws(()=>replay.append({step:2}));
    assert.equal(replay.seek(0).step,0);
  }
});

test("finite 5000-action timeline accepts the final frame and rejects overflow", () => {
  const replay=new ReplayTimeline({step:0});
  for(let i=1;i<=5000;i++)replay.append({step:i});
  assert.equal(replay.frames.length,5001);
  assert.throws(()=>replay.append({step:5001}));
  assert.throws(()=>new ReplayTimeline({step:1}));
});

test("an in-flight live response preserves a paused or rewound playback position", () => {
  const replay=new ReplayTimeline({step:0});
  replay.append({step:1});
  replay.seek(0);
  replay.append({step:2},false);
  assert.equal(replay.position,0);
  assert.equal(replay.frames.length,3);
  assert.equal(replay.seek(2).step,2);
});

test("session diagnostics count per-seat decisions only through the viewed action", () => {
  const frames=[{step:0},
    {step:1,event:{player:0,winning:[],missed_win:false,opening:{pips:8,best_legal_pips:12}}},
    {step:2,event:{player:1,winning:[{action:4}],missed_win:true}},
    {step:3,event:{player:0,winning:[{action:8},{action:9}],missed_win:false}}];
  assert.deepEqual(sessionDiagnostics(frames,1,3),[
    {opportunities:0,missed:0,openings:["8/12"]},
    {opportunities:0,missed:0,openings:[]},
    {opportunities:0,missed:0,openings:[]}]);
  const latest=sessionDiagnostics(frames,3,3);
  assert.equal(latest[0].opportunities,1);
  assert.equal(latest[1].missed,1);
  assert.equal(latest[0].missed,0);
});
