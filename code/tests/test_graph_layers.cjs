// Run with Node.js 18+ from the project directory.
const {readFileSync}=require("node:fs");
const {join}=require("node:path");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const source=readFileSync(join(__dirname,"../scripts/segment_ui/graph.js"),"utf8");
const indexGraphLayers=vm.runInThisContext(source+"\nindexGraphLayers;");
const nodes=[
  {kind:"event"}, {kind:"event"}, {kind:"chunk"}, {kind:"chunk"},
  {kind:"entity", paths:[[2,0],[3,1]]}, {kind:"entity", paths:[[2,0]]},
  {kind:"relation", paths:[[2,0],[3,1]]},
  {kind:"relation", paths:[[2,0]]},
  {kind:"relation", paths:[[2,1]]},
  {kind:"entity", paths:[[2,1]]}
];
const layers=indexGraphLayers(nodes,[
  [0,2,"覆盖"],[1,2,"覆盖"],[1,3,"覆盖"],[0,1,"下一事件"],
  [4,6,"主语"],[6,5,"宾语"],[4,7,"主语"],[7,5,"宾语"],[8,9,"宾语"]
]);
// Shared Chunk 2 has a fact recorded only under event 1.
assert.deepEqual(layers(0).triples,[6,7]);
assert.deepEqual(layers(0).entities,[4,5]);
assert.deepEqual(layers(0).events,[0]);
assert.deepEqual(layers(1).chunks,[2,3]);
assert.deepEqual(layers(1,2).triples,[8]);
assert.deepEqual(layers(1,2).entities,[9]);
assert.deepEqual(layers(2).triples,[6,7,8]);
assert.deepEqual(layers(4).triples,[6,7]);
assert.deepEqual(layers(6).paths.get(6),[[2,0],[3,1]]);
assert.deepEqual(layers(6,2).events,[0]);
assert.deepEqual(layers(8).entities,[9]);
