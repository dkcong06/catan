const test = require("node:test");
const assert = require("node:assert/strict");
const { ReviewWorkspace } = require("../scripts/opening_review.js");

test("editing annotations invalidates earlier approval and stale validation responses", () => {
  const review = new ReviewWorkspace();
  review.replace({schema:1,games:[{id:"first"}]});
  const old = review.revision;
  assert.equal(review.accept({games:[{status:"eligible"}]},old),true);
  review.changed();
  assert.equal(review.report,null);
  assert.equal(review.accept({games:[{status:"eligible"}]},old),false);
  review.replace({schema:1,games:[{id:"second"}]});
  assert.equal(review.accept({games:[{status:"eligible"}]},old),false);
});

test("review bounds and response mismatch preserve the current collection", () => {
  const review = new ReviewWorkspace();
  for(const invalid of [null,{},[],{schema:1,games:[]},{schema:1,games:[null]},{schema:1,games:Array(129).fill({})}])
    assert.throws(()=>review.replace(invalid));
  review.replace({schema:1,games:[{id:"first"}]});
  assert.throws(()=>review.accept({games:[]},review.revision));
  assert.equal(review.report,null);
  assert.equal(review.collection.games[0].id,"first");
});
