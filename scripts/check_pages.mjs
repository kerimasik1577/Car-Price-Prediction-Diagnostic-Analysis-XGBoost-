import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {estimate,matches} from "../docs/engine.mjs";

const cfg=JSON.parse(gunzipSync(readFileSync(new URL("../docs/car-model.json.gz",import.meta.url))));
const {rows,prices,spot}=JSON.parse(readFileSync(process.argv[2]));
let peak=0;
for(let i=0;i<rows.length;i++){
  const diff=Math.abs(estimate(rows[i],cfg).price-prices[i]);
  assert(diff<0.01,`Listing ${i}: browser/Python difference was £${diff}`);
  peak=Math.max(peak,diff);
}
for(const t of spot){
  const r=estimate(rows[t.i],cfg), c=matches(r.row,cfg);
  assert.deepEqual(r.support,t.support);
  assert.equal(c.kind,t.kind);
  assert.deepEqual(c.rows.map(r=>r[7]),t.match_prices);
}
console.log(`Parity: ${rows.length} prices, ${spot.length} comparable queries; maximum difference £${peak}.`);
