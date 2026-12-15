const lower = v => v == null ? "" : String(v).normalize("NFKC").trim().toLowerCase()
  .replace(/ß/g, "ss").replace(/ς/g, "σ").replace(/\s+/g, " ");
const fields = {
  mileage: [0, 2000000, true], owners: [0, 100, true], engine_l: [0, 20, false],
  doors: [1, 12, true], seats: [1, 99, true]
};
const known = (obj, key) => Object.hasOwn(obj, key);

export function features(raw, cfg) {
  const title = lower(raw.title);
  if (!title || title.length > 120) throw Error("Enter a make and model (1–120 characters).");
  let [brand, ...parts] = title.split(" "), model = parts.join(" ");
  for (const prefix of cfg.multiword) {
    const spelling = [prefix, prefix.replaceAll(" ", "-")].find(p => title === p || title.startsWith(p + " "));
    if (!spelling) continue;
    brand = prefix === "range rover" ? "land rover" : prefix;
    model = prefix === "range rover" ? title : title.slice(spelling.length).trim();
    break;
  }
  const out = {title, brand, model_key: (brand + " " + model).trim()};
  for (const [key, [lo, hi, integer]] of Object.entries({...fields, year:[1886,cfg.state.reference_year,true]})) {
    const input = key === "engine_l" ? lower(raw[key]).replace(/\s*l$/, "") : lower(raw[key]);
    if (!input && key !== "year" && key !== "mileage") {out[key] = null; continue;}
    const v = Number(input);
    if (!input || !Number.isFinite(v) || v < lo || v > hi || (integer && !Number.isInteger(v))) {
      throw Error("Invalid " + (key === "engine_l" ? "engine size" : key) + ".");
    }
    out[key] = v;
  }
  for (const col of cfg.categorical) out[col] = lower(raw[col]);
  out.age = Math.max(1, cfg.state.reference_year - out.year);
  out.miles_per_year = out.mileage / out.age;
  out.engine_per_age = out.engine_l === null ? null : out.engine_l / out.age;
  return out;
}

export function estimate(input, cfg) {
  const row = features(input, cfg);
  const s = cfg.state;
  const values = cfg.numeric.map(key => row[key] ?? s.medians[key]);
  for (const key of cfg.categorical) for (const level of s.levels[key]) values.push(Number(row[key] === level));
  for (const key of cfg.high) {
    const map = s.encoding.maps[key];
    values.push(known(map, row[key]) ? map[row[key]] : s.encoding.prior);
  }
  const x = Float32Array.from(values);
  let score = Math.fround(cfg.baseScore);
  for (const [left,right,ids,threshold,missingLeft] of cfg.trees) {
    let at = 0;
    while (left[at] >= 0) {
      const value = x[ids[at]];
      at = (Number.isNaN(value) ? missingLeft[at] : value < Math.fround(threshold[at])) ? left[at] : right[at];
    }
    score = Math.fround(score + Math.fround(threshold[at]));
  }
  const support = {
    known_model: known(s.encoding.maps.model_key,row.model_key),
    known_brand: known(s.encoding.maps.brand,row.brand),
    outside_training_range: ["year","mileage"].filter(k => row[k]<s.ranges[k][0] || row[k]>s.ranges[k][1])
  };
  return {price:Math.max(0,Math.expm1(score)), support, row};
}

export function matches(row, cfg) {
  const eligible = cfg.comparables.map(x => ({x, y:Math.abs(x[3]-row.year), m:Math.abs(x[4]-row.mileage)}))
    .filter(o => o.y <= cfg.yearWindow && o.m <= cfg.mileageWindow);
  let results = eligible.filter(o => o.x[1] === row.model_key), kind = "Same model";
  if (!results.length) {
    results = eligible.filter(o => o.x[2] === row.brand);
    kind = results.length ? "Same make only" : "No close comparables";
  }
  const dist = o => o.y/cfg.yearWindow + o.m/cfg.mileageWindow
    + (row.fuel && row.fuel !== o.x[5] ? .25 : 0) + (row.gearbox && row.gearbox !== o.x[6] ? .25 : 0);
  results.sort((a,b) => dist(a)-dist(b) || a.y-b.y || a.m-b.m || (a.x[9]<b.x[9]?-1:a.x[9]>b.x[9]?1:0));
  return {kind, rows:results.slice(0,5).map(o=>o.x)};
}
