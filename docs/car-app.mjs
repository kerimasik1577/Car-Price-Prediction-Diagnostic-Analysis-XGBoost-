import {estimate, matches} from "./engine.mjs";

const el = id => document.getElementById(id);
const form = el("the-form");
const gbp = new Intl.NumberFormat("en-GB",{style:"currency",currency:"GBP",maximumFractionDigits:0});
const number = new Intl.NumberFormat("en-GB");
let cfg;

async function load() {
  const response=await fetch("./car-model.json.gz");
  if (!response.ok) throw Error("Could not load the model.");
  const bytes=new Uint8Array(await response.arrayBuffer());
  let json;
  if (bytes[0]===31 && bytes[1]===139) {
    if (!globalThis.DecompressionStream) throw Error("This browser needs an update to load the model.");
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    json=await new Response(stream).json();
  } else json=JSON.parse(new TextDecoder().decode(bytes));
  if(json.schema!==1 || !json.trees.length) throw Error("This model version is not supported.");
  return json;
}

function render() {
  el("error").hidden=true;
  el("warnings").replaceChildren();
  el("warnings").hidden=true;
  el("matches").replaceChildren();
  el("match-table").hidden=true;
  el("price").textContent="—";
  el("match-info").textContent="";
  try {
    const {price,support,row}=estimate(Object.fromEntries(new FormData(form)),cfg);
    const result=matches(row,cfg), notices=[];
    el("price").textContent=gbp.format(price);
    if (!support.known_model) notices.push("This model name was not in training; the estimate uses fallback values.");
    if (support.outside_training_range.length) notices.push("Outside the observed training range: " + support.outside_training_range.join(", ") + ".");
    if (result.kind!=="Same model" || result.rows.length<3) notices.push("Few close same-model listings. Review this estimate with extra care.");
    for (const text of notices) {
      const li=document.createElement("li");li.textContent=text;el("warnings").append(li);
    }
    el("warnings").hidden=!notices.length;
    if (!result.rows.length) el("match-info").textContent="No close historical listings in this dataset.";
    else {
      el("match-info").textContent=result.kind+" · "+result.rows.length+" profiles within ±4 years and ±40,000 miles.";
      for (const c of result.rows) {
        const tr=document.createElement("tr");
        for (const value of [c[0],c[3],number.format(c[4]),gbp.format(c[7])]) {
          const td=document.createElement("td");td.textContent=value;tr.append(td);
        }
        el("matches").append(tr);
      }
      el("match-table").hidden=false;
    }
  } catch (err) {
    el("error").textContent=err.message;el("error").hidden=false;
  }
}

function reset() {
  for (const field of form.elements) if (field.name) field.value=cfg.example[field.name]??"";
  render();
}
form.addEventListener("submit",event=>{event.preventDefault(); if(cfg)render();});
el("example").addEventListener("click",()=>{if(cfg)reset();});
try {
  cfg=await load();
  el("loading").hidden=true;
  el("estimate").disabled=false;
  el("example").disabled=false;
  reset();
} catch(error) {
  el("loading").textContent=error.message+" Reload this page to try again.";
}
