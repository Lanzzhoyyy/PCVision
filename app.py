"""PCVision web app.   python app.py   ->   http://127.0.0.1:5000

Flow: capture (laptop webcam pointed at a phone screen) or upload an image
  -> classifier names the category -> user confirms the exact model
  -> add parts to the build -> expert system checks compatibility and explains.
"""
import os

import cv2
import numpy as np
from flask import Flask, jsonify, request

import expert
import kb
from classifier import MODEL_PATH, ComponentClassifier

app = Flask(__name__)
_clf = None


def get_classifier():
    global _clf
    if _clf is None:
        if not os.path.exists(MODEL_PATH):
            print("No trained model found; training on synthetic images (run train.py for real photos)...")
            import train
            imgs, labels = train.build_training_set()
            ComponentClassifier().fit(imgs, labels).save()
        _clf = ComponentClassifier.load()
    return _clf


@app.get("/")
def index():
    return PAGE


@app.get("/api/parts")
def parts():
    cat = request.args.get("category", "")
    if cat not in kb.CATEGORIES:
        return jsonify(error="unknown category"), 400
    q = request.args.get("q", "").strip()
    names = [n for n, _ in kb.search(cat, q, 50)] if q else kb.list_parts(cat)
    return jsonify(parts=names)


@app.post("/api/classify")
def classify():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="no image"), 400
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="could not read image"), 400
    pred = get_classifier().predict(img)
    pred["parts"] = kb.list_parts(pred["category"])
    return jsonify(pred)


@app.post("/api/check")
def check():
    data = request.get_json(force=True)
    report = expert.check_build(data.get("build", {}), data.get("psu_watts") or None)
    return jsonify(report.to_dict())


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PCVision</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e3e6ec;--acc:#2f5bea;
--err:#c62828;--warn:#b26a00;--info:#1565c0;--ok:#2e7d32}
@media(prefers-color-scheme:dark){:root{--bg:#12151c;--card:#1b2029;--ink:#e8ebf2;--mute:#9aa4b5;--line:#2a3140;--acc:#6b8cff;
--err:#ef7b7b;--warn:#e6b05a;--info:#7fb4ff;--ok:#74c777}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header{padding:18px 24px;border-bottom:1px solid var(--line);background:var(--card)}
header h1{margin:0;font-size:20px}header p{margin:2px 0 0;color:var(--mute);font-size:13px}
main{max-width:1100px;margin:0 auto;padding:20px;display:grid;gap:16px;grid-template-columns:1fr 1fr}
@media(max-width:800px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.card h2{margin:0 0 10px;font-size:15px}
.full{grid-column:1/-1}
button{background:var(--acc);color:#fff;border:0;border-radius:7px;padding:8px 14px;font:inherit;cursor:pointer}
button.sec{background:transparent;color:var(--ink);border:1px solid var(--line)}
button:disabled{opacity:.5;cursor:default}
select,input[type=text],input[type=number]{width:100%;padding:8px;border:1px solid var(--line);border-radius:7px;background:var(--bg);color:var(--ink);font:inherit}
video,canvas.prev{width:100%;max-height:240px;background:#000;border-radius:8px;object-fit:contain}
.row{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}.mute{color:var(--mute);font-size:13px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--acc)}
.pred{display:grid;grid-template-columns:90px 1fr 44px;gap:8px;align-items:center;font-size:13px;margin:3px 0}
.build li{display:flex;justify-content:space-between;gap:8px;padding:6px 0;border-bottom:1px solid var(--line)}
.build{list-style:none;margin:0;padding:0}
.verdict{font-weight:700;font-size:17px;padding:10px 12px;border-radius:8px;margin-bottom:10px}
.v-INCOMPATIBLE{background:color-mix(in srgb,var(--err) 15%,transparent);color:var(--err)}
.v-COMPATIBLE_WITH_NOTES{background:color-mix(in srgb,var(--warn) 15%,transparent);color:var(--warn)}
.v-COMPATIBLE{background:color-mix(in srgb,var(--ok) 15%,transparent);color:var(--ok)}
.f{border-left:4px solid var(--line);padding:6px 10px;margin:8px 0}
.f.error{border-color:var(--err)}.f.warning{border-color:var(--warn)}.f.info{border-color:var(--info)}.f.ok{border-color:var(--ok)}
.f b{font-size:13px}.f .t{font-size:13px;color:var(--mute)}
.warnbox{background:color-mix(in srgb,var(--warn) 14%,transparent);padding:8px 10px;border-radius:7px;margin:8px 0;font-size:13px}
</style></head><body>
<header><h1>PCVision</h1><p>Intelligent hardware identification and compatibility advisor</p></header>
<main>
<section class="card"><h2>1. Show a component</h2>
 <p class="mute">Show a saved photo on your phone to the laptop webcam, or upload an image.</p>
 <video id="cam" autoplay playsinline muted style="display:none"></video>
 <canvas id="prev" class="prev" style="display:none"></canvas>
 <div class="row">
  <button id="camBtn" class="sec">Start camera</button>
  <button id="snapBtn" disabled>Capture</button>
  <label class="sec" style="border:1px solid var(--line);border-radius:7px;padding:8px 14px;cursor:pointer">Upload image
   <input id="file" type="file" accept="image/*" hidden></label>
 </div>
 <div id="camMsg" class="mute"></div>
</section>
<section class="card"><h2>2. Confirm the part</h2>
 <div id="predBox" class="mute">Waiting for an image...</div>
 <div id="confirm" style="display:none">
  <div class="warnbox" id="rejectMsg" style="display:none"></div>
  <label class="mute">Category</label>
  <select id="cat"><option>cpu</option><option>motherboard</option><option>ram</option><option>gpu</option></select>
  <label class="mute">Exact model (type to filter)</label>
  <input type="text" id="q" placeholder="e.g. 5600X">
  <select id="model" size="5" style="margin-top:6px"></select>
  <div class="row"><button id="addBtn">Add to build</button></div>
 </div>
</section>
<section class="card"><h2>3. Your build</h2>
 <ul class="build" id="build"></ul>
 <div id="empty" class="mute">No parts yet.</div>
 <label class="mute" style="display:block;margin-top:10px">Power supply wattage (optional)</label>
 <input type="number" id="psu" placeholder="e.g. 650" min="0">
 <div class="row"><button id="checkBtn">Check compatibility</button></div>
</section>
<section class="card"><h2>4. Result</h2><div id="result" class="mute">Add parts and press "Check compatibility".</div></section>
</main>
<script>
const $=id=>document.getElementById(id);let build={},stream=null;
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function loadParts(){
 const r=await fetch('/api/parts?category='+$('cat').value+'&q='+encodeURIComponent($('q').value));
 const j=await r.json();$('model').innerHTML=j.parts.map(p=>`<option>${esc(p)}</option>`).join('');
 if(j.parts.length)$('model').selectedIndex=0;}
$('cat').onchange=loadParts;$('q').oninput=loadParts;
$('camBtn').onclick=async()=>{
 try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'}});
  $('cam').srcObject=stream;$('cam').style.display='block';$('snapBtn').disabled=false;$('camMsg').textContent='';}
 catch(e){$('camMsg').textContent='Camera unavailable ('+e.name+'). Use Upload instead.'}};
function show(blob){const img=new Image();img.onload=()=>{const c=$('prev');c.width=img.width;c.height=img.height;
 c.getContext('2d').drawImage(img,0,0);c.style.display='block';};img.src=URL.createObjectURL(blob);}
async function classify(blob){
 show(blob);$('predBox').textContent='Analysing...';
 const fd=new FormData();fd.append('image',blob,'img.jpg');
 const r=await fetch('/api/classify',{method:'POST',body:fd});const j=await r.json();
 if(j.error){$('predBox').textContent=j.error;return}
 const rows=Object.entries(j.probs).sort((a,b)=>b[1]-a[1]).map(([k,v])=>
  `<div class="pred"><span>${k}</span><div class="bar"><i style="width:${(v*100).toFixed(0)}%"></i></div><span>${(v*100).toFixed(0)}%</span></div>`).join('');
 $('predBox').innerHTML=`<b>Looks like: ${esc(j.category)}</b> (${(j.confidence*100).toFixed(0)}% confidence)${rows}`;
 $('confirm').style.display='block';$('cat').value=j.category;
 $('rejectMsg').style.display=j.accepted?'none':'block';$('rejectMsg').textContent=j.message;
 $('q').value='';await loadParts();}
$('snapBtn').onclick=()=>{const v=$('cam');if(!v.videoWidth)return;const c=document.createElement('canvas');
 c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0);c.toBlob(classify,'image/jpeg',0.92);};
$('file').onchange=e=>{if(e.target.files[0])classify(e.target.files[0])};
$('addBtn').onclick=()=>{const m=$('model').value;if(!m)return;build[$('cat').value]=m;render();};
function render(){const ul=$('build');ul.innerHTML='';
 for(const [c,m] of Object.entries(build)){const li=document.createElement('li');
  li.innerHTML=`<span><b>${esc(c)}</b>: ${esc(m)}</span>`;const b=document.createElement('button');
  b.className='sec';b.textContent='Remove';b.onclick=()=>{delete build[c];render()};li.appendChild(b);ul.appendChild(li);}
 $('empty').style.display=Object.keys(build).length?'none':'block';}
$('checkBtn').onclick=async()=>{
 const r=await fetch('/api/check',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({build,psu_watts:parseInt($('psu').value)||null})});const j=await r.json();
 let h=`<div class="verdict v-${j.verdict}">${j.verdict.replace(/_/g,' ')}${j.complete?'':' (partial check)'}</div>`;
 if(!j.complete)h+='<div class="warnbox">Add a CPU, motherboard and RAM for the full core check.</div>';
 const order={error:0,warning:1,info:2,ok:3};
 j.findings.sort((a,b)=>order[a.severity]-order[b.severity]).forEach(f=>{
  h+=`<div class="f ${f.severity}"><b>${f.severity.toUpperCase()} · ${esc(f.rule)} ${esc(f.title)}</b><div>${esc(f.message)}</div>`+
  (f.why?`<div class="t">Why: ${esc(f.why)}</div>`:'')+(f.fix?`<div class="t">Fix: ${esc(f.fix)}</div>`:'')+'</div>';});
 if(j.skipped.length)h+=`<div class="mute">Skipped checks (missing parts): ${j.skipped.map(s=>esc(s.rule)).join(', ')}</div>`;
 $('result').innerHTML=h;};
render();
</script></body></html>"""

if __name__ == "__main__":
    get_classifier()
    app.run(host="127.0.0.1", port=5000, debug=False)
