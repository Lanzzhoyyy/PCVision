const $ = (id) => document.getElementById(id);
let build = {},
  stream = null;
function esc(s) {
  return String(s).replace(
    /[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c],
  );
}
async function loadParts() {
  const r = await fetch(
    "/api/parts?category=" +
      $("cat").value +
      "&q=" +
      encodeURIComponent($("q").value),
  );
  const j = await r.json();
  $("model").innerHTML = j.parts
    .map((p) => `<option>${esc(p)}</option>`)
    .join("");
  if (j.parts.length) $("model").selectedIndex = 0;
}
$("cat").onchange = loadParts;
$("q").oninput = loadParts;
$("camBtn").onclick = async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
    });
    $("cam").srcObject = stream;
    $("cam").style.display = "block";
    $("snapBtn").disabled = false;
    $("camMsg").textContent = "";
  } catch (e) {
    $("camMsg").textContent =
      "Camera unavailable (" + e.name + "). Use Upload instead.";
  }
};
function show(blob) {
  const img = new Image();
  img.onload = () => {
    const c = $("prev");
    c.width = img.width;
    c.height = img.height;
    c.getContext("2d").drawImage(img, 0, 0);
    c.style.display = "block";
  };
  img.src = URL.createObjectURL(blob);
}
async function classify(blob) {
  show(blob);
  $("predBox").textContent = "Analysing...";
  const fd = new FormData();
  fd.append("image", blob, "img.jpg");
  const r = await fetch("/api/classify", { method: "POST", body: fd });
  const j = await r.json();
  if (j.error) {
    $("predBox").textContent = j.error;
    return;
  }
  const rows = Object.entries(j.probs)
    .sort((a, b) => b[1] - a[1])
    .map(
      ([k, v]) =>
        `<div class="pred"><span>${k}</span><div class="bar"><i style="width:${(v * 100).toFixed(0)}%"></i></div><span>${(v * 100).toFixed(0)}%</span></div>`,
    )
    .join("");
  $("predBox").innerHTML =
    `<b>Looks like: ${esc(j.category)}</b> (${(j.confidence * 100).toFixed(0)}% vote agreement)${rows}`;
  $("confirm").style.display = "block";
  $("cat").value = j.category;
  $("rejectMsg").style.display = j.accepted ? "none" : "block";
  $("rejectMsg").textContent = j.message;
  $("q").value = "";
  await loadParts();
}
$("snapBtn").onclick = () => {
  const v = $("cam");
  if (!v.videoWidth) return;
  const c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob(classify, "image/jpeg", 0.92);
};
$("file").onchange = (e) => {
  if (e.target.files[0]) classify(e.target.files[0]);
};
$("addBtn").onclick = () => {
  const m = $("model").value;
  if (!m) return;
  build[$("cat").value] = m;
  render();
};
function render() {
  const ul = $("build");
  ul.innerHTML = "";
  for (const [c, m] of Object.entries(build)) {
    const li = document.createElement("li");
    li.innerHTML = `<span><b>${esc(c)}</b>: ${esc(m)}</span>`;
    const b = document.createElement("button");
    b.className = "sec";
    b.textContent = "Remove";
    b.onclick = () => {
      delete build[c];
      render();
    };
    li.appendChild(b);
    ul.appendChild(li);
  }
  $("empty").style.display = Object.keys(build).length ? "none" : "block";
}
$("checkBtn").onclick = async () => {
  const r = await fetch("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      build,
      psu_watts: parseInt($("psu").value) || null,
    }),
  });
  const j = await r.json();
  let h = `<div class="verdict v-${j.verdict}">${j.verdict.replace(/_/g, " ")}${j.complete ? "" : " (partial check)"}</div>`;
  if (!j.complete)
    h +=
      '<div class="warnbox">Only selected components and available specifications are checked. This is not a full-build guarantee.</div>';
  const order = { error: 0, warning: 1, info: 2, ok: 3 };
  j.findings
    .sort((a, b) => order[a.severity] - order[b.severity])
    .forEach((f) => {
      h +=
        `<div class="f ${f.severity}"><b>${f.severity.toUpperCase()} · ${esc(f.rule)} ${esc(f.title)}</b><div>${esc(f.message)}</div>` +
        (f.why ? `<div class="t">Why: ${esc(f.why)}</div>` : "") +
        (f.fix ? `<div class="t">Fix: ${esc(f.fix)}</div>` : "") +
        "</div>";
    });
  if (j.skipped.length)
    h += `<div class="mute">Unchecked specifications:<ul>${j.skipped.map((s) => `<li>${esc(s.title)} (${esc(s.rule)}): ${s.missing.map(esc).join(", ")}</li>`).join("")}</ul></div>`;
  $("result").innerHTML = h;
};
render();
