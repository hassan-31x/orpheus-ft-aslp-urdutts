"use strict";
const Q = new URLSearchParams(location.search);
const FAKE = Q.has("fake"), SELFTEST = Q.has("selftest");
const $ = (id) => document.getElementById(id);
const VERSION = "script-v1";

/* ---------- storage (IndexedDB, memory fallback) ---------- */
const mem = { takes: new Map(), meta: new Map() };
let db = null;
const rq = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
async function dbOpen() {
  try {
    db = await new Promise((res, rej) => {
      const r = indexedDB.open("urdu-rec-v1", 1);
      r.onupgradeneeded = () => { r.result.createObjectStore("takes", { keyPath: "id" }); r.result.createObjectStore("meta", { keyPath: "k" }); };
      r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
    });
  } catch (e) { db = null; $("memwarn").hidden = false; }
}
const store = (n, mode = "readonly") => db.transaction(n, mode).objectStore(n);
async function putTake(t) { if (db) await rq(store("takes", "readwrite").put(t)); else mem.takes.set(t.id, t); }
async function allTakes() { if (db) return rq(store("takes").getAll()); return [...mem.takes.values()]; }
async function putMeta(k, v) { if (db) await rq(store("meta", "readwrite").put({ k, v })); else mem.meta.set(k, v); }
async function getMeta(k) { if (db) { const r = await rq(store("meta").get(k)); return r && r.v; } return mem.meta.get(k); }
async function wipe() { if (db) { await rq(store("takes", "readwrite").clear()); await rq(store("meta", "readwrite").clear()); } mem.takes.clear(); mem.meta.clear(); }

/* ---------- audio helpers ---------- */
function floatToInt16(f) { const o = new Int16Array(f.length); for (let i = 0; i < f.length; i++) { const v = Math.max(-1, Math.min(1, f[i])); o[i] = v < 0 ? v * 32768 : v * 32767; } return o; }
function stats(f) { let p = 0, c = 0; for (let i = 0; i < f.length; i++) { const a = Math.abs(f[i]); if (a > p) p = a; if (a >= 0.999) c++; } return { peak: p, clip: f.length ? c / f.length : 0 }; }
function wavBytes(i16, rate) {
  const n = i16.length, b = new ArrayBuffer(44 + n * 2), v = new DataView(b);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  new Int16Array(b, 44, n).set(i16); return new Uint8Array(b);
}
function resampleLinear(i16, from, to) {
  if (from === to) return i16; const n = Math.round(i16.length * to / from), o = new Int16Array(n), r = from / to;
  for (let i = 0; i < n; i++) { const x = i * r, a = Math.floor(x), f = x - a, p = i16[a] || 0, q = i16[Math.min(a + 1, i16.length - 1)] || 0; o[i] = p + (q - p) * f; } return o;
}
async function to24k(i16, rate) {
  if (rate === 24000) return i16;
  try {
    const f = new Float32Array(i16.length); for (let i = 0; i < f.length; i++) f[i] = i16[i] / 32768;
    const n = Math.round(f.length * 24000 / rate), ctx = new OfflineAudioContext(1, n, 24000), buf = ctx.createBuffer(1, f.length, rate);
    buf.copyToChannel(f, 0); const s = ctx.createBufferSource(); s.buffer = buf; s.connect(ctx.destination); s.start();
    return floatToInt16((await ctx.startRendering()).getChannelData(0));
  } catch (e) { return resampleLinear(i16, rate, 24000); }
}
const dbfs = (x) => (x > 0 ? 20 * Math.log10(x) : -120);

/* ---------- zip (store only) ---------- */
const CRC_T = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(u8) { let c = 0xFFFFFFFF; for (let i = 0; i < u8.length; i++) c = CRC_T[(c ^ u8[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
function makeZip(files) {
  const enc = new TextEncoder(), parts = [], central = []; let off = 0;
  const d = new Date(), time = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1), date = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  for (const f of files) {
    const name = enc.encode(f.name), crc = crc32(f.data), size = f.data.length;
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true); lh.setUint16(6, 0x0800, true); lh.setUint16(8, 0, true); lh.setUint16(10, time, true); lh.setUint16(12, date, true);
    lh.setUint32(14, crc, true); lh.setUint32(18, size, true); lh.setUint32(22, size, true); lh.setUint16(26, name.length, true); lh.setUint16(28, 0, true);
    parts.push(new Uint8Array(lh.buffer), name, f.data);
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 20, true); ch.setUint16(6, 20, true); ch.setUint16(8, 0x0800, true); ch.setUint16(10, 0, true); ch.setUint16(12, time, true); ch.setUint16(14, date, true);
    ch.setUint32(16, crc, true); ch.setUint32(20, size, true); ch.setUint32(24, size, true); ch.setUint16(28, name.length, true); ch.setUint32(42, off, true);
    central.push(new Uint8Array(ch.buffer), name);
    off += 30 + name.length + size;
  }
  let cdSize = 0; for (const c of central) cdSize += c.length;
  const eo = new DataView(new ArrayBuffer(22));
  eo.setUint32(0, 0x06054b50, true); eo.setUint16(8, files.length, true); eo.setUint16(10, files.length, true); eo.setUint32(12, cdSize, true); eo.setUint32(16, off, true);
  return new Blob([...parts, ...central, new Uint8Array(eo.buffer)], { type: "application/zip" });
}
const csvq = (s) => '"' + String(s).replace(/"/g, '""') + '"';

/* ---------- microphone ---------- */
let actx = null, stream = null, rec = false, chunks = [], nativeRate = 48000, fakeTimer = null, levelDb = -120;
function onLevel(f) { let s = 0; for (let i = 0; i < f.length; i++) s += f[i] * f[i]; levelDb = dbfs(Math.sqrt(s / f.length)); const w = Math.max(0, Math.min(100, (levelDb + 60) / 60 * 100)); $("meter").style.width = w + "%"; $("meter").style.background = levelDb > -6 ? "#dc2626" : levelDb > -45 ? "#16a34a" : "#9ca3af"; }
async function initMic() {
  if (FAKE) { nativeRate = 48000; return; }
  if (actx) return;
  stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  actx = new (window.AudioContext || window.webkitAudioContext)(); await actx.resume(); nativeRate = actx.sampleRate;
  const src = actx.createMediaStreamSource(stream), proc = actx.createScriptProcessor(4096, 1, 1), mute = actx.createGain(); mute.gain.value = 0;
  proc.onaudioprocess = (e) => { const d = e.inputBuffer.getChannelData(0); onLevel(d); if (rec) chunks.push(new Float32Array(d)); };
  src.connect(proc); proc.connect(mute); mute.connect(actx.destination);
}
function fakeChunk(n) { const f = new Float32Array(n); for (let i = 0; i < n; i++) f[i] = 0.25 * Math.sin(i / 20) * (i % 997 < 700 ? 1 : 0.05); return f; }
function startRec() { chunks = []; rec = true; if (FAKE) fakeTimer = setInterval(() => { const c = fakeChunk(4800); chunks.push(c); onLevel(c); }, 100); }
function stopRec() {
  rec = false; if (fakeTimer) { clearInterval(fakeTimer); fakeTimer = null; }
  let n = 0; for (const c of chunks) n += c.length; const f = new Float32Array(n); let o = 0; for (const c of chunks) { f.set(c, o); o += c.length; } chunks = []; return f;
}

/* ---------- state ---------- */
let queue = [], idx = 0, takes = new Map(), speaker = null, recording = false, tStart = 0, timer = null, player = null;
const EMOS = EMO_DATA;
const item = () => queue[idx];

function buildQueue(includeOptional) { queue = SCRIPT.filter((r) => includeOptional || !r.optional); }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

function show(screen) { for (const s of ["setup", "mic", "session", "done"]) $(s).hidden = s !== screen; }

function renderGrid() {
  $("grid").innerHTML = queue.map((r, i) => `<span class="cell ${takes.has(r.id) ? "ok" : ""} ${i === idx ? "cur" : ""}" title="${r.id}" data-i="${i}" style="${takes.has(r.id) ? "" : "border-color:" + EMOS[r.emotion].color}"></span>`).join("");
  $("grid").querySelectorAll(".cell").forEach((c) => c.onclick = () => { if (!recording) { idx = +c.dataset.i; render(); } });
}
function render() {
  const r = item(), e = EMOS[r.emotion], done = takes.has(r.id), t = takes.get(r.id);
  $("count").textContent = `Take ${idx + 1} of ${queue.length} · ${takes.size} recorded`;
  const bar = $("banner"); bar.style.background = e.color; $("emoName").textContent = r.emotion.toUpperCase(); $("emoUr").textContent = e.ur; $("emoCue").textContent = e.cue; $("emoImg").textContent = "Imagine: " + e.img;
  $("blockName").textContent = r.block === "T" ? "Test sentence (same as in other emotions)" : BLOCKS[r.block];
  $("sentence").textContent = r.text; $("optTag").hidden = !r.optional;
  $("status").textContent = done ? `✓ recorded (${t.seconds.toFixed(1)} s)` : "Not recorded yet";
  $("quality").textContent = done ? qualityText(t) : ""; $("quality").className = done ? (t.clip > 0.002 || t.peak < 0.05 ? "warn" : "good") : "";
  $("recBtn").textContent = recording ? "■ Stop (Space)" : (done ? "● Re-record (Space)" : "● Record (Space)"); $("recBtn").classList.toggle("on", recording);
  $("playBtn").disabled = !done || recording; $("nextBtn").disabled = recording; $("backBtn").disabled = recording || idx === 0;
  $("progress").style.width = (takes.size / queue.length * 100) + "%"; renderGrid();
}
function qualityText(t) {
  if (t.clip > 0.002) return "Too loud: the sound is clipping. Move the mic further away or speak a little softer, then re-record.";
  if (t.peak < 0.05) return "Too quiet: move closer to the mic or speak up, then re-record.";
  if (t.seconds < 0.6) return "Very short: check you read the whole sentence.";
  return "Level OK";
}
async function toggleRec() {
  const r = item();
  if (!recording) {
    try { await initMic(); } catch (e) { alert("Microphone not available: " + e.message + "\nOpen this file in Chrome and allow the microphone."); return; }
    if (player) player.pause();
    recording = true; tStart = performance.now(); startRec(); timer = setInterval(() => { $("status").textContent = "● Recording… " + ((performance.now() - tStart) / 1000).toFixed(1) + " s"; }, 100); render();
  } else {
    recording = false; clearInterval(timer); const f = stopRec(), st = stats(f);
    if (f.length / nativeRate < 0.3) { $("status").textContent = "Too short, nothing saved. Try again."; render(); return; }
    const t = { id: r.id, pcm: floatToInt16(f), rate: nativeRate, seconds: f.length / nativeRate, peak: st.peak, clip: st.clip, at: new Date().toISOString() };
    await putTake(t); takes.set(r.id, t); render();
    if ($("auto").checked && idx < queue.length - 1) { idx++; render(); }
  }
}
function play() { const t = takes.get(item().id); if (!t) return; const url = URL.createObjectURL(new Blob([wavBytes(t.pcm, t.rate)], { type: "audio/wav" })); if (player) player.pause(); player = new Audio(url); player.play(); }
function go(d) { if (recording) return; const n = idx + d; if (n < 0) return; if (n >= queue.length) { show("done"); renderDone(); return; } idx = n; render(); }

function renderDone() {
  const missing = queue.filter((r) => !takes.has(r.id)).length;
  $("doneMsg").textContent = missing ? `${takes.size} of ${queue.length} recorded. ${missing} still missing: you can go back and record them, or download what you have.` : `All ${queue.length} takes recorded. Thank you!`;
}
async function buildZip(progress) {
  const done = queue.filter((r) => takes.has(r.id)), files = [], rows = ["id,block,emotion,split,text,file,duration_s,peak_dbfs,clipped_frac,native_rate,recorded_at"];
  const code = speaker.code;
  for (let i = 0; i < done.length; i++) {
    const r = done[i], t = takes.get(r.id), pcm = await to24k(t.pcm, t.rate), file = `${code}/audio/${r.id}.wav`;
    files.push({ name: file, data: wavBytes(pcm, 24000) });
    rows.push([r.id, r.block, r.emotion, r.split, csvq(r.text), file, (pcm.length / 24000).toFixed(2), dbfs(t.peak).toFixed(1), t.clip.toFixed(5), t.rate, t.at].join(","));
    if (progress) progress(i + 1, done.length);
  }
  files.push({ name: `${code}/manifest.csv`, data: new TextEncoder().encode(rows.join("\n") + "\n") });
  files.push({ name: `${code}/speaker.json`, data: new TextEncoder().encode(JSON.stringify({ ...speaker, script_version: VERSION, takes: done.length, user_agent: navigator.userAgent, exported_at: new Date().toISOString() }, null, 1)) });
  return makeZip(files);
}
async function download() {
  $("dlBtn").disabled = $("dlBtn2").disabled = true;
  const blob = await buildZip((i, n) => { $("dlMsg").textContent = `Preparing ${i} / ${n}…`; });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `urdu-recordings-${speaker.code}-${new Date().toISOString().slice(0, 10)}.zip`; a.click();
  $("dlMsg").textContent = "Downloaded. Send the zip file to the team lead. Keep this page's data until they confirm.";
  $("dlBtn").disabled = $("dlBtn2").disabled = false;
}

/* ---------- setup flow ---------- */
function makeCode(name) { const base = (name || "spk").normalize("NFKD").replace(/[^A-Za-z]/g, "").toLowerCase().slice(0, 4) || "spk"; return base + String(Math.floor(Math.random() * 900) + 100); }
async function begin() {
  const name = $("name").value.trim(), gender = $("gender").value;
  if (!name) return alert("Please enter your name (it is only used to label your files).");
  if (!gender) return alert("Please choose male or female voice (used as the voice tag).");
  if (!$("consent").checked) return alert("Please tick the consent box to continue.");
  speaker = { code: $("code").value.trim() || makeCode(name), name, gender, age_range: $("age").value, region: $("region").value.trim(), mic: $("micType").value,
    consent: true, consent_text: $("consentText").textContent.trim(), include_optional: $("optional").checked };
  await putMeta("speaker", speaker); buildQueue(speaker.include_optional); idx = firstMissing(); show("mic"); micCheck();
}
const firstMissing = () => { const i = queue.findIndex((r) => !takes.has(r.id)); return i < 0 ? 0 : i; };
async function micCheck() {
  $("micMsg").textContent = "Click “Test microphone”, stay silent for 3 seconds, then say one sentence.";
}
async function runMicTest() {
  try { await initMic(); } catch (e) { $("micMsg").textContent = "Microphone not available: " + e.message + ". Use Chrome and allow the microphone."; return; }
  $("micMsg").textContent = "Stay silent for 3 seconds…"; startRec(); await new Promise((r) => setTimeout(r, 3000)); const f = stopRec();
  const fr = []; for (let i = 0; i + 960 <= f.length; i += 960) { let s = 0; for (let j = 0; j < 960; j++) s += f[i + j] * f[i + j]; fr.push(dbfs(Math.sqrt(s / 960))); }
  fr.sort((a, b) => a - b); const floor = fr.length ? fr[Math.floor(fr.length * 0.5)] : -120;
  $("micMsg").textContent = floor > -45 ? `Room noise is high (${floor.toFixed(0)} dBFS). Move somewhere quieter, turn off fans/AC if you can, then test again.` : `Room is quiet enough (${floor.toFixed(0)} dBFS). Now say a sentence: the bar should be mostly green and never red.`;
}
async function resume() {
  const sp = await getMeta("speaker"); const t = await allTakes(); takes = new Map(t.map((x) => [x.id, x]));
  if (sp) { speaker = sp; $("resume").hidden = false; $("resumeMsg").textContent = `Welcome back ${sp.name}: ${takes.size} takes saved in this browser.`; }
}

window.addEventListener("keydown", (e) => {
  if ($("session").hidden || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); toggleRec(); } else if (e.key === "ArrowRight" || e.key === "Enter") go(1); else if (e.key === "ArrowLeft") go(-1); else if (e.key === "p") play();
});
window.addEventListener("load", async () => {
  await dbOpen(); await resume();
  $("code").value = ""; $("beginBtn").onclick = begin; $("testBtn").onclick = runMicTest;
  $("startBtn").onclick = () => { show("session"); render(); };
  $("recBtn").onclick = toggleRec; $("playBtn").onclick = play; $("nextBtn").onclick = () => go(1); $("backBtn").onclick = () => go(-1);
  $("dlBtn").onclick = download; $("dlBtn2").onclick = download; $("finishBtn").onclick = () => { show("done"); renderDone(); }; $("backToBtn").onclick = () => { show("session"); idx = firstMissing(); render(); };
  $("resumeBtn").onclick = async () => { buildQueue(speaker.include_optional); idx = firstMissing(); show("mic"); micCheck(); };
  $("newBtn").onclick = async () => { if (confirm("This deletes all recordings saved in this browser. Continue?")) { await wipe(); takes = new Map(); location.reload(); } };
  if (SELFTEST) selfTest();
});

/* ---------- self test (open recorder.html?selftest&fake) ---------- */
async function selfTest() {
  const out = [];
  const ok = (c, m) => { out.push((c ? "PASS " : "FAIL ") + m); };
  try {
    speaker = { code: "test001", name: "T", gender: "male", consent: true, include_optional: false }; buildQueue(false);
    ok(queue.length === SCRIPT.filter((r) => !r.optional).length, "queue length " + queue.length);
    await initMic();
    for (let i = 0; i < 3; i++) { idx = i; startRec(); await new Promise((r) => setTimeout(r, 450)); const f = stopRec(); const t = { id: queue[i].id, pcm: floatToInt16(f), rate: nativeRate, seconds: f.length / nativeRate, ...stats(f), at: new Date().toISOString() }; await putTake(t); takes.set(t.id, t); }
    ok(takes.size === 3, "3 fake takes stored");
    ok((await allTakes()).length >= 3, "takes persisted in " + (db ? "IndexedDB" : "memory"));
    const blob = await buildZip(); const buf = new Uint8Array(await blob.arrayBuffer()), dv = new DataView(buf.buffer);
    const eo = buf.length - 22; ok(dv.getUint32(eo, true) === 0x06054b50, "zip end record"); const n = dv.getUint16(eo + 10, true), cd = dv.getUint32(eo + 16, true); ok(n === 5, "5 entries (3 wav + manifest + speaker): " + n);
    let p = cd, names = [], allcrc = true; const dec = new TextDecoder();
    for (let i = 0; i < n; i++) {
      const crc = dv.getUint32(p + 16, true), size = dv.getUint32(p + 24, true), nl = dv.getUint16(p + 28, true), lo = dv.getUint32(p + 42, true), name = dec.decode(buf.subarray(p + 46, p + 46 + nl));
      const dstart = lo + 30 + dv.getUint16(lo + 26, true) + dv.getUint16(lo + 28, true), data = buf.subarray(dstart, dstart + size);
      let c = 0xFFFFFFFF; for (let k = 0; k < data.length; k++) { c ^= data[k]; for (let b = 0; b < 8; b++) c = c & 1 ? (c >>> 1) ^ 0xEDB88320 : c >>> 1; } c = (c ^ 0xFFFFFFFF) >>> 0;
      if (c !== crc) allcrc = false;
      if (name.endsWith(".wav")) { const d = new DataView(data.buffer, data.byteOffset, data.length); ok(dec.decode(data.subarray(0, 4)) === "RIFF" && d.getUint32(24, true) === 24000 && d.getUint16(22, true) === 1 && d.getUint16(34, true) === 16, "wav header 24 kHz mono 16-bit: " + name); }
      names.push(name); p += 46 + nl;
    }
    ok(allcrc, "all CRC32 match"); ok(names.includes("test001/manifest.csv") && names.includes("test001/speaker.json"), "manifest + speaker present: " + names.join(", "));
    await wipe(); takes = new Map();
  } catch (e) { out.push("FAIL exception " + e.message); }
  document.body.insertAdjacentHTML("afterbegin", `<pre id="selftest" style="background:#111;color:#0f0;padding:1em;white-space:pre-wrap">${esc(out.join("\n"))}</pre>`);
  console.log("SELFTEST\n" + out.join("\n"));
}
