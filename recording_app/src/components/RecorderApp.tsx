"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { META, SCRIPT } from "@/lib/script";
import { api } from "@/lib/client/api";
import { Mic, dbfs, floatToInt16, stats, to24k, wavBytes } from "@/lib/client/audio";
import { clearTakes, listTakes, putTake, Take } from "@/lib/client/idb";
import { createUploader } from "@/lib/client/uploader";
import { makeZip } from "@/lib/client/zip";

type Phase = "boot" | "gate" | "setup" | "mic" | "session" | "done";
type Remote = Map<string, { etag: string; bytes: number }>;
const LS = "urdu-rec-session";
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export default function RecorderApp() {
  const [phase, setPhase] = useState<Phase>("boot");
  const [invite, setInvite] = useState("");
  const [code, setCode] = useState("");
  const [speaker, setSpeaker] = useState<any>(null);
  const [takes, setTakes] = useState<Map<string, Take>>(new Map());
  const [remote, setRemote] = useState<Remote>(new Map());
  const [idx, setIdx] = useState(0);
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);
  const [autoNext, setAutoNext] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [online, setOnline] = useState(true);
  const mic = useRef<Mic | null>(null);
  const uploader = useRef<ReturnType<typeof createUploader> | null>(null);
  const meter = useRef<HTMLDivElement>(null);
  const player = useRef<HTMLAudioElement | null>(null);
  const tStart = useRef(0);

  const queue = useMemo(() => SCRIPT.filter((r) => speaker?.include_optional || !r.optional), [speaker]);
  const refresh = useCallback(async () => { if (code) setTakes(new Map((await listTakes(code)).map((t) => [t.id, t]))); }, [code]);

  /* ---- boot: resume a saved session ---- */
  useEffect(() => {
    (async () => {
      setOnline(navigator.onLine);
      try {
        const s = JSON.parse(localStorage.getItem(LS) || "null");
        if (s?.invite && s?.code) {
          const r = await api(`/api/status?speaker=${s.code}`, s.invite);
          if (r.ok) { setInvite(s.invite); await adopt(s.code, r.data); setMsg(`Welcome back ${r.data.speaker.name}. Your earlier recordings are safe.`); setPhase("mic"); return; }
        }
      } catch { /* fall through to gate */ }
      setPhase("gate");
    })();
    const on = () => setOnline(true), off = () => setOnline(false);
    window.addEventListener("online", on); window.addEventListener("offline", off);
    return () => { window.removeEventListener("online", on); window.removeEventListener("offline", off); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function adopt(c: string, status: any) {
    setCode(c); setSpeaker(status.speaker);
    const local = await listTakes(c);
    setTakes(new Map(local.map((t) => [t.id, t])));
    setRemote(new Map((status.takes as { id: string; etag: string; bytes: number }[]).map((t) => [t.id, { etag: t.etag, bytes: t.bytes }])));
  }

  /* ---- uploader lives as long as we have a speaker ---- */
  useEffect(() => {
    if (!code || !invite) return;
    const u = createUploader(code, invite, refresh);
    uploader.current = u; void u.kick();
    return () => u.close();
  }, [code, invite, refresh]);

  const pending = [...takes.values()].filter((t) => t.state === "local").length;
  const rejected = [...takes.values()].filter((t) => t.state === "rejected");
  useEffect(() => {
    const h = (e: BeforeUnloadEvent) => { if (pending > 0) { e.preventDefault(); e.returnValue = ""; } };
    window.addEventListener("beforeunload", h);
    return () => window.removeEventListener("beforeunload", h);
  }, [pending]);

  const isSaved = (id: string) => takes.get(id)?.state === "saved" || (!takes.has(id) && remote.has(id));
  const savedCount = queue.filter((r) => isSaved(r.id)).length;

  /* ---- gate / setup ---- */
  async function checkInvite(inv: string) {
    const r = await api("/api/status?speaker=zzzz", inv); // 401 = wrong invite, 404 = invite fine (no such speaker)
    if (r.status === 401) return "Wrong invite code";
    if (r.status === 500) return r.data.error || "Server is not configured";
    if (r.status === 0) return r.data.error;
    return null;
  }
  async function gateNew(inv: string) {
    setBusy(true); const e = await checkInvite(inv); setBusy(false);
    if (e) return setMsg(e);
    setInvite(inv.trim()); setMsg(""); setPhase("setup");
  }
  async function gateResume(inv: string, c: string) {
    setBusy(true);
    const r = await api(`/api/status?speaker=${c.trim().toLowerCase()}`, inv.trim());
    setBusy(false);
    if (!r.ok) return setMsg(r.status === 401 ? "Wrong invite code" : r.data.error || "Could not find that speaker code");
    setInvite(inv.trim()); await adopt(c.trim().toLowerCase(), r.data);
    localStorage.setItem(LS, JSON.stringify({ invite: inv.trim(), code: c.trim().toLowerCase() }));
    setMsg(`Welcome back ${r.data.speaker.name}.`); setPhase("mic");
  }
  async function register(form: Record<string, unknown>) {
    setBusy(true);
    const r = await api("/api/register", invite, { method: "POST", body: { ...form, consent: true } });
    setBusy(false);
    if (!r.ok) return setMsg(r.data.error || "Registration failed, try again");
    setCode(r.data.code); setSpeaker(r.data.speaker); setTakes(new Map()); setRemote(new Map());
    localStorage.setItem(LS, JSON.stringify({ invite, code: r.data.code }));
    setMsg(""); setPhase("mic");
  }

  /* ---- microphone ---- */
  async function ensureMic() {
    if (!mic.current) mic.current = new Mic();
    mic.current.onLevel = (db) => {
      if (!meter.current) return;
      meter.current.style.width = `${Math.max(0, Math.min(100, ((db + 60) / 60) * 100))}%`;
      meter.current.style.background = db > -6 ? "#dc2626" : db > -45 ? "#16a34a" : "#9ca3af";
    };
    await mic.current.init();
    return mic.current;
  }
  async function testMic() {
    try {
      const m = await ensureMic(); setMsg("Stay silent for 3 seconds…"); m.start(); await sleep(3000); const f = await m.stop();
      const fr: number[] = []; const w = Math.round(m.rate * 0.025);
      for (let i = 0; i + w <= f.length; i += w) { let s = 0; for (let j = 0; j < w; j++) s += f[i + j] ** 2; fr.push(dbfs(Math.sqrt(s / w))); }
      fr.sort((a, b) => a - b); const floor = fr.length ? fr[Math.floor(fr.length / 2)] : -120;
      setMsg(floor > -45 ? `Room noise is high (${floor.toFixed(0)} dBFS). Move somewhere quieter, switch off fans/AC, then test again.` : `Room is quiet enough (${floor.toFixed(0)} dBFS). Now say a sentence: the bar should be mostly green and never red.`);
    } catch (e: any) { setMsg(`Microphone not available: ${e?.message || e}. Allow the microphone for this site and try again.`); }
  }
  async function startSession() {
    try { await ensureMic(); } catch (e: any) { return setMsg(`Microphone not available: ${e?.message || e}. Allow the microphone for this site.`); }
    try { await (navigator as any).wakeLock?.request("screen"); } catch { /* optional */ }
    const first = queue.findIndex((r) => !isSaved(r.id) && !takes.has(r.id));
    setIdx(first < 0 ? 0 : first); setMsg(""); setPhase("session");
  }

  /* ---- recording ---- */
  const row = queue[idx];
  const take = row ? takes.get(row.id) : undefined;
  useEffect(() => {
    if (!recording) return;
    const t = setInterval(() => setElapsed((performance.now() - tStart.current) / 1000), 100);
    return () => clearInterval(t);
  }, [recording]);

  async function toggleRec() {
    if (!row || !mic.current) return;
    if (!recording) {
      player.current?.pause(); setMsg(""); tStart.current = performance.now(); setElapsed(0); setRecording(true); mic.current.start();
      return;
    }
    setRecording(false);
    const f = await mic.current.stop();
    const rate = mic.current.rate;
    if (f.length / rate < 0.3) return setMsg("That was too short, nothing saved. Try again.");
    const st = stats(f);
    const t: Take = { key: `${code}:${row.id}`, code, id: row.id, pcm: floatToInt16(f), rate, seconds: f.length / rate, peak: st.peak, clip: st.clip, at: new Date().toISOString(), state: "local", attempts: 0 };
    await putTake(t); await refresh(); void uploader.current?.kick();
    if (autoNext && idx < queue.length - 1) setIdx(idx + 1);
  }
  async function play() {
    if (!take) return;
    const url = URL.createObjectURL(new Blob([wavBytes(take.pcm, take.rate) as unknown as BlobPart], { type: "audio/wav" }));
    player.current?.pause(); player.current = new Audio(url); void player.current.play();
  }
  const go = useCallback((d: number) => {
    if (recording) return;
    const n = idx + d; if (n < 0) return;
    if (n >= queue.length) { setPhase("done"); void verify(); return; }
    setIdx(n);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recording, idx, queue.length]);

  useEffect(() => {
    if (phase !== "session") return;
    const h = (e: KeyboardEvent) => {
      if (/INPUT|SELECT|TEXTAREA/.test((document.activeElement?.tagName) || "")) return;
      if (e.code === "Space") { e.preventDefault(); void toggleRec(); }
      else if (e.key === "ArrowRight" || e.key === "Enter") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "p") void play();
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  });

  /* ---- verify everything is stored ---- */
  async function verify() {
    setBusy(true); setResult(null); setMsg("Checking that everything is stored…");
    for (let attempt = 0; attempt < 4; attempt++) {
      const t0 = Date.now();
      while (Date.now() - t0 < 90000) {
        const l = await listTakes(code); await refresh();
        if (!l.some((x) => x.state === "local")) break;
        void uploader.current?.retryAll(); await sleep(800);
      }
      const l = await listTakes(code);
      const known = new Map<string, { id: string; etag: string }>();
      remote.forEach((v, id) => known.set(id, { id, etag: v.etag }));
      l.filter((x) => x.state === "saved").forEach((x) => known.set(x.id, { id: x.id, etag: x.etag! }));
      const r = await api("/api/finalize", invite, { method: "POST", body: { code, takes: [...known.values()] } });
      if (r.ok) { setResult(r.data); setBusy(false); setMsg(""); await refresh(); return; }
      const bad: string[] = [...(r.data?.missing || []), ...(r.data?.mismatched || [])];
      if (bad.length) {
        for (const id of bad) {
          const lt = l.find((x) => x.id === id);
          if (lt) await putTake({ ...lt, state: "local", attempts: 0 });
          else setRemote((m) => { const n = new Map(m); n.delete(id); return n; });
        }
        await refresh(); void uploader.current?.retryAll();
      } else { setMsg(r.data?.error || "Retrying…"); await sleep(2000); }
    }
    setMsg("Could not confirm everything yet. Your recordings are still on this device: download the backup below and send it to the team lead."); setBusy(false);
  }

  async function backup() {
    setBusy(true);
    const l = await listTakes(code), files: { name: string; data: Uint8Array }[] = [], rows = ["id,block,emotion,split,text,file,duration_s"];
    for (const t of l) {
      const r = SCRIPT.find((x) => x.id === t.id)!; const pcm = await to24k(t.pcm, t.rate);
      files.push({ name: `${code}/audio/${t.id}.wav`, data: wavBytes(pcm, 24000) });
      rows.push([r.id, r.block, r.emotion, r.split, `"${r.text.replace(/"/g, '""')}"`, `${code}/audio/${t.id}.wav`, (pcm.length / 24000).toFixed(2)].join(","));
    }
    files.push({ name: `${code}/manifest.csv`, data: new TextEncoder().encode(rows.join("\n") + "\n") });
    files.push({ name: `${code}/speaker.json`, data: new TextEncoder().encode(JSON.stringify(speaker, null, 1)) });
    const a = document.createElement("a"); a.href = URL.createObjectURL(makeZip(files)); a.download = `urdu-recordings-backup-${code}.zip`; a.click();
    setBusy(false);
  }
  async function startOver() {
    if (!confirm("This forgets this speaker on this device (recordings already uploaded stay on the server). Continue?")) return;
    await clearTakes(code); localStorage.removeItem(LS); location.reload();
  }

  /* ---- render ---- */
  const chip = !online ? { cls: "chip off", txt: `Offline: ${pending} waiting to upload` } : rejected.length ? { cls: "chip bad", txt: `${rejected.length} need re-recording` }
    : pending > 0 ? { cls: "chip wait", txt: `Saving ${pending}…` } : code ? { cls: "chip ok", txt: "All saved ✓" } : null;

  return (
    <div className="app">
      <header className="top"><b>Urdu emotional speech recorder</b><div className="meterbox"><div ref={meter} className="meter" /></div>
        {chip && <span className={chip.cls} data-testid="chip">{chip.txt}</span>}</header>
      {phase === "session" && <div className="pbar"><div style={{ width: `${(savedCount / queue.length) * 100}%` }} /></div>}
      <main>
        {msg && <p className="note" data-testid="msg">{msg}</p>}
        {phase === "boot" && <p>Loading…</p>}
        {phase === "gate" && <Gate busy={busy} onNew={gateNew} onResume={gateResume} />}
        {phase === "setup" && <Setup busy={busy} onSubmit={register} />}
        {phase === "mic" && (
          <section className="card"><h2>Microphone check</h2>
            <p className="small">Speaker code: <b data-testid="code">{code}</b> (keep it: it lets you continue on another device).</p>
            <p>Stay silent for 3 seconds, then say a sentence. The bar at the top must be green, never red.</p>
            <div className="btns"><button onClick={testMic}>Test microphone</button><button className="main" onClick={startSession} data-testid="start">Start recording</button></div>
            <p className="small">{savedCount} of {queue.length} already saved.</p>
          </section>)}
        {phase === "session" && row && (() => {
          const e = META.emotions[row.emotion];
          const st = take?.state === "saved" ? "✓ Saved" : take?.state === "rejected" ? `✕ Rejected: ${take.lastError}. Please re-record.` : take ? (take.attempts ? `Saving… (retrying: ${take.lastError})` : "Saving…") : remote.has(row.id) ? "✓ Saved earlier" : "Not recorded yet";
          const q = take ? (take.clip > 0.002 ? ["warn", "Too loud: it is clipping. Move the mic away or speak a little softer, then re-record."] : take.peak < 0.05 ? ["warn", "Too quiet: move closer or speak up, then re-record."] : ["good", "Level OK"]) : null;
          return (<>
            <div className="banner" style={{ background: e.color }}><div><span className="en">{row.emotion.toUpperCase()}</span> <span className="ur">{e.ur}</span></div><div>{e.cue}</div><div className="img">Imagine: {e.img}</div></div>
            <div className="card">
              <div className="small">{row.block === "T" ? "Test sentence (same as in other emotions)" : META.blocks[row.block]} {row.optional && <span className="tag">optional</span>}</div>
              <div className="sentence" dir="rtl" data-testid="sentence">{row.text}</div>
              <div className="small" data-testid="status">{recording ? `● Recording… ${elapsed.toFixed(1)} s` : st}</div>
              {q && !recording && <div className={q[0]}>{q[1]}</div>}
              <div className="btns">
                <button className={`main ${recording ? "on" : ""}`} onClick={toggleRec} data-testid="rec">{recording ? "■ Stop (Space)" : take ? "● Re-record (Space)" : "● Record (Space)"}</button>
                <button onClick={play} disabled={!take || recording}>▶ Play (P)</button>
                <button onClick={() => go(-1)} disabled={recording || idx === 0}>← Back</button>
                <button onClick={() => go(1)} disabled={recording} data-testid="next">Next →</button>
                <label className="inline"><input type="checkbox" checked={autoNext} onChange={(ev) => setAutoNext(ev.target.checked)} /> next sentence automatically</label>
              </div>
              <p className="small">Take {idx + 1} of {queue.length}. Space = record/stop, → = next. Start speaking half a second after pressing record; stay silent half a second at the end.</p>
            </div>
            <div className="card"><div className="grid">{queue.map((r, i) => {
              const t = takes.get(r.id); const cls = t?.state === "saved" || (!t && remote.has(r.id)) ? "ok" : t?.state === "rejected" ? "rej" : t ? "wait" : "";
              return <span key={r.id} title={r.id} className={`cell ${cls} ${i === idx ? "cur" : ""}`} style={cls ? undefined : { borderColor: META.emotions[r.emotion].color }} onClick={() => !recording && setIdx(i)} />;
            })}</div>
              <div className="btns"><button onClick={() => { setPhase("done"); void verify(); }} data-testid="finish">I'm finished</button></div></div>
          </>);
        })()}
        {phase === "done" && (
          <section className="card"><h2>{result?.ok ? "All done. Thank you!" : "Finishing up"}</h2>
            {busy && <p>Verifying with the server… keep this page open.</p>}
            {result?.ok && <p className="good" data-testid="verified">✓ {result.takes} recordings are stored and verified on the server.{result.required_missing ? ` ${result.required_missing} required takes were not recorded yet.` : " Every required take is recorded."}</p>}
            {result?.ok && result.required_missing > 0 && <p className="small">Missing: {result.notRecorded.slice(0, 40).join(", ")}{result.notRecorded.length > 40 ? " …" : ""}</p>}
            {rejected.length > 0 && <p className="warn">{rejected.length} take(s) were rejected and need re-recording: {rejected.map((t) => t.id).join(", ")}</p>}
            <div className="btns"><button onClick={() => { setPhase("session"); setResult(null); }}>Back to the sentences</button><button onClick={() => void verify()} disabled={busy}>Check again</button><button onClick={backup} disabled={busy}>Download a backup zip</button><button onClick={startOver}>Finish &amp; clear this device</button></div>
            <p className="small">The backup zip is only a safety copy; you do not need to send it if the line above says verified.</p>
          </section>)}
      </main>
    </div>
  );
}

function Gate({ busy, onNew, onResume }: { busy: boolean; onNew: (inv: string) => void; onResume: (inv: string, c: string) => void }) {
  const [inv, setInv] = useState(""), [c, setC] = useState("");
  return (
    <section className="card"><h2>Welcome</h2>
      <p>About 45 minutes. Quiet room, headset or laptop mic, Chrome or Safari. You can stop and come back any time: every take is saved to the server as you go.</p>
      <label>Invite code (from the team lead)<input value={inv} onChange={(e) => setInv(e.target.value)} data-testid="invite" autoComplete="off" /></label>
      <div className="btns"><button className="main" disabled={busy || !inv.trim()} onClick={() => onNew(inv)} data-testid="new">I'm new: start</button></div>
      <hr /><p className="small">Already started? Enter your speaker code to continue (also works on another device).</p>
      <label>Speaker code<input value={c} onChange={(e) => setC(e.target.value)} autoComplete="off" /></label>
      <div className="btns"><button disabled={busy || !inv.trim() || !c.trim()} onClick={() => onResume(inv, c)}>Continue</button></div>
    </section>);
}

function Setup({ busy, onSubmit }: { busy: boolean; onSubmit: (f: Record<string, unknown>) => void }) {
  const [f, setF] = useState({ name: "", gender: "", age: "18-25", region: "", mic: "laptop built-in", optional: false, consent: false });
  const set = (k: string, v: unknown) => setF((p) => ({ ...p, [k]: v }));
  const ok = f.name.trim() && f.gender && f.consent;
  return (
    <section className="card"><h2>About you</h2>
      <div className="row"><label>Your name<input value={f.name} onChange={(e) => set("name", e.target.value)} data-testid="name" /></label>
        <label>Your voice<select value={f.gender} onChange={(e) => set("gender", e.target.value)} data-testid="gender"><option value="">choose…</option><option>male</option><option>female</option></select></label></div>
      <div className="row"><label>Age range<select value={f.age} onChange={(e) => set("age", e.target.value)}><option>18-25</option><option>26-35</option><option>36-50</option><option>51+</option></select></label>
        <label>Where is your Urdu from? (optional)<input value={f.region} onChange={(e) => set("region", e.target.value)} /></label></div>
      <label>Microphone<select value={f.mic} onChange={(e) => set("mic", e.target.value)}><option>laptop built-in</option><option>headset / earphones</option><option>external USB mic</option><option>phone</option></select></label>
      <label className="inline"><input type="checkbox" checked={f.optional} onChange={(e) => set("optional", e.target.checked)} /> Also record the optional emotions (excited, serious): +28 takes, about 8 minutes</label>
      <label className="inline"><input type="checkbox" checked={f.consent} onChange={(e) => set("consent", e.target.checked)} data-testid="consent" /> {META.consent}</label>
      <div className="btns"><button className="main" disabled={busy || !ok} onClick={() => onSubmit(f)} data-testid="register">Continue</button></div>
    </section>);
}
