"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import { META } from "@/lib/script";
import { Item, PART_SECONDS, setFor } from "@/lib/talk";
import { api } from "@/lib/client/api";
import { floatToInt16, Mic, stats, to24k, wavBytes } from "@/lib/client/audio";
import { keep, Part, sender, waiting } from "@/lib/client/parts";

const LS = "urdu-rec-session"; // the same as in the first session, so the page knows people who recorded on this device before
const MOOD: Record<string, string> = { happy: "خوشی سے", sad: "اداسی سے", angry: "غصے سے", fearful: "ڈرتے ہوئے", surprised: "حیرت سے" };
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
type Last = { item: string; pcm: Int16Array; seconds: number; advice: string };

export default function TalkApp() {
  const link = useSearchParams().get("p");
  const [phase, setPhase] = useState<"load" | "who" | "down" | "start" | "item" | "end">("load");
  const [code, setCode] = useState(""), [name, setName] = useState(""), [items, setItems] = useState<Item[]>([]), [idx, setIdx] = useState(0);
  const [done, setDone] = useState<Set<string>>(new Set()), [left, setLeft] = useState<Part[]>([]), [trouble, setTrouble] = useState("");
  const [rec, setRec] = useState(false), [secs, setSecs] = useState(0), [last, setLast] = useState<Last | null>(null), [msg, setMsg] = useState("");
  const mic = useRef<Mic | null>(null), send = useRef<ReturnType<typeof sender> | null>(null), meter = useRef<HTMLDivElement>(null), player = useRef<HTMLAudioElement | null>(null), t0 = useRef(0), lock = useRef<any>(null);

  const enter = useCallback(async (c: string) => {
    setPhase("load"); setMsg("");
    const r = await api(`/api/talk?speaker=${encodeURIComponent(c)}`);
    if (!r.ok) { if (r.status === 400 || r.status === 404) { setMsg(link ? r.data.error : ""); setPhase("who"); } else { setMsg(r.data.error || ""); setPhase("down"); } return; }
    const set = setFor(c, r.data.speaker.gender), have = new Set(Object.keys(r.data.done)), wait = await waiting(c);
    wait.forEach((p) => { if (!p.error) have.add(p.item); });
    localStorage.setItem(LS, JSON.stringify({ code: c })); setCode(c); setName(String(r.data.speaker.name).split(" ")[0]); setItems(set); setDone(have); setLeft(wait);
    const next = set.findIndex((i) => !have.has(i.id)); setIdx(Math.max(0, next)); setPhase(next < 0 ? "end" : "start");
  }, [link]);
  useEffect(() => {
    let c = (link || "").trim().toLowerCase();
    if (!c) try { c = JSON.parse(localStorage.getItem(LS) || "null")?.code || ""; } catch { /* no storage */ }
    if (c) void enter(c); else setPhase("who");
  }, [link, enter]);

  useEffect(() => {
    if (!code) return;
    const s = sender(code, (l, e) => { setLeft(l); setTrouble(e); }); send.current = s; return () => s.close();
  }, [code]);
  const open = left.filter((p) => !p.error).length, refused = new Set(left.filter((p) => p.error).map((p) => p.item));
  useEffect(() => {
    const h = (e: BeforeUnloadEvent) => { if (open || rec) { e.preventDefault(); e.returnValue = ""; } };
    window.addEventListener("beforeunload", h); return () => window.removeEventListener("beforeunload", h);
  }, [open, rec]);
  useEffect(() => { if (!rec) return; const t = setInterval(() => setSecs((performance.now() - t0.current) / 1000), 200); return () => clearInterval(t); }, [rec]);

  const awake = async () => { try { lock.current = await (navigator as any).wakeLock?.request("screen"); } catch { /* not every browser has it */ } };
  async function ready() {
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("no microphone here");
      if (!mic.current) mic.current = new Mic();
      mic.current.onLevel = (db) => { const m = meter.current; if (m) { m.style.width = `${Math.max(0, Math.min(100, ((db + 60) / 60) * 100))}%`; m.style.background = db > -3 ? "#dc2626" : db > -45 ? "#16a34a" : "#9ca3af"; } };
      await mic.current.init(); return true;
    } catch {
      mic.current = null; setMsg("This page can't use the microphone. Tap Allow when the browser asks. If it doesn't ask, open this link in Chrome or Safari."); return false;
    }
  }
  async function start() { if (await ready()) { setMsg(""); setPhase("item"); scrollTo(0, 0); } }

  const item = items[idx];
  async function toggle() {
    if (!item) return;
    if (!rec) {
      if (!(await ready())) return;
      player.current?.pause(); setMsg(""); setLast(null); setSecs(0); await awake(); t0.current = performance.now(); mic.current!.start(); setRec(true); return;
    }
    setRec(false); lock.current?.release?.().catch(() => {}); const passed = (performance.now() - t0.current) / 1000;
    const f = await mic.current!.stop(), rate = mic.current!.rate, seconds = f.length / rate, st = stats(f);
    if (seconds < 8) { setMsg("That was too short, so nothing was saved. Record it again."); return; }
    const pcm = await to24k(floatToInt16(f), rate), size = PART_SECONDS * 24000, of = Math.ceil(pcm.length / size), at = Date.now();
    if (st.peak < 0.004) { setMsg("The recording is silent. Check that no other app is using the microphone, then record again."); return; }
    for (let k = 0; k < of; k++) await keep({ key: `${code}/${item.id}/${at}/${k + 1}`, code, item: item.id, at, part: k + 1, of, pcm: pcm.slice(k * size, (k + 1) * size) });
    setLast({ item: item.id, pcm, seconds, advice: seconds < passed - 2 ? "A piece is missing, perhaps because of a call or another app. Please record again." : st.clip > 0.002 ? "Too loud in places. Hold the phone a little further away and record again." : st.peak < 0.05 ? "Very quiet. Hold the phone closer and record again." : "" });
    setDone((d) => new Set(d).add(item.id)); setLeft(await waiting(code)); send.current?.now();
  }
  function play() {
    if (!last) return;
    player.current?.pause(); player.current = new Audio(URL.createObjectURL(new Blob([wavBytes(last.pcm, 24000) as unknown as BlobPart], { type: "audio/wav" }))); void player.current.play();
  }
  function to(i: number) { if (rec) return; player.current?.pause(); setMsg(""); setLast(null); scrollTo(0, 0); if (i >= items.length) setPhase("end"); else { setIdx(i); setPhase("item"); } }
  function next() { const after = items.findIndex((x, i) => i > idx && !done.has(x.id)); to(after >= 0 ? after : items.length); }

  const chip = trouble && open ? ["wait", "Not sent yet, trying again"] : open ? ["wait", "Saving…"] : done.size ? ["ok", "Saved ✓"] : null;
  if (phase === "load") return <main className="talk"><p className="mid">Loading…</p></main>;
  if (phase === "down") return <main className="talk"><h1>Just a moment</h1><p>The storage can&apos;t be reached right now, so nothing could be saved. Please try again in a few minutes.</p><button className="main big" onClick={() => location.reload()}>Try again</button></main>;
  if (phase === "who") return <Who note={msg} onCode={enter} />;
  if (phase === "start") return (
    <main className="talk"><h1>Salaam {name}!</h1>
      <p className="lead">{done.size ? `${done.size} of ${items.length} are done. Let's do the rest.` : `${items.length} short recordings, about 30 minutes: phone calls and meetings, a few topics to just talk about, and three stories.`}</p>
      <ul className="tips"><li>Quiet room, fan and AC off.</li><li>Phone about 20 cm from your mouth. No Bluetooth earphones.</li><li>Talk the way you really talk. It should not sound like reading.</li><li>Stop whenever you like and come back with the same link. Everything saves by itself.</li></ul>
      {msg && <p className="note">{msg}</p>}
      <button className="main big" onClick={start} data-testid="start">{done.size ? "Continue" : "Start"}</button>
      <p className="small">{META.consent}</p></main>);
  if (phase === "end") {
    const missing = items.filter((i) => !done.has(i.id) || refused.has(i.id));
    return (<main className="talk"><h1>{missing.length ? "Almost done" : "All done. Thank you!"}</h1>
      <p className="lead" data-testid="end">{open ? "Still saving. Please keep this page open for a moment." : "Everything you recorded is saved. You can close this page."}</p>
      {missing.length > 0 && <><p>Not recorded yet:</p>{missing.map((i) => <button key={i.id} className="row-btn" onClick={() => void start().then(() => to(items.indexOf(i)))}><span className="ur" dir="rtl">{i.title}</span></button>)}</>}
      {missing.length === 0 && <button onClick={() => void start().then(() => to(0))}>Record something again</button>}</main>);
  }
  const mine = last?.item === item.id, saved = done.has(item.id) && !left.some((p) => p.item === item.id);
  return (
    <div className="talkwrap">
      <header className="ttop"><div className="dots">{items.map((i, k) => <button key={i.id} aria-label={`Recording ${k + 1}`} className={`dot ${refused.has(i.id) ? "bad" : done.has(i.id) ? "ok" : ""} ${k === idx ? "cur" : ""}`} onClick={() => to(k)} disabled={rec} />)}</div>{chip && <span className={`chip ${chip[0]}`} data-testid="chip">{chip[1]}</span>}</header>
      <main className="talk item">
        <p className="kind">{idx + 1} of {items.length} · {item.kind === "call" ? "Act it out" : item.kind === "free" ? "Just talk" : "Tell the story"}</p>
        <h2 className="ur" dir="rtl">{item.title}</h2>
        <p className="lead">{item.role}</p>
        {item.kind === "call" && <><p className="how"><b>Say the blue lines</b> out loud, as if you were really in this conversation. Read the grey lines in your head. English words stay English.</p>
          <div className="chat">{item.lines!.map((l, k) => <div key={k} className={l.me ? "b me" : "b"} dir="rtl">{l.text}</div>)}</div></>}
        {item.kind === "free" && <><p className="how">No script. Talk for <b>about a minute</b>, Urdu and English mixed, like you would with a friend. &quot;Umm&quot; and small mistakes are fine.</p>
          <ul className="tips">{item.hints!.map((h) => <li key={h}>{h}</li>)}</ul><p className="small">Please leave out full names, phone numbers and anything private.</p></>}
        {item.kind === "story" && <><p className="how">Coloured lines: say them with the feeling in brackets, but don&apos;t read the brackets.</p>
          <div className="story">{item.lines!.map((l, k) => <p key={k} dir="rtl" className={l.emotion ? "emo" : ""}>{l.emotion && <i>({MOOD[l.emotion]}) </i>}{l.text}</p>)}</div></>}
      </main>
      <footer className="bar">
        <div className="meterbox"><div ref={meter} className="meter" /></div>
        {msg && <p className="note" data-testid="msg">{msg}</p>}
        {refused.has(item.id) && !rec && <p className="note">This recording could not be saved. Please record it again.</p>}
        {mine && !rec && <p className={last!.advice ? "warn" : "good"} data-testid="state">{last!.advice || `${clock(last!.seconds)} recorded. ${saved ? "Saved ✓" : "Saving…"}`}</p>}
        <div className="acts">
          {mine && !rec ? <><button onClick={play}>▶ Listen</button><button onClick={toggle}>Record again</button><button className="main" onClick={next} data-testid="next">Next →</button></>
            : <><button className={`main rec ${rec ? "on" : ""}`} onClick={toggle} data-testid="rec">{rec ? `■ Stop  ${clock(secs)}` : done.has(item.id) ? "● Record again" : "● Record"}</button>{!rec && <button onClick={next}>{done.has(item.id) ? "Next →" : "Skip"}</button>}</>}
        </div>
        {!mine && !rec && <p className="small mid">Made a mistake? Say that sentence again and carry on.</p>}
      </footer>
    </div>
  );
}

function Who({ note, onCode }: { note: string; onCode: (c: string) => void }) {
  const [name, setName] = useState(""), [gender, setGender] = useState(""), [yes, setYes] = useState(false), [busy, setBusy] = useState(false), [err, setErr] = useState("");
  async function go() {
    setBusy(true); setErr(""); const r = await api("/api/register", { method: "POST", body: { name, gender, consent: yes, mic: "phone" } }); setBusy(false);
    if (r.ok) onCode(r.data.code); else setErr(r.data.error || "That did not work, please try again.");
  }
  return (<main className="talk"><h1>Urdu voice recording</h1>{note && <p className="note">{note}</p>}<p className="lead">Got a personal link? Open that one. New here? Tell us who you are.</p>
    <label>Your name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
    <label>Your voice<select value={gender} onChange={(e) => setGender(e.target.value)}><option value="">choose…</option><option>female</option><option>male</option></select></label>
    <label className="inline"><input type="checkbox" checked={yes} onChange={(e) => setYes(e.target.checked)} /> {META.consent}</label>
    {err && <p className="warn">{err}</p>}<button className="main big" disabled={busy || !name.trim() || !gender || !yes} onClick={go}>Continue</button></main>);
}
