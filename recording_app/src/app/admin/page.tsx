"use client";
import { useState } from "react";

type Sp = { code: string; name: string; gender: string; mic: string; created_at: string; takes: number; required: number; mb: number; finalized: string | null; talk: number; talkMinutes: number };
export default function Admin() {
  const [pw, setPw] = useState(""), [data, setData] = useState<{ speakers: Sp[]; totalTakes: number; totalMb: number } | null>(null), [err, setErr] = useState(""), [open, setOpen] = useState<string | null>(null), [takes, setTakes] = useState<any[]>([]);
  async function load() {
    setErr(""); const r = await fetch("/api/admin/list", { headers: { "x-admin-password": pw } }); const j = await r.json();
    if (!r.ok) return setErr(j.error || "failed"); setData(j);
  }
  async function listen(code: string) {
    setOpen(code); setTakes([]); const r = await fetch(`/api/admin/takes?speaker=${code}`, { headers: { "x-admin-password": pw } }); const j = await r.json(); if (r.ok) setTakes(j.takes);
  }
  async function listenTalk(code: string) {
    setOpen(code); setTakes([]); const r = await fetch(`/api/admin/talk?speaker=${code}`, { headers: { "x-admin-password": pw } }); const j = await r.json();
    if (r.ok) setTakes(j.parts.map((p: any) => ({ ...p, id: `${p.item} ${p.part}/${p.of}`, emotion: p.kind, text: p.title })));
  }
  return (
    <main><h1>Admin</h1>
      <div className="btns"><input type="password" placeholder="admin password" value={pw} onChange={(e) => setPw(e.target.value)} style={{ maxWidth: 260 }} /><button className="main" onClick={load}>Load</button></div>
      {err && <p className="warn">{err}</p>}
      {data && <><p>{data.speakers.length} speakers · {data.totalTakes} takes · {data.totalMb} MB</p>
        <table><thead><tr><th>Code</th><th>Name</th><th>Voice</th><th>Takes</th><th>MB</th><th>Finalised</th><th /><th>Conversations</th><th /></tr></thead><tbody>
          {data.speakers.map((s) => (<tr key={s.code}><td>{s.code}</td><td>{s.name}</td><td>{s.gender}</td><td>{s.takes}/{s.required}</td><td>{s.mb}</td><td>{s.finalized ? "✓ " + s.finalized.slice(0, 16) : "—"}</td><td><button onClick={() => listen(s.code)}>Listen</button></td><td>{s.talk ? `${s.talk} done, ${s.talkMinutes} min` : "—"}</td><td><button disabled={!s.talk} onClick={() => listenTalk(s.code)}>Listen</button></td></tr>))}
        </tbody></table></>}
      {open && <div className="card"><h3>{open}</h3>{takes.length === 0 && <p>Loading…</p>}
        {takes.map((t) => (<div key={t.id} style={{ borderTop: "1px solid #eee", padding: ".4em 0" }}><b>{t.id}</b> <span className="small">{t.emotion} · {t.seconds?.toFixed?.(1)} s · {t.flags?.join(" ") || "ok"}</span><div dir="rtl" style={{ fontSize: "1.3em" }}>{t.text}</div><audio controls preload="none" src={t.url} style={{ width: "100%" }} /></div>))}</div>}
    </main>
  );
}
