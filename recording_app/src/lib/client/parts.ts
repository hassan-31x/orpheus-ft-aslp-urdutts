import { sha256Hex, wavBytes } from "./audio";

/** Parts of recordings that the server has not confirmed yet. They live in the browser's own storage, so a closed page or a lost connection loses nothing. */
export type Part = { key: string; code: string; item: string; at: number; part: number; of: number; pcm: Int16Array; error?: string };
const mem = new Map<string, Part>();
let dbp: Promise<IDBDatabase | null> | null = null;
const open = () => (dbp ||= new Promise((res) => {
  try {
    const r = indexedDB.open("urdu-talk", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("parts", { keyPath: "key" });
    r.onsuccess = () => res(r.result); r.onerror = () => res(null);
  } catch { res(null); }
}));
const ask = async <T,>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>) => { const db = (await open())!; return new Promise<T>((res, rej) => { const r = f(db.transaction("parts", mode).objectStore("parts")); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); }); };
export async function keep(p: Part) { if (!(await open())) mem.set(p.key, p); else await ask("readwrite", (s) => s.put(p)); }
export async function drop(key: string) { if (!(await open())) mem.delete(key); else await ask("readwrite", (s) => s.delete(key)); }
export async function waiting(code: string): Promise<Part[]> { const all = (await open()) ? await ask<Part[]>("readonly", (s) => s.getAll()) : [...mem.values()]; return all.filter((p) => p.code === code).sort((a, b) => a.at - b.at || a.part - b.part); }

/** Sends what waits, one part after the other, until the server has proven that it holds the same bytes. */
export function sender(code: string, changed: (left: Part[], error: string) => void) {
  let closed = false, busy = false, wait = 0;
  async function go() {
    if (closed || busy || Date.now() < wait) return;
    busy = true;
    try {
      for (const p of await waiting(code)) {
        if (closed) break;
        if (p.error) continue; // refused for good: it stays here, and the page asks for a new recording
        const wav = wavBytes(p.pcm, 24000), sha = await sha256Hex(wav);
        const r = await fetch("/api/talk", { method: "POST", body: wav as unknown as BodyInit, headers: { "content-type": "application/octet-stream", "x-speaker": code, "x-item": p.item, "x-at": String(p.at), "x-part": `${p.part}/${p.of}`, "x-sha256": sha } });
        const j = await r.json().catch(() => ({}));
        if (r.ok && j.ok && j.sha256 === sha) await drop(p.key);
        else if (r.status >= 400 && r.status < 500 && ![408, 422, 429].includes(r.status)) await keep({ ...p, error: String(j.error || `HTTP ${r.status}`) });
        else throw new Error(String(j.error || `HTTP ${r.status}`));
        changed(await waiting(code), "");
      }
    } catch (e: any) { wait = Date.now() + 5000; changed(await waiting(code), String(e?.message || e)); }
    finally { busy = false; }
  }
  const t = setInterval(go, 1500), on = () => { wait = 0; void go(); };
  window.addEventListener("online", on); void go();
  return { now: on, close: () => { closed = true; clearInterval(t); window.removeEventListener("online", on); } };
}
