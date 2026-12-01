export type TakeState = "local" | "saved" | "rejected";
export type Take = {
  key: string; code: string; id: string; pcm: Int16Array; rate: number; seconds: number; peak: number; clip: number; at: string;
  state: TakeState; etag?: string; bytes?: number; sha256?: string; flags?: string[]; attempts: number; lastError?: string;
};

// IndexedDB with an in-memory fallback (private modes that block storage still work for the session).
const mem = new Map<string, Take>();
let dbp: Promise<IDBDatabase | null> | null = null;
function open(): Promise<IDBDatabase | null> {
  if (!dbp) dbp = new Promise((res) => {
    try {
      const r = indexedDB.open("urdu-rec-app", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("takes", { keyPath: "key" });
      r.onsuccess = () => res(r.result);
      r.onerror = () => res(null);
    } catch { res(null); }
  });
  return dbp;
}
const wrap = <T,>(r: IDBRequest<T>) => new Promise<T>((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });

export async function putTake(t: Take) {
  const db = await open();
  if (!db) { mem.set(t.key, t); return; }
  await wrap(db.transaction("takes", "readwrite").objectStore("takes").put(t));
}
export async function getTake(code: string, id: string): Promise<Take | undefined> {
  const db = await open();
  if (!db) return mem.get(`${code}:${id}`);
  return wrap<Take | undefined>(db.transaction("takes").objectStore("takes").get(`${code}:${id}`));
}
export async function listTakes(code: string): Promise<Take[]> {
  const db = await open();
  if (!db) return [...mem.values()].filter((t) => t.code === code);
  const all = await wrap<Take[]>(db.transaction("takes").objectStore("takes").getAll());
  return all.filter((t) => t.code === code);
}
export async function clearTakes(code: string) {
  for (const t of await listTakes(code)) {
    const db = await open();
    if (!db) mem.delete(t.key); else await wrap(db.transaction("takes", "readwrite").objectStore("takes").delete(t.key));
  }
}
