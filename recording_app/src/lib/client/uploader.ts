import { to24k, wavBytes, sha256Hex } from "./audio";
import { getTake, listTakes, putTake, Take } from "./idb";

/** Background upload queue: every take stays in IndexedDB until the server confirms the exact bytes (sha256 echo + ETag). */
export function createUploader(code: string, invite: string, onChange: () => void) {
  const busy = new Set<string>();
  const nextTry = new Map<string, number>();
  let closed = false;
  const MAX_PARALLEL = 2;

  async function one(t: Take) {
    busy.add(t.id);
    try {
      const wav = wavBytes(await to24k(t.pcm, t.rate), 24000);
      const sha = await sha256Hex(wav);
      const res = await fetch("/api/upload", {
        method: "POST",
        headers: { "x-invite": invite, "x-speaker": code, "x-take": t.id, "x-sha256": sha, "content-type": "application/octet-stream",
          "x-meta": JSON.stringify({ rate: t.rate, peak: t.peak, clip: t.clip, at: t.at }) },
        body: wav as unknown as BodyInit,
      });
      const j = await res.json().catch(() => ({} as Record<string, unknown>));
      const latest = await getTake(code, t.id);
      if (!latest || latest.at !== t.at) return; // re-recorded while uploading: the newer take has its own upload
      if (res.ok && j.ok && j.sha256 === sha) {
        await putTake({ ...latest, state: "saved", etag: String(j.etag), bytes: Number(j.bytes), sha256: sha, flags: (j.flags as string[]) || [], lastError: undefined });
      } else if (res.status >= 400 && res.status < 500 && ![401, 408, 422, 429].includes(res.status)) {
        await putTake({ ...latest, state: "rejected", lastError: String(j.error || `HTTP ${res.status}`) }); // needs a new recording, retrying will not help
      } else {
        throw new Error(String(j.error || `HTTP ${res.status}`));
      }
    } catch (e: any) {
      const latest = await getTake(code, t.id);
      if (latest && latest.at === t.at) {
        const attempts = latest.attempts + 1;
        nextTry.set(t.id, Date.now() + Math.min(30000, 1500 * 2 ** attempts));
        await putTake({ ...latest, attempts, lastError: String(e?.message || e).slice(0, 160) });
      }
    } finally {
      busy.delete(t.id);
      onChange();
      void pump();
    }
  }

  async function pump() {
    if (closed) return;
    const todo = (await listTakes(code)).filter((t) => t.state === "local" && !busy.has(t.id) && (nextTry.get(t.id) || 0) <= Date.now());
    for (const t of todo) { if (busy.size >= MAX_PARALLEL) break; void one(t); }
  }
  const timer = setInterval(pump, 2000);
  const onOnline = () => { nextTry.clear(); void pump(); };
  window.addEventListener("online", onOnline);
  return {
    kick: () => pump(),
    retryAll: () => { nextTry.clear(); return pump(); },
    close: () => { closed = true; clearInterval(timer); window.removeEventListener("online", onOnline); },
  };
}
