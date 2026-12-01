import { checkInvite, CODE_RE, fail, json } from "@/lib/auth";
import { getText, listAll, putObject } from "@/lib/s3";
import { REQUIRED } from "@/lib/script";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const q = (s: unknown) => `"${String(s ?? "").replace(/"/g, '""')}"`;

// The client lists every take it believes is stored (id + ETag). The server compares that with what the bucket actually holds.
// Only when nothing is missing or different does it write manifest.csv + final.json.
export async function POST(req: Request) {
  const bad = checkInvite(req); if (bad) return bad;
  try {
    const b = await req.json().catch(() => null);
    const code = String(b?.code || "").toLowerCase();
    if (!CODE_RE.test(code) || !Array.isArray(b?.takes)) return json({ ok: false, error: "bad request" }, 400);
    const sp = await getText(`speakers/${code}/speaker.json`);
    if (!sp) return json({ ok: false, error: "No such speaker code" }, 404);
    const { objects } = await listAll(`takes/${code}/`);
    const stored = new Map(objects.filter((o) => o.key.endsWith(".wav")).map((o) => [o.key.split("/").pop()!.replace(/\.wav$/, ""), o]));
    const expected = new Map<string, string>((b.takes as { id: string; etag: string }[]).map((t) => [t.id, t.etag]));
    const missing = [...expected.keys()].filter((id) => !stored.has(id));
    const mismatched = [...expected].filter(([id, etag]) => stored.has(id) && stored.get(id)!.etag !== etag).map(([id]) => id);
    const speaker = JSON.parse(sp);
    const need = REQUIRED.filter((r) => !stored.has(r.id)).map((r) => r.id);
    if (missing.length || mismatched.length) return json({ ok: false, missing, mismatched, notRecorded: need });
    const rows = ["id,block,emotion,split,text,file,duration_s,peak_dbfs,clipped_frac,sha256,flags,uploaded_at"];
    const ids = [...stored.keys()].sort();
    for (let i = 0; i < ids.length; i += 12) {
      const metas = await Promise.all(ids.slice(i, i + 12).map((id) => getText(`takes/${code}/${id}.json`)));
      metas.forEach((m, k) => {
        if (!m) return; const t = JSON.parse(m);
        rows.push([t.id, t.block, t.emotion, t.split, q(t.text), `${code}/audio/${t.id}.wav`, t.seconds.toFixed(2), t.peak_db.toFixed(1), t.clip.toFixed(5), t.sha256, q((t.flags || []).join(" ")), t.uploaded_at].join(","));
      });
    }
    await putObject(`speakers/${code}/manifest.csv`, rows.join("\n") + "\n", "text/csv");
    const summary = { code, name: speaker.name, takes: ids.length, required_total: REQUIRED.length, required_missing: need.length, finalized_at: new Date().toISOString() };
    await putObject(`speakers/${code}/final.json`, JSON.stringify(summary, null, 1), "application/json");
    return json({ ok: true, ...summary, notRecorded: need });
  } catch (e) { return fail(e); }
}
