import { createHash } from "node:crypto";
import { checkInvite, CODE_RE, fail, json } from "@/lib/auth";
import { BY_ID } from "@/lib/script";
import { copy, head, putObject } from "@/lib/s3";
import { flagsFor, parseWav } from "@/lib/wav";
export const dynamic = "force-dynamic";
export const maxDuration = 30;

const MAX_BYTES = 3_500_000; // well under Vercel's 4.5 MB request limit (a 40 s take is 1.9 MB)

// One take per request. The server re-computes SHA-256, validates the WAV, writes it with Content-MD5 (the store rejects a corrupted
// body), checks the returned ETag, then writes a JSON sidecar. A take is only "saved" for the client after this returns ok.
export async function POST(req: Request) {
  const bad = checkInvite(req); if (bad) return bad;
  try {
    const speaker = (req.headers.get("x-speaker") || "").toLowerCase(), take = req.headers.get("x-take") || "", claimed = (req.headers.get("x-sha256") || "").toLowerCase();
    if (!CODE_RE.test(speaker)) return json({ ok: false, error: "bad speaker" }, 400);
    const row = BY_ID.get(take);
    if (!row) return json({ ok: false, error: "unknown take id" }, 400);
    const len = Number(req.headers.get("content-length") || 0);
    if (len > MAX_BYTES) return json({ ok: false, error: "recording too large" }, 413);
    if (!(await head(`speakers/${speaker}/speaker.json`))) return json({ ok: false, error: "unknown speaker: register first" }, 403);
    const body = Buffer.from(await req.arrayBuffer());
    if (body.length > MAX_BYTES || body.length < 100) return json({ ok: false, error: "bad size" }, 400);
    const sha = createHash("sha256").update(body).digest("hex");
    if (claimed !== sha) return json({ ok: false, error: "checksum mismatch (upload corrupted in transit), retry", retry: true }, 422);
    let info;
    try { info = parseWav(body); } catch (e: any) { return json({ ok: false, error: `invalid audio: ${e.message}` }, 400); }
    if (info.seconds < 0.3 || info.seconds > 40) return json({ ok: false, error: `recording length ${info.seconds.toFixed(1)} s is out of range` }, 400);
    if (info.peak < 0.002) return json({ ok: false, error: "recording is silent: check the microphone and re-record", reason: "silent" }, 400);
    const flags = flagsFor(info);
    const md5 = createHash("md5").update(body).digest();
    const wavKey = `takes/${speaker}/${take}.wav`, metaKey = `takes/${speaker}/${take}.json`;
    const existing = await head(wavKey);
    if (existing && existing.etag === md5.toString("hex")) return json({ ok: true, duplicate: true, etag: existing.etag, sha256: sha, bytes: body.length, flags, seconds: info.seconds });
    if (existing) await copy(wavKey, `takes_archive/${speaker}/${take}.${Date.now()}.wav`); // never lose an earlier version of a re-recorded take
    const etag = await putObject(wavKey, body, "audio/wav", md5.toString("base64"));
    if (etag && etag !== md5.toString("hex")) return json({ ok: false, error: "storage checksum mismatch, retry", retry: true }, 503);
    let client: unknown = null;
    try { client = JSON.parse(req.headers.get("x-meta") || "null"); } catch { /* optional */ }
    const meta = { id: take, speaker, block: row.block, emotion: row.emotion, split: row.split, text: row.text, sha256: sha, md5: md5.toString("hex"), bytes: body.length,
      seconds: info.seconds, peak_db: info.peakDb, rms_db: info.rmsDb, clip: info.clip, noise_floor_db: info.floorDb, snr_db: info.snrDb, flags, client, uploaded_at: new Date().toISOString() };
    await putObject(metaKey, JSON.stringify(meta), "application/json");
    return json({ ok: true, etag: md5.toString("hex"), sha256: sha, bytes: body.length, flags, seconds: info.seconds });
  } catch (e) { return fail(e); }
}
