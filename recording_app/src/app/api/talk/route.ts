import { createHash } from "node:crypto";
import { CODE_RE, fail, json } from "@/lib/auth";
import { getText, head, listAll, putObject } from "@/lib/s3";
import { complete, ITEMS, PART_SECONDS, TALK_VERSION } from "@/lib/talk";
import { flagsFor, parseWav } from "@/lib/wav";
export const dynamic = "force-dynamic";
export const maxDuration = 30;

const MAX_BYTES = 3_500_000; // a part of 50 s is 2.4 MB; Vercel's limit is 4.5 MB

// Who is this, and which items are stored already.
export async function GET(req: Request) {
  try {
    const code = (new URL(req.url).searchParams.get("speaker") || "").toLowerCase();
    if (!CODE_RE.test(code)) return json({ ok: false, error: "This link is not complete. Ask for your own link." }, 400);
    const sp = await getText(`speakers/${code}/speaker.json`);
    if (!sp) return json({ ok: false, error: "This link does not belong to anybody. Ask for your own link." }, 404);
    const { name, gender } = JSON.parse(sp);
    return json({ ok: true, speaker: { name, gender }, done: complete((await listAll(`talk/${code}/`)).objects.map((o) => o.key)) });
  } catch (e) { return fail(e); }
}

// One part of a take. Nothing is ever overwritten: every take has its own time in its name. Saved only when the bytes are proven to be the same.
export async function POST(req: Request) {
  try {
    const h = (k: string) => req.headers.get(k) || "", code = h("x-speaker").toLowerCase(), item = ITEMS.get(h("x-item")), at = h("x-at"), [part, of] = h("x-part").split("/").map(Number);
    if (!CODE_RE.test(code) || !item || !/^\d{13}$/.test(at) || !(part >= 1 && part <= of && of <= 9)) return json({ ok: false, error: "bad request" }, 400);
    if (Number(h("content-length") || 0) > MAX_BYTES) return json({ ok: false, error: "recording too large" }, 413);
    if (!(await head(`speakers/${code}/speaker.json`))) return json({ ok: false, error: "unknown speaker" }, 403);
    const body = Buffer.from(await req.arrayBuffer());
    if (body.length > MAX_BYTES || body.length < 100) return json({ ok: false, error: "bad size" }, 400);
    const sha = createHash("sha256").update(body).digest("hex");
    if (h("x-sha256").toLowerCase() !== sha) return json({ ok: false, error: "the upload arrived damaged, retrying", retry: true }, 422);
    let info;
    try { info = parseWav(body); } catch (e: any) { return json({ ok: false, error: `invalid audio: ${e.message}` }, 400); }
    if (info.seconds < 0.1 || info.seconds > PART_SECONDS + 5) return json({ ok: false, error: `length ${info.seconds.toFixed(1)} s is out of range` }, 400);
    const md5 = createHash("md5").update(body).digest(), key = `talk/${code}/${item.id}/${at}-${part}of${of}`;
    const have = await head(`${key}.wav`);
    if (have?.etag !== md5.toString("hex")) {
      const etag = await putObject(`${key}.wav`, body, "audio/wav", md5.toString("base64"));
      if (etag && etag !== md5.toString("hex")) return json({ ok: false, error: "storage checksum mismatch, retrying", retry: true }, 503);
    }
    await putObject(`${key}.json`, JSON.stringify({ speaker: code, item: item.id, kind: item.kind, title: item.title, version: TALK_VERSION, at: Number(at), part, of, lines: item.lines || null, hints: item.hints || null, sha256: sha, bytes: body.length,
      seconds: info.seconds, peak_db: info.peakDb, clip: info.clip, noise_floor_db: info.floorDb, snr_db: info.snrDb, flags: flagsFor(info), device: h("user-agent").slice(0, 200), uploaded_at: new Date().toISOString() }), "application/json");
    return json({ ok: true, sha256: sha, seconds: info.seconds });
  } catch (e) { return fail(e); }
}
