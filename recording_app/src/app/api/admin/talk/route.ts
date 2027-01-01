import { GetObjectCommand } from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";
import { checkAdmin, CODE_RE, fail, json } from "@/lib/auth";
import { bucket, getText, listAll, s3 } from "@/lib/s3";
import { complete, parseKey } from "@/lib/talk";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

// The newest complete take of every item of one speaker: its parts in order, each with a signed URL (15 minutes). ?all=1 gives every take.
export async function GET(req: Request) {
  const bad = checkAdmin(req); if (bad) return bad;
  try {
    const q = new URL(req.url).searchParams, code = (q.get("speaker") || "").toLowerCase();
    if (!CODE_RE.test(code)) return json({ ok: false, error: "bad speaker code" }, 400);
    const keys = (await listAll(`talk/${code}/`)).objects.map((o) => o.key).filter((k) => k.endsWith(".wav")), best = complete(keys);
    const want = keys.map((key) => ({ key, ...parseKey(key)! })).filter((p) => p.item && (q.get("all") || best[p.item]?.at === p.at)).sort((a, b) => a.item.localeCompare(b.item) || a.at - b.at || a.part - b.part);
    const parts: unknown[] = [];
    for (let i = 0; i < want.length; i += 12) parts.push(...(await Promise.all(want.slice(i, i + 12).map(async (p) => {
      const m = await getText(p.key.replace(/\.wav$/, ".json"));
      return { ...(m ? JSON.parse(m) : p), key: p.key, url: await getSignedUrl(s3(), new GetObjectCommand({ Bucket: bucket(), Key: p.key }), { expiresIn: 900 }) };
    }))));
    return json({ ok: true, parts });
  } catch (e) { return fail(e); }
}
