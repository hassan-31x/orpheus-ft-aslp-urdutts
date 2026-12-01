import { GetObjectCommand } from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";
import { checkAdmin, CODE_RE, fail, json } from "@/lib/auth";
import { bucket, getText, listAll, s3 } from "@/lib/s3";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

// Takes of one speaker with metrics and a 15-minute signed URL each, so the admin page can play them back.
export async function GET(req: Request) {
  const bad = checkAdmin(req); if (bad) return bad;
  try {
    const code = (new URL(req.url).searchParams.get("speaker") || "").toLowerCase();
    if (!CODE_RE.test(code)) return json({ ok: false, error: "bad speaker code" }, 400);
    const { objects } = await listAll(`takes/${code}/`);
    const ids = objects.filter((o) => o.key.endsWith(".wav")).map((o) => o.key.split("/").pop()!.replace(/\.wav$/, "")).sort();
    const out: unknown[] = [];
    for (let i = 0; i < ids.length; i += 12) {
      out.push(...(await Promise.all(ids.slice(i, i + 12).map(async (id) => {
        const m = await getText(`takes/${code}/${id}.json`);
        const url = await getSignedUrl(s3(), new GetObjectCommand({ Bucket: bucket(), Key: `takes/${code}/${id}.wav` }), { expiresIn: 900 });
        return { ...(m ? JSON.parse(m) : { id }), url };
      }))));
    }
    return json({ ok: true, takes: out });
  } catch (e) { return fail(e); }
}
