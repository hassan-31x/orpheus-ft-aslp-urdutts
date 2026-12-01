import { checkInvite, CODE_RE, fail, json } from "@/lib/auth";
import { getText, head, listAll } from "@/lib/s3";
export const dynamic = "force-dynamic";

// Server truth for one speaker: who they are, which takes are stored (with ETags), and whether they were finalised.
export async function GET(req: Request) {
  const bad = checkInvite(req); if (bad) return bad;
  try {
    const code = (new URL(req.url).searchParams.get("speaker") || "").toLowerCase();
    if (!CODE_RE.test(code)) return json({ ok: false, error: "bad speaker code" }, 400);
    const sp = await getText(`speakers/${code}/speaker.json`);
    if (!sp) return json({ ok: false, error: "No such speaker code" }, 404);
    const { objects } = await listAll(`takes/${code}/`);
    const takes = objects.filter((o) => o.key.endsWith(".wav")).map((o) => ({ id: o.key.split("/").pop()!.replace(/\.wav$/, ""), etag: o.etag, bytes: o.bytes }));
    return json({ ok: true, speaker: JSON.parse(sp), takes, finalized: !!(await head(`speakers/${code}/final.json`)) });
  } catch (e) { return fail(e); }
}
