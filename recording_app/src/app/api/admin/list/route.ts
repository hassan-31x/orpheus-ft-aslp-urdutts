import { checkAdmin, fail, json } from "@/lib/auth";
import { getText, listAll } from "@/lib/s3";
import { REQUIRED } from "@/lib/script";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

export async function GET(req: Request) {
  const bad = checkAdmin(req); if (bad) return bad;
  try {
    const { prefixes } = await listAll("speakers/", "/");
    const speakers = await Promise.all(prefixes.map(async (p) => {
      const code = p.split("/")[1];
      const [sp, fin, takes] = await Promise.all([getText(`speakers/${code}/speaker.json`), getText(`speakers/${code}/final.json`), listAll(`takes/${code}/`)]);
      const ids = takes.objects.filter((o) => o.key.endsWith(".wav"));
      const info = sp ? JSON.parse(sp) : {};
      return { code, name: info.name, gender: info.gender, mic: info.mic, created_at: info.created_at, takes: ids.length, required: REQUIRED.length,
        mb: +(ids.reduce((s, o) => s + o.bytes, 0) / 1e6).toFixed(1), finalized: fin ? JSON.parse(fin).finalized_at : null };
    }));
    speakers.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
    return json({ ok: true, speakers, totalTakes: speakers.reduce((s, x) => s + x.takes, 0), totalMb: +speakers.reduce((s, x) => s + x.mb, 0).toFixed(1) });
  } catch (e) { return fail(e); }
}
