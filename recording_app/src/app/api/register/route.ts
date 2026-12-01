import { randomBytes } from "node:crypto";
import { checkInvite, fail, json } from "@/lib/auth";
import { head, putObject } from "@/lib/s3";
import { META } from "@/lib/script";
export const dynamic = "force-dynamic";

const slug = (s: string) => s.normalize("NFKD").replace(/[^A-Za-z]/g, "").toLowerCase().slice(0, 4) || "spk";
const clip = (v: unknown, n: number) => String(v ?? "").trim().slice(0, n);

export async function POST(req: Request) {
  const bad = checkInvite(req); if (bad) return bad;
  try {
    const b = await req.json().catch(() => null);
    if (!b || typeof b !== "object") return json({ ok: false, error: "Bad request" }, 400);
    const name = clip(b.name, 80), gender = clip(b.gender, 10);
    if (!name) return json({ ok: false, error: "Name is required" }, 400);
    if (gender !== "male" && gender !== "female") return json({ ok: false, error: "Choose male or female voice" }, 400);
    if (b.consent !== true) return json({ ok: false, error: "Consent is required" }, 400);
    let code = "";
    for (let i = 0; i < 6; i++) {
      const c = slug(name) + randomBytes(3).toString("hex").slice(0, 4).replace(/[^a-z0-9]/g, "0");
      if (!(await head(`speakers/${c}/speaker.json`))) { code = c; break; }
    }
    if (!code) return json({ ok: false, error: "Could not allocate a speaker code, retry", retry: true }, 503);
    const speaker = {
      code, name, gender, age_range: clip(b.age, 12), region: clip(b.region, 80), mic: clip(b.mic, 40), include_optional: b.optional === true,
      consent: true, consent_text: META.consent, consent_version: META.consentVersion, script_version: META.scriptVersion,
      created_at: new Date().toISOString(), user_agent: clip(req.headers.get("user-agent"), 300),
    };
    await putObject(`speakers/${code}/speaker.json`, JSON.stringify(speaker, null, 1), "application/json");
    return json({ ok: true, code, speaker });
  } catch (e) { return fail(e); }
}
