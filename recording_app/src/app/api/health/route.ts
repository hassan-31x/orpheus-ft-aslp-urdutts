import { json } from "@/lib/auth";
import { bucket, listAll } from "@/lib/s3";
export const dynamic = "force-dynamic";

// Open this URL after deploying: it confirms the bucket is reachable (no secrets are returned).
export async function GET() {
  const env = { S3_ENDPOINT: !!process.env.S3_ENDPOINT, S3_BUCKET: !!process.env.S3_BUCKET, S3_ACCESS_KEY_ID: !!process.env.S3_ACCESS_KEY_ID,
    S3_SECRET_ACCESS_KEY: !!process.env.S3_SECRET_ACCESS_KEY, INVITE_CODE: !!process.env.INVITE_CODE, ADMIN_PASSWORD: !!process.env.ADMIN_PASSWORD };
  if (Object.values(env).some((v) => !v)) return json({ ok: false, env });
  try { await listAll("speakers/", "/"); return json({ ok: true, env, bucket: bucket() }); }
  catch (e: any) { return json({ ok: false, env, error: String(e?.name || e).slice(0, 120) }, 503); }
}
