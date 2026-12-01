import "server-only";
import { timingSafeEqual } from "node:crypto";
import { NextResponse } from "next/server";
import { ConfigError } from "./s3";

function safeEq(a: string, b: string) {
  const x = Buffer.from(a), y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
}
export const json = (body: unknown, status = 200) => NextResponse.json(body, { status, headers: { "cache-control": "no-store" } });

export function checkInvite(req: Request): Response | null {
  const want = process.env.INVITE_CODE;
  if (!want) return json({ ok: false, error: "Server is not configured: INVITE_CODE is missing" }, 500);
  const got = req.headers.get("x-invite") || "";
  return safeEq(got.trim().toLowerCase(), want.trim().toLowerCase()) ? null : json({ ok: false, error: "Wrong invite code" }, 401);
}
export function checkAdmin(req: Request): Response | null {
  const want = process.env.ADMIN_PASSWORD;
  if (!want) return json({ ok: false, error: "Server is not configured: ADMIN_PASSWORD is missing" }, 500);
  return safeEq(req.headers.get("x-admin-password") || "", want) ? null : json({ ok: false, error: "Wrong admin password" }, 401);
}
export function fail(e: unknown) {
  if (e instanceof ConfigError) return json({ ok: false, error: e.message }, 500);
  console.error(e);
  return json({ ok: false, error: "Storage error, please retry", retry: true }, 503);
}
export const CODE_RE = /^[a-z0-9]{4,24}$/;
