export type ApiResult<T = any> = { ok: boolean; status: number; data: T };
export async function api<T = any>(path: string, invite: string, init: { method?: string; body?: unknown } = {}): Promise<ApiResult<T>> {
  try {
    const res = await fetch(path, { method: init.method || "GET", headers: { "x-invite": invite, ...(init.body ? { "content-type": "application/json" } : {}) }, body: init.body ? JSON.stringify(init.body) : undefined });
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok && data.ok !== false, status: res.status, data };
  } catch {
    return { ok: false, status: 0, data: { error: "No connection to the server. Check your internet and retry." } as T };
  }
}
