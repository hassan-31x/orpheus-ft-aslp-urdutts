import data from "@/data/talk.json";

/** Second session: calls and meetings, free talk and a few stories. One recording per item, sent in parts of under a minute. */
export type Line = { me: boolean; text: string; emotion?: string };
export type Item = { id: string; kind: "call" | "free" | "story"; title: string; role: string; lines?: Line[]; hints?: string[] };
const d = data as unknown as { version: string; sets: Record<string, string[]>; people: Record<string, string>; byVoice: Record<string, string>; items: Item[] };
export const TALK_VERSION = d.version;
export const ITEMS = new Map(d.items.map((i) => [i.id, i]));
/** A number for a speaker code (FNV-1a), so that talk.json can say who gets which set without naming anybody. */
const num = (code: string) => { let x = 2166136261; for (const c of code) x = Math.imul(x ^ c.charCodeAt(0), 16777619) >>> 0; return String(x); };
/** Everybody has their own set; somebody new gets the one that fits their voice (the verbs differ for a woman and a man). */
export const setFor = (code: string, gender: string): Item[] => d.sets[d.people[num(code)] || d.byVoice[gender] || d.byVoice.male].map((i) => ITEMS.get(i)!);

export const PART_SECONDS = 50;
const NAME = /\/([a-z]-[a-z0-9]+)\/(\d{13})-(\d)of(\d)\.wav$/;
export const parseKey = (key: string) => { const m = key.match(NAME); return m ? { item: m[1], at: Number(m[2]), part: Number(m[3]), of: Number(m[4]) } : null; };
/** The newest take of every item of which all parts have arrived. */
export function complete(keys: string[]) {
  const takes = new Map<string, { item: string; at: number; of: number; parts: Set<number> }>();
  for (const k of keys) { const p = parseKey(k); if (!p) continue; const id = `${p.item}/${p.at}`; if (!takes.has(id)) takes.set(id, { item: p.item, at: p.at, of: p.of, parts: new Set() }); takes.get(id)!.parts.add(p.part); }
  const best: Record<string, { at: number; of: number }> = {};
  for (const t of takes.values()) if (t.parts.size === t.of && (!best[t.item] || best[t.item].at < t.at)) best[t.item] = { at: t.at, of: t.of };
  return best;
}
