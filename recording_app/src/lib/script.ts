import rows from "@/data/script.json";
import metaJson from "@/data/meta.json";

export type Row = { seq: number; id: string; block: string; emotion: string; text: string; split: "train" | "test"; optional: boolean };
export type EmoInfo = { ur: string; color: string; cue: string; img: string; optional: boolean };
export const SCRIPT = rows as Row[];
export const META = metaJson as unknown as {
  emotions: Record<string, EmoInfo>; blocks: Record<string, string>; core: string[]; optional: string[];
  scriptVersion: string; consentVersion: string; consent: string;
};
export const BY_ID = new Map(SCRIPT.map((r) => [r.id, r]));
export const REQUIRED = SCRIPT.filter((r) => !r.optional);
