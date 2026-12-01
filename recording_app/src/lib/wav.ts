// Server-side WAV parsing and quality statistics (client sends 24 kHz mono 16-bit PCM).
export type WavInfo = { rate: number; seconds: number; peak: number; peakDb: number; clip: number; rmsDb: number; floorDb: number; snrDb: number };

export function parseWav(buf: Buffer): WavInfo {
  if (buf.length < 44 || buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") throw new Error("not a WAV file");
  let off = 12, rate = 0, channels = 0, bits = 0, fmt = 0, dataStart = -1, dataLen = 0;
  while (off + 8 <= buf.length) {
    const id = buf.toString("ascii", off, off + 4), size = buf.readUInt32LE(off + 4);
    if (id === "fmt ") { fmt = buf.readUInt16LE(off + 8); channels = buf.readUInt16LE(off + 10); rate = buf.readUInt32LE(off + 12); bits = buf.readUInt16LE(off + 22); }
    else if (id === "data") { dataStart = off + 8; dataLen = Math.min(size, buf.length - dataStart); break; }
    off += 8 + size + (size % 2);
  }
  if (dataStart < 0) throw new Error("no audio data");
  if (fmt !== 1 || channels !== 1 || bits !== 16 || rate !== 24000) throw new Error(`expected 24 kHz mono 16-bit PCM, got ${rate} Hz ${channels} ch ${bits}-bit`);
  const n = Math.floor(dataLen / 2);
  const x = new Int16Array(n);
  for (let i = 0; i < n; i++) x[i] = buf.readInt16LE(dataStart + i * 2);
  let peak = 0, clipped = 0, sumsq = 0;
  for (let i = 0; i < n; i++) { const a = Math.abs(x[i]) / 32768; if (a > peak) peak = a; if (a >= 0.999) clipped++; sumsq += a * a; }
  const win = 600, frames: number[] = [];
  for (let i = 0; i + win <= n; i += win) { let s = 0; for (let j = 0; j < win; j++) { const a = x[i + j] / 32768; s += a * a; } frames.push(20 * Math.log10(Math.sqrt(s / win) + 1e-9)); }
  frames.sort((a, b) => a - b);
  const pct = (p: number) => (frames.length ? frames[Math.min(frames.length - 1, Math.floor(frames.length * p))] : -120);
  const db = (v: number) => 20 * Math.log10(v + 1e-9);
  return { rate, seconds: n / rate, peak, peakDb: db(peak), clip: n ? clipped / n : 0, rmsDb: db(Math.sqrt(sumsq / Math.max(1, n))), floorDb: pct(0.2), snrDb: pct(0.9) - pct(0.2) };
}

export function flagsFor(w: WavInfo): string[] {
  const f: string[] = [];
  if (w.seconds < 0.8) f.push("short");
  if (w.clip > 0.002) f.push("clipped");
  if (w.peakDb < -30) f.push("quiet");
  if (w.floorDb > -45 || w.snrDb < 20) f.push("noisy");
  return f;
}
