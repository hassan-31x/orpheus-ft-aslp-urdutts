export const dbfs = (x: number) => (x > 0 ? 20 * Math.log10(x) : -120);

export function floatToInt16(f: Float32Array): Int16Array {
  const o = new Int16Array(f.length);
  for (let i = 0; i < f.length; i++) { const v = Math.max(-1, Math.min(1, f[i])); o[i] = v < 0 ? v * 32768 : v * 32767; }
  return o;
}
export function stats(f: Float32Array) {
  let peak = 0, clipped = 0;
  for (let i = 0; i < f.length; i++) { const a = Math.abs(f[i]); if (a > peak) peak = a; if (a >= 0.999) clipped++; }
  return { peak, clip: f.length ? clipped / f.length : 0 };
}
export function wavBytes(pcm: Int16Array, rate: number): Uint8Array {
  const n = pcm.length, b = new ArrayBuffer(44 + n * 2), v = new DataView(b);
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  new Int16Array(b, 44, n).set(pcm);
  return new Uint8Array(b);
}
function resampleLinear(pcm: Int16Array, from: number, to: number): Int16Array {
  if (from === to) return pcm;
  const n = Math.round(pcm.length * to / from), out = new Int16Array(n), r = from / to;
  for (let i = 0; i < n; i++) { const x = i * r, a = Math.floor(x), f = x - a, p = pcm[a] || 0, q = pcm[Math.min(a + 1, pcm.length - 1)] || 0; out[i] = p + (q - p) * f; }
  return out;
}
export async function to24k(pcm: Int16Array, rate: number): Promise<Int16Array> {
  if (rate === 24000) return pcm;
  try {
    const f = new Float32Array(pcm.length);
    for (let i = 0; i < f.length; i++) f[i] = pcm[i] / 32768;
    const n = Math.round(f.length * 24000 / rate), ctx = new OfflineAudioContext(1, n, 24000), buf = ctx.createBuffer(1, f.length, rate);
    buf.copyToChannel(f, 0);
    const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination); src.start();
    return floatToInt16((await ctx.startRendering()).getChannelData(0));
  } catch { return resampleLinear(pcm, rate, 24000); }
}
export async function sha256Hex(data: Uint8Array): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", data as unknown as BufferSource);
  return [...new Uint8Array(d)].map((x) => x.toString(16).padStart(2, "0")).join("");
}

/** Microphone capture through an AudioWorklet. Raw PCM (no echo cancellation / noise suppression / auto gain). */
export class Mic {
  rate = 48000;
  onLevel: (db: number) => void = () => {};
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private node: AudioWorkletNode | null = null;
  private chunks: Float32Array[] = [];
  private recording = false;
  private flushWaiter: (() => void) | null = null;

  get ready() { return !!this.node; }
  async init() {
    if (this.stream?.getTracks().some((t) => t.readyState === "ended")) this.close(); // a call or another app took the microphone: ask for it again
    if (this.node) { if (this.ctx!.state !== "running") await this.ctx!.resume(); return; }
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    this.ctx = new AudioContext();
    await this.ctx.resume();
    this.rate = this.ctx.sampleRate;
    await this.ctx.audioWorklet.addModule("/pcm-worklet.js");
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "pcm-capture", { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
    this.node.port.onmessage = (e: MessageEvent) => {
      const d = e.data;
      if (typeof d.rms === "number") this.onLevel(dbfs(d.rms));
      if (d.pcm && this.recording) this.chunks.push(d.pcm as Float32Array);
      if (d.flushed) { if (d.pcm) this.chunks.push(d.pcm as Float32Array); this.flushWaiter?.(); }
    };
    const mute = this.ctx.createGain(); mute.gain.value = 0;
    src.connect(this.node); this.node.connect(mute); mute.connect(this.ctx.destination);
  }
  start() { this.chunks = []; this.recording = true; this.node!.port.postMessage("start"); }
  async stop(): Promise<Float32Array> {
    const done = new Promise<void>((res) => { this.flushWaiter = res; setTimeout(res, 300); });
    this.node!.port.postMessage("stop");
    await done;
    this.recording = false;
    let n = 0; for (const c of this.chunks) n += c.length;
    const out = new Float32Array(n); let o = 0;
    for (const c of this.chunks) { out.set(c, o); o += c.length; }
    this.chunks = [];
    return out;
  }
  close() { this.stream?.getTracks().forEach((t) => t.stop()); this.ctx?.close(); this.node = null; this.ctx = null; this.stream = null; }
}
