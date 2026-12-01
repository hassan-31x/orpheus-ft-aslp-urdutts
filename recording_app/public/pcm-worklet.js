// Captures microphone samples. Posts {rms, pcm?} about every 43 ms; {flushed:true} after 'stop' so no tail samples are lost.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.rec = false; this.buf = new Float32Array(2048); this.n = 0;
    this.port.onmessage = (e) => {
      if (e.data === "start") { this.rec = true; this.n = 0; }
      else if (e.data === "stop") {
        const tail = this.rec && this.n ? this.buf.slice(0, this.n) : null;
        this.rec = false; this.n = 0;
        this.port.postMessage({ flushed: true, pcm: tail });
      }
    };
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.buf[this.n++] = ch[i];
      if (this.n === this.buf.length) {
        let s = 0; for (let k = 0; k < this.n; k++) s += this.buf[k] * this.buf[k];
        this.port.postMessage({ rms: Math.sqrt(s / this.n), pcm: this.rec ? this.buf.slice() : null });
        this.n = 0;
      }
    }
    return true;
  }
}
registerProcessor("pcm-capture", PcmCapture);
