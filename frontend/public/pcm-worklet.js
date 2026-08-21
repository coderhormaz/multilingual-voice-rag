class SignalPcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate;
    this.phase = 0;
    this.pending = [];
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input) return true;
    while (this.phase < input.length) {
      const index = Math.floor(this.phase);
      const sample = Math.max(-1, Math.min(1, input[index] ?? 0));
      this.pending.push(sample < 0 ? sample * 0x8000 : sample * 0x7fff);
      this.phase += this.ratio;
    }
    this.phase -= input.length;
    if (this.pending.length >= 1600) {
      const values = this.pending.splice(0, 1600);
      const pcm = Int16Array.from(values);
      let energy = 0;
      for (const value of values) energy += (value / 0x7fff) ** 2;
      const rms = Math.sqrt(energy / values.length);
      this.port.postMessage({ pcm: pcm.buffer, rms }, [pcm.buffer]);
    }
    return true;
  }
}

registerProcessor("signal-pcm-processor", SignalPcmProcessor);
