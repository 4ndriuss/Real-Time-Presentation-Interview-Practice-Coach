/**
 * AudioWorkletProcessor untuk menangkap mikrofon browser, melakukan downsampling
 * real-time ke 16.000 Hz mono Float32, dan mengirim chunk 100 ms (1600 sampel)
 * ke main thread melalui zero-copy Transferable ArrayBuffer.
 */
class PCM16kProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetRate = opts.targetSampleRate || 16000;
    this.chunkSamples = opts.chunkSamples || 1600; // 100 ms @ 16 kHz
    this.ratio = sampleRate / this.targetRate;
    this.phase = 0.0;
    this.outBuffer = new Float32Array(this.chunkSamples);
    this.outIndex = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const channel = input[0];
    if (!channel || channel.length === 0) {
      return true;
    }

    if (this.ratio === 1) {
      for (let i = 0; i < channel.length; i++) {
        this._pushSample(channel[i]);
      }
    } else {
      let pos = this.phase;
      const len = channel.length;
      while (pos < len) {
        const idx0 = Math.floor(pos);
        const idx1 = Math.min(idx0 + 1, len - 1);
        const frac = pos - idx0;
        const sample = channel[idx0] + (channel[idx1] - channel[idx0]) * frac;
        this._pushSample(sample);
        pos += this.ratio;
      }
      this.phase = pos - len;
    }

    return true;
  }

  _pushSample(value) {
    this.outBuffer[this.outIndex++] = value;
    if (this.outIndex >= this.chunkSamples) {
      let sumSq = 0;
      for (let i = 0; i < this.chunkSamples; i++) {
        const s = this.outBuffer[i];
        sumSq += s * s;
      }
      const rms = Math.sqrt(sumSq / this.chunkSamples);

      const chunk = this.outBuffer;
      this.outBuffer = new Float32Array(this.chunkSamples);
      this.outIndex = 0;
      this.port.postMessage({ pcm: chunk.buffer, rms }, [chunk.buffer]);
    }
  }
}

registerProcessor("pcm-16k-processor", PCM16kProcessor);
