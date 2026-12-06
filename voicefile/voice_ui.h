#pragma once

// Embedded single-file Voice Web UI served at GET / by voicefile.
// Connects to ws://<host>/v1/realtime, captures microphone audio at 16 kHz
// mono PCM16, and plays streamed 24 kHz mono PCM16 replies from the model.
inline constexpr const char kVoiceUiHtml[] = R"VOICEUI(<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>voicefile — Local Speech-to-Speech</title>
  <style>
    :root { color-scheme: light dark; }
    body {
      font-family: system-ui, -apple-system, sans-serif;
      max-width: 720px;
      margin: 2rem auto;
      padding: 0 1rem;
      line-height: 1.5;
    }
    h1 { margin-bottom: 0.25rem; }
    .subtitle { opacity: 0.75; margin-top: 0; margin-bottom: 1.5rem; }
    label { display: block; font-weight: 600; margin-bottom: 0.35rem; }
    textarea {
      width: 100%;
      box-sizing: border-box;
      padding: 0.6rem;
      font-family: inherit;
      font-size: 0.95rem;
      border-radius: 6px;
      border: 1px solid #8884;
      margin-bottom: 1rem;
    }
    .controls { display: flex; gap: 0.75rem; align-items: center; flex-wrap: wrap; }
    button {
      font-size: 1rem;
      padding: 0.6rem 1.2rem;
      border-radius: 6px;
      border: 1px solid #8886;
      cursor: pointer;
    }
    button.primary { font-weight: 600; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    #status { font-size: 0.9rem; opacity: 0.8; }
    #log {
      margin-top: 1.25rem;
      white-space: pre-wrap;
      background: #8881;
      border: 1px solid #8883;
      padding: 1rem;
      border-radius: 8px;
      min-height: 10rem;
    }
  </style>
</head>
<body>
  <h1>voicefile</h1>
  <p class="subtitle">Local speech-to-speech over <code>/v1/realtime</code></p>

  <label for="instructions">System instructions (optional, e.g. target language)</label>
  <textarea id="instructions" rows="2">You are a helpful, concise voice assistant.</textarea>

  <div class="controls">
    <button id="connectBtn" class="primary">Connect</button>
    <button id="talkBtn" disabled>Start Speaking</button>
    <span id="status">Disconnected</span>
  </div>

  <div id="log"></div>

  <script>
    const WS_URL = location.host
      ? (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/v1/realtime"
      : "ws://127.0.0.1:8080/v1/realtime";
    const IN_RATE = 16000;
    const OUT_RATE = 24000;

    let ws = null;
    let audioCtx = null;
    let micStream = null;
    let processor = null;
    let recording = false;
    let nextPlayTime = 0;

    const statusEl = document.getElementById("status");
    const logEl = document.getElementById("log");
    const connectBtn = document.getElementById("connectBtn");
    const talkBtn = document.getElementById("talkBtn");

    function log(text) {
      logEl.textContent += text;
    }

    function downsampleTo16k(float32, srcRate) {
      if (srcRate === IN_RATE) return float32;
      const ratio = srcRate / IN_RATE;
      const outLen = Math.floor(float32.length / ratio);
      const out = new Float32Array(outLen);
      for (let i = 0; i < outLen; i++) {
        out[i] = float32[Math.floor(i * ratio)];
      }
      return out;
    }

    function floatToPcm16Base64(float32) {
      const buf = new ArrayBuffer(float32.length * 2);
      const view = new DataView(buf);
      for (let i = 0; i < float32.length; i++) {
        const s = Math.max(-1, Math.min(1, float32[i]));
        view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      }
      const bytes = new Uint8Array(buf);
      let bin = "";
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      return btoa(bin);
    }

    function playPcm16Base64(b64) {
      if (!audioCtx) audioCtx = new AudioContext();
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const view = new DataView(bytes.buffer);
      const samples = new Float32Array(bytes.length / 2);
      for (let i = 0; i < samples.length; i++) {
        samples[i] = view.getInt16(i * 2, true) / 0x8000;
      }
      const buf = audioCtx.createBuffer(1, samples.length, OUT_RATE);
      buf.getChannelData(0).set(samples);
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(audioCtx.destination);
      const now = audioCtx.currentTime;
      if (nextPlayTime < now) nextPlayTime = now;
      src.start(nextPlayTime);
      nextPlayTime += buf.duration;
    }

    function connect() {
      if (!audioCtx) audioCtx = new AudioContext();
      ws = new WebSocket(WS_URL);
      statusEl.textContent = "Connecting...";
      ws.onopen = () => {
        statusEl.textContent = "Connected";
        talkBtn.disabled = false;
        connectBtn.textContent = "Reconnect";
      };
      ws.onclose = () => {
        statusEl.textContent = "Disconnected";
        talkBtn.disabled = true;
      };
      ws.onmessage = (e) => {
        const ev = JSON.parse(e.data);
        if (ev.type === "session.created") {
          ws.send(JSON.stringify({
            type: "session.update",
            session: {
              type: "realtime",
              instructions: document.getElementById("instructions").value,
              output_modalities: ["text", "audio"],
            },
          }));
        } else if (ev.type === "response.output_text.delta") {
          log(ev.delta);
        } else if (ev.type === "response.output_audio.delta") {
          playPcm16Base64(ev.delta);
        } else if (ev.type === "response.done") {
          log("\n---\n");
          if (!recording) statusEl.textContent = "Connected";
        } else if (ev.type === "error") {
          log("\n[ERROR] " + JSON.stringify(ev.error) + "\n");
          statusEl.textContent = "Error";
        }
      };
    }

    connectBtn.onclick = connect;

    talkBtn.onclick = async () => {
      if (!recording) {
        await audioCtx.resume();
        micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const source = audioCtx.createMediaStreamSource(micStream);
        processor = audioCtx.createScriptProcessor(4096, 1, 1);
        processor.onaudioprocess = (e) => {
          if (!recording || !ws || ws.readyState !== WebSocket.OPEN) return;
          const pcm16k = downsampleTo16k(e.inputBuffer.getChannelData(0), audioCtx.sampleRate);
          ws.send(JSON.stringify({
            type: "input_audio_buffer.append",
            audio: floatToPcm16Base64(pcm16k),
          }));
        };
        source.connect(processor);
        processor.connect(audioCtx.destination);
        recording = true;
        talkBtn.textContent = "Stop & Send";
        statusEl.textContent = "Listening...";
      } else {
        recording = false;
        processor.disconnect();
        micStream.getTracks().forEach((t) => t.stop());
        talkBtn.textContent = "Start Speaking";
        statusEl.textContent = "Generating response...";
        nextPlayTime = 0;
        ws.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
        ws.send(JSON.stringify({
          type: "response.create",
          response: { output_modalities: ["text", "audio"] },
        }));
      }
    };
  </script>
</body>
</html>
)VOICEUI";
