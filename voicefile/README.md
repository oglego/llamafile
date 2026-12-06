# voicefile

`voicefile` is a single-file local speech-to-speech server built on
[llamafile](https://github.com/mozilla-ai/llamafile) and `llama.cpp`'s OpenAI
Realtime-compatible WebSocket API (`/v1/realtime`). It embeds a Voice Web UI at
`/` so any audio-capable GGUF model (such as `LiquidAI/LFM3-Audio-2B-GGUF`)
works out of the box for microphone-to-speaker conversation.

> [!NOTE]
> Speech-to-speech uses the browser (or a `/v1/realtime` WebSocket client) for
> microphone capture and speaker playback. `llamafile`'s terminal `--chat` and
> `--cli` modes do not include live audio I/O.

## Quick Start

### 1. Build `voicefile` (or use a release binary)

```sh
make setup
.cosmocc/4.0.2/bin/make -j8 o//voicefile o//third_party/zipalign
```

### 2. Run directly from Hugging Face

```sh
./o/voicefile/voicefile -hf LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M
```

`voicefile` automatically downloads both the model weights and the matching
`mmproj` audio encoder/vocoder, then starts the server:

- **Voice Web UI:** Open `http://127.0.0.1:8080` in your browser, click
  **Connect**, and click **Start Speaking**.
- **Realtime WebSocket:** `ws://127.0.0.1:8080/v1/realtime`

You can also run with local files:

```sh
./o/voicefile/voicefile -m LFM3-Audio-2B-Q4_K_M.gguf -mm mmproj-LFM3-Audio-2B-Q8_0.gguf
```

## Packaging as a Single-File `.voicefile`

To bundle the model and audio projector (`mmproj`) into a single self-contained
executable (see [Creating llamafiles](../docs/creating_llamafiles.md) for
background on `zipalign`):

1. **Download the GGUF and `mmproj` files** from
   [LiquidAI/LFM3-Audio-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF):
   ```sh
   hf download LiquidAI/LFM3-Audio-2B-GGUF \
     LFM3-Audio-2B-Q4_K_M.gguf \
     mmproj-LFM3-Audio-2B-Q8_0.gguf \
     --local-dir .
   ```
2. **Create `.args`** in the same directory:
   ```text
   -m
   /zip/LFM3-Audio-2B-Q4_K_M.gguf
   -mm
   /zip/mmproj-LFM3-Audio-2B-Q8_0.gguf
   --host
   127.0.0.1
   --port
   8080
   -ngl
   9999
   ```
3. **Pack with `zipalign -j0` and run:**
   ```sh
   cp o/voicefile/voicefile LFM3-Audio-2B.voicefile
   o/third_party/zipalign/zipalign -j0 \
     LFM3-Audio-2B.voicefile \
     LFM3-Audio-2B-Q4_K_M.gguf \
     mmproj-LFM3-Audio-2B-Q8_0.gguf \
     .args
   chmod +x LFM3-Audio-2B.voicefile
   ./LFM3-Audio-2B.voicefile
   ```

## Example: Asking *"Why is the sky blue?"*

When you click **Start Speaking**, ask *"Why is the sky blue?"*, and click
**Stop & Send**:

1. **Microphone capture:** The embedded Voice UI captures your microphone,
   resamples it to **16 kHz mono 16-bit PCM**, and streams base64 chunks over
   `/v1/realtime` as `input_audio_buffer.append` events.
2. **Audio encoding:** `voicefile` feeds each chunk into `mtmd` (`mmproj`),
   encoding the audio into embeddings in the model's KV cache.
3. **Turn commit:** Stopping sends `input_audio_buffer.commit` and
   `response.create` with `"output_modalities": ["text", "audio"]`.
4. **Parallel text + speech generation:** The model generates text tokens and
   synthesizes **24 kHz mono 16-bit PCM** speech in parallel—no separate STT or
   TTS model is required.
5. **Streaming playback:** `voicefile` streams `response.output_text.delta`
   (transcript) and `response.output_audio.delta` (24 kHz PCM) back to the
   browser, which plays the audio as it arrives until `response.done`.

## Options

`voicefile` accepts all `llama.cpp` server options (`voicefile --help` lists
them all) plus `llamafile`-specific options:

- `--gpu TYPE`: GPU backend (`auto`, `apple`, `amd`, `nvidia`, `vulkan`, `disable`)
- `--unsecure`: disable `pledge()`/`unveil()` sandboxing
- `--confine-reads`: restrict server filesystem reads with `unveil()`
- `--path DIR`: serve custom static UI files instead of the embedded Voice UI
- `--no-ui`: disable serving the web UI altogether
- `--version`: print version and exit

## Programmatic `/v1/realtime` Access

Any OpenAI Realtime-compatible WebSocket client can connect directly to
`ws://127.0.0.1:8080/v1/realtime`:

| Direction | Sample Rate | Channels | Format |
| --- | --- | --- | --- |
| Input (client → server) | **16,000 Hz** | 1 (mono) | Signed 16-bit LE PCM (`pcm16`), base64 |
| Output (server → client) | **24,000 Hz** | 1 (mono) | Signed 16-bit LE PCM (`pcm16`), base64 |

- Set `"type": "realtime"` and `"output_modalities": ["text", "audio"]` (or
  `["audio"]`) in `session.update` or `response.create` so the model always
  returns spoken audio (omitting `output_modalities` defaults to `AUTO`).

## Troubleshooting

- **Only getting text back on `/v1/realtime`:** Ensure `session.type` is
  `"realtime"` (not `"transcription"`) and `"output_modalities"` includes
  `"audio"`.
- **Browser blocks microphone access:** Browsers only allow `getUserMedia` on
  `http://127.0.0.1`, `http://localhost`, or `https://` origins.
- **macOS Metal crash on model load after updating from an older `0.10.7` build:**
  If `~/.llamafile/v/0.10.7/ggml-metal.dylib` was cached from a build prior to
  the `llama.cpp` v0.8.0 update, remove `~/.llamafile/v/0.10.7` so the Metal
  library is rebuilt on next launch.
