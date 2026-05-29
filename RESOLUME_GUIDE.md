# Running AVTR-1 with Resolume (Lowest Latency) — Beta

This guide gets you the **current best possible latency** from AVTR-1 into Resolume using the direct NDI path (renderer emits NDI in the same process).

## Prerequisites

1. You are on the `beta` branch:
   ```bash
   git checkout beta
   ```

2. You have already done the normal AVTR-1 setup:
   - `pixi install`
   - Downloaded artifacts (`pixi run download`)
   - Built TensorRT engines (`pixi run build-trt-engines`)

3. NDI requirements (one time):
   - Download and install the **official NDI SDK** from https://ndi.video (free, requires email)
   - Install the Python binding:
     ```bash
     pip install ndi-python
     ```
     (Do this in the environments you actually use — at minimum the `streamer` env and the default renderer env.)
   - On Linux, make sure Avahi is running (required for NDI discovery):
     ```bash
     sudo apt install avahi-daemon
     sudo systemctl enable --now avahi-daemon
     ```

## The One Command You Want

From the project root:

```bash
python scripts/run_local_stream.py --ndi --ndi-name "AVTR-1"
```

Or using pixi:

```bash
pixi run -e streamer python scripts/run_local_stream.py --ndi --ndi-name "AVTR-1"
```

(You can even do `pixi run -e streamer python scripts/run_local_stream.py -- --ndi ...` — the script now tolerates the extra `--` that pixi sometimes inserts.)

This does the magic:
- Starts the heavy renderer **with direct NDI output** (frames go straight to NDI with almost no extra copies or hops)
- Starts the streamer (so you still get the browser UI for picking avatars, starting the conversation engine, etc.)
- Forwards the NDI flags to both sides

## What You Will See

- The usual renderer warmup logs
- Something like:
  ```
  NDI sender active from renderer (lowest latency path): AVTR-1
  ```
- The browser URL (usually http://127.0.0.1:8081 or 7860)

## In Resolume

1. Open Resolume
2. Right-click in the Sources panel → **NDI Sources**
3. You should see **AVTR-1** (or whatever name you used)
4. Double-click it — the avatar video + audio should appear as a source

You can now use it like any other NDI source (route it to layers, apply effects, record, stream, etc.).

## Using the Browser UI at the Same Time

Yes — open the URL printed in the terminal. Pick an avatar + background, choose OpenAI Realtime or Cartesia, enter your keys, and click Start.

The NDI feed to Resolume will update in real time with the rendered result.

## Alternative Ways to Launch

- With a custom name:
  ```bash
  python scripts/run_local_stream.py --ndi --ndi-name "MyAvatar"
  ```

- Using pixi:
  ```bash
  pixi run -e streamer python scripts/run_local_stream.py --ndi --ndi-name "AVTR-1"
  ```

- If you only want the streamer part (advanced):
  ```bash
  pixi run -e streamer python -m avaturn_live_streamer.local_stream_cli --ndi
  ```
  (You must still start the renderer separately with `NDI_SOURCE_NAME` in the environment.)

## Troubleshooting

- "NDI output requested but ndi-python is not installed"  
  → Install `ndi-python` in the environment that is actually running the renderer (usually the default pixi env).

- No NDI source appears in Resolume  
  → Make sure the NDI SDK is installed and Avahi is running. Restart the script after installing.

- "renderer /health did not become 200"  
  → Normal first-time behavior if engines are still building or CUDA is slow. Wait longer or check logs.

- Audio is missing or out of sync in Resolume  
  → This is expected to be "good enough" for VJ work. The renderer-side NDI path prioritizes video latency. You can fine-tune A/V offset inside Resolume if needed.

## Current Best Path Summary

- `--ndi` on the beta branch → renderer emits NDI directly = current lowest latency option.
- The old streamer-only NDI worklet is still available as a fallback/dual feed.

Enjoy feeding Resolume!
