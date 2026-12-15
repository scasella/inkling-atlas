# Inkling Atlas quickstart

## Open the offline viewer

1. Save the repository’s [index.html](index.html) locally and open it in a current browser. If you see source code on a hosting site, download the raw file first.
2. Select **fox** in the token strip. Drag to orbit and click a sheet to unfold it. Use the visit selector to find **Pass 2 · L12 · Global Sink**.
3. Open **Attention & Sinks** to compare heads, **Loop Lab** to compare passes or **Parameters** to inspect the precision grid. Press **Esc** to close a dialog or fold the layer back into the model.

The **Offline replay** badge means the browser is reading bundled data. You can inspect activations and tensor crops and preview a scope. Select that button to load WebGPU, or use the local Metal server for live editing. Use **Example → Local recordings → Open recording** for a saved `.inkling.json` file.

## Build from source

Use Node.js 20.19 or newer and npm. Run these commands in the repository root.

```sh
npm ci
npm run build
```

The build embeds data, code, fonts and licenses in `index.html`. Rebuild after changing source or recordings. For automatic rebuilds during UI work, `npm run dev` serves the offline viewer at [127.0.0.1:4173](http://127.0.0.1:4173). The live server reads the existing build.

## Run WebGPU

Use a WebGPU browser on localhost or HTTPS. Open **Offline replay** to see the detected adapter, subgroup support and buffer limit. Select **Hugging Face Hub** or **Custom shard URL** for a remote export. The URL should point to the directory containing `config.json`, `gt_vq4d_manifest.json`, the shards and, for the full model, `tokenizer.json`. The optional HF read token stays in memory. Prompts and edits run in the tab.

For local files, run the following command after building. Either directory is optional. The corresponding environment variables are `INKLING_WEBGPU_MODEL_DIR` and `INKLING_WEBGPU_TOY_DIR`.

```sh
npm run webgpu -- --port 4175 --model-dir /path/to/GT-VQ4D --toy-dir /path/to/toy_parity_model
```

1. Open [127.0.0.1:4175](http://127.0.0.1:4175). Select **Offline replay** and choose **Instruct 26.4B**, **Base 26.4B**, **Toy 3.6 MB** or a local source. Local discovery only runs when you open this panel over HTTP or HTTPS.
2. Use **Hot + LRU** for the 26.4B model with about 2.8 GiB of GPU buffers plus 4.5 GiB of host RAM. **Full GPU** needs about 6.8 GiB. **iPhone 8 GB** keeps fewer resident experts and streams from storage. Deeper loops, FP32 KV and edits can increase memory use.
3. Choose **Load Model**. Check the speed and ETA or use **Cancel** to stop. In an embedded Space, **Open standalone tab** helps keep cached shards across sessions. Once loaded, close the panel, enter a short prefix and press **Run**. For a first smoke test try `The quick brown fox jumps over the lazy` with zero new tokens. Use **Disconnect** before changing models or clearing the persistent OPFS cache. Export recipes before disconnecting.
4. For the 3.6 MB **Toy 48-Pass Demo**, choose **FP32 · exact** and run the parity self-test. This checkpoint uses a deterministic word tokenizer. It has 128 hidden dimensions, 2 heads and 4 of 16 experts with 64 neurons each. Only exported traces receive padding for Atlas replay.

**Parity references.** The toy fixture pairs golden prefill and 16-token decode logits with **FP32 · exact** KV, so the 16/16 parity self-test targets `fp32_exact` (matching the Wave 20 runtime). In **GT-KV · 4-bit SO(4)** mode, both the toy network and the 26.4B export use the pure packed 4-bit SO(4) global KV path; the WebGPU suite verifies exact clean-vs-traced logit equality and 16/16 `hot_lru` vs `full_gpu` agreement on 4-bit KV as well as 16/16 FP32 golden parity (`max |Δlogit| < 0.015`).

**Static hosting.** Publish the single built `index.html` over HTTPS, for example on a static Space or Pages site. Supply shards separately through Hub or a custom host with CORS and `206 Partial Content` for `Range` requests. Allow the chosen model and redirect origins in `connect-src`, the bundled inline code and styles, data fonts and `worker-src blob:` when configuring CSP. For the demo, serve its files under `/toy_parity_model/` or supply its directory as a custom URL. File replay never probes a server.

## Set up live Metal inference

The reference machine is an Apple Silicon M4 Pro with 24 GB of unified memory. Use a native arm64 Python environment with Metal support. The following environment mirrors the local Inkling runtime’s Python 3.13, MLX version and Inkling-capable MLX-VLM revision. The CPU requirements file alone covers only the lightweight dependencies.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r scripts/requirements.txt
python3 -m pip install 'mlx==0.32.5' 'git+https://github.com/Neywa-Labs/mlx-vlm.git@e46fb77e916500fff60aac464bcc0454a847dabc'
python3 -c "import mlx.core as mx; from mlx_vlm.models.inkling2.language import _route; print(mx.default_device())"
```

The engine imports Inkling-specific routing, convolution and cache helpers. If you already have a compatible environment, activate it and check the import before starting. To keep Python in the active environment, set `INKLING_ATLAS_NO_REEXEC=1`. Otherwise the launcher can switch to a developer-local environment when MLX-VLM is missing and that path exists.

For the first run, explicitly select the [3-bit checkpoint](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit). Allow space for the roughly 11.91 GiB checkpoint plus the runtime and caches. A repository ID can trigger a download.

```sh
npm run live -- --model scasella91/Inkling-2-Mini-GT-MLX-3bit
```

For later runs with a complete cached checkpoint, use `npm run live`. Discovery looks in the Hugging Face hub cache, honoring `HF_HUB_CACHE` and `HF_HOME`, and checks 3-bit before 2-bit. To use a local directory, run `npm run live -- --model /path/to/checkpoint`. The bundled parameter map describes the 3-bit inventory.

Open the address printed by the server, normally [127.0.0.1:4174](http://127.0.0.1:4174). Wait for the **Metal GPU** badge. Keep the terminal open. Press **Ctrl+C** to stop the server after saving any recordings or recipes.

### Try the controls on CPU

For synthetic traces without a model download, use a Python environment with NumPy.

```sh
python3 -m pip install -r scripts/requirements.txt
npm run live -- --mock
```

The **Mock engine** badge identifies synthetic values. Use them for UI checks only. Add `--port 4189` after `--mock` if another process uses 4174.

## First experiment

**Example → Guided experiments…** offers four starting points. Try **Preview offline** for a recorded example or **Run live** after connecting. The inspector defaults to **Raw**. Switch to **Chat** for the Inkling assistant template. Toy uses raw input in either mode.

1. In Model view, enter `The quick brown fox`, set **Tokens** to 0 and click **Run**. The inspector reports next-token probabilities without generating a continuation.
2. Keep L at 3. Select visit 24, the second use of L12. **This visit** limits the intervention to that sheet. Click **Block** beside Message. Auto-apply reruns the prompt after a short delay. If disabled in Settings, click **Run**.
3. Return to Model view. Select **Causal Diff**. Locate the amber tick, compare peak and final Δh, then click a downstream bar. The white marker follows the selected visit. The [comparison guide](README.md#run-a-controlled-comparison) explains the units.
4. Change the **Mid L12 share** to test how the midpoint and endpoint mix, or click a routed expert and choose **Ban**. Use the edits badge to undo or **Reset all** before testing a different intervention.

### Inspect one neuron

1. After a live run, open **Expert routing** at visit 24. Select a routed expert and keep **This visit** selected. Use **Sort** to rank the 1,152 neurons by impact, or enter `412` in **Jump to #** and press Enter.
2. Click **0×** on the selected row. After the run, the amber row shows the original hidden value and zero. Check the impact, then use the slider for a 0–3× scale or enter `2.5` under **Clamp** and click **Apply**. The edit affects all tokens routed to this expert at the selected visit.
3. Click **Reset** beside Apply to remove that neuron’s local edit. **Reset neurons** clears this expert's edits in the selected scope. An inherited layer or pass edit can become visible again.
4. Try **Gate row ↗** and **Down col ↗**. The latter opens Weight Lab at **Target → Column** with a vertical band on column 412. Check the preview for 2,304 weights and all three uses of L12. The arrow keys move the selection. Use the back arrow to return to the neuron.

For direct logit attribution, select **Target**, optionally choose **vs Foil**, then sort by **|Δlogit|**, **+Δlogit** or **−Δlogit**. **Score 8 experts** adds signed totals to the routed buttons. Toy scores four experts. The offline fox experiment includes the top 24 neurons by impact at visit 24. Other offline views show recorded dimensions 0–7.

### Run a denoising sweep

Open **Loop Lab → Causal Patching**. Try **Factual recall** and **Residual** with **Every 2nd** for a faster 26.4B run. Choose **Run sweep**. Each cell replaces one activation at the last prompt token. Hover or click to see recovery, the logit difference change, target probability and top prediction. **Inspect visit** opens the layer. **Recurrent msg** starts at pass 2. **Cancel** stops the sweep and leaves your current recording and edits intact.

### Patch and revert a weight

Open **Weight Lab** at L12 and select `self_attn.q_proj`. Select a cell with the mouse or arrow keys. Choose **Row** and check that the band and preview show the intended row and 2,304 weights. Set the scale and apply it. The physical matrix is shared by all L12 visits. Wait for the prediction and KL readout, then click **Revert Last**.

For a direct replacement, use **Cell Patch**. Check the coordinates and proposed value. For a contrast experiment, open **H_GT + LEACE**, load the preset and review both prompt groups, layers, projections and alpha. Apply the edit, inspect the covariance residual and evaluate a different prompt. **Revert All** in Weight Lab clears weight patches. **Reset all** in the edits panel also clears hooks and restores L = 3.

## Save a run

Choose **Example → Record a prompt** to record and play a short greedy completion. Return to that dialog and click **Save recording**. To save the intervention separately, click the edits badge and **Export Recipe**. Importing a recipe replaces the live edit stack. Recordings and recipes may contain prompt text.

For a link, use **Copy share link** in the edits panel. Open the URL on a device with access to Atlas, connect a compatible backend, then choose **Apply shared recipe**. A file URL points to the local file, so share the fragment with another copy or use a hosted URL. Anyone with the link can read the prompt and edits. **Export delta JSON** saves the changes and comparison metrics after a run.

With the MLX environment active, you can also create a portable trace from the command line.

```sh
python3 scripts/record.py --prompt 'The quick brown fox' --tokens 2 --loop-passes 3 --portable fox.inkling.json
```

The CLI accepts L = 1–9 and 0–16 new tokens. The token inspector also offers 0–16. The engine estimates trace size before running and rejects traces above 128 MiB. Reduce prompt length, new tokens or L if needed. The `--all` recorder option regenerates inventory and examples under `data/` by default. Use `--out-dir` for a separate destination.

## Verification

Run the core checks after changes. Formatting writes files, and the build updates the standalone viewer.

```sh
npm run format
npm run format:check
npm run build
npm test
python3 -m unittest discover -s tests -p 'test_inkling_engine.py'
```

The browser checks use Playwright. Install Chromium with `npx playwright install chromium` if necessary, or set `CHROME_PATH` to a compatible executable. For WebKit, run `npx playwright install webkit` first.

| Command | Coverage |
| --- | --- |
| `npm run test:webgpu -- --toy-dir /path/to/toy_parity_model` | Apple Metal WebGPU parity, CPU/GPU decoding, layouts, cancellation, chat, sharing, DLA and patch sweeps. Add `--full-model-dir /path/to/GT-VQ4D` for the full 26.4B smoke test. |
| `npm run test:browser` | Offline file, no external requests, view changes, dialog controls and desktop-to-phone layout |
| `npm run test:fallback` | Same workflow with WebGL disabled |
| `npm run test:webkit` | Offline workflow in WebKit |
| `npm run test:zoom` | Camera, picking and layer transitions |
| `npm run test:dev` | Static preview and allowed routes |
| `npm run test:live -- --mock` | Local synthetic server, edited layouts, neuron ablation and clamping, row and column links, weight controls, export and offline reimport |
| `python3 -m tests.metal` | Optional MLX checkpoint test for chat, DLA, prefix restoration and all four sweep components |
| `npm run test:live` | Same workflow on a local MLX model, optionally selected with `INKLING_MODEL` |

The browser layout checks allow at most 2 px horizontal rounding and 3 px extra inspector scroll height. The compact inspector budgets are 505 px at 1366 × 768 and 540 px at 1280 × 800. The live checks require zero inspector overflow.

### Capture twelve views

Start a dedicated live or mock server at L = 3 with no active edits. In another terminal, run the capture script from the same build.

```sh
node scripts/capture_views.mjs --url http://127.0.0.1:4174 --out artifacts/inkling
```

The script checks for a clean session, temporarily blocks a message and bans an expert for the diff, then clears those edits. Avoid editing that server during capture. It saves the overview, unfolded layer, 48-visit diff, Loop Lab, attention, weight editor, parameters, loaded LEACE preset, expert modal and a 1280 × 800 laptop view. It then selects expert 95, pins it if idle, ablates neuron 412 and captures `11_neuron_inspector.png` and `12_weight_down_col.png` before clearing the temporary edits. Use a different output folder to preserve earlier captures.

## Troubleshooting

- **Offline replay after starting the server** — Open the printed loopback URL in a new tab. A previously opened file stays offline.
- **No cached checkpoint** — Pass the full model ID or the directory containing the config and every weight shard.
- **Missing Inkling imports** — Check which Python is active and verify the MLX-VLM revision above. Restart the server after switching environments.
- **Memory pressure** — Close other model processes, start with a short prompt and zero new tokens, then increase depth or generation gradually.
- **Pending forward pass** — Check auto-apply in Settings or click Run. A proposed weight change is only measured after the engine returns a new trace.
