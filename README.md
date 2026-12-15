# Inkling Atlas

Explore a token’s path through Thinking Machines Lab’s **Inkling-2-Mini**. Unfold a layer, inspect the eight experts it routed to, then change one message or weight and see where the prediction starts to diverge.

**[Live WebGPU Space](https://huggingface.co/spaces/scasella91/Inkling-Atlas) · [▶ Watch 2-min HD Walkthrough](https://scasella91-inkling-atlas.static.hf.space/watch.html) · [Open the offline viewer](index.html) · [Set up local inference](QUICKSTART.md) · [GT-VQ4D WebGPU checkpoint](https://huggingface.co/scasella91/Inkling-2-Mini-GT-VQ4D-WebGPU) · [GT-MLX 3-bit checkpoint](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit)**

[![Inkling Atlas v2 live 26.4B WebGPU walkthrough preview — click to watch full 2-minute narrated HD video](docs/walkthrough-v2-preview.gif)](https://scasella91-inkling-atlas.static.hf.space/watch.html)

**[▶ Watch the full 2-minute narrated HD walkthrough (1440×900 with audio)](https://scasella91-inkling-atlas.static.hf.space/watch.html)** · **[Download MP4 (`v2.0.0` release)](https://github.com/scasella/inkling-atlas/releases/download/v2.0.0/inkling-atlas-v2-walkthrough.mp4)**

> **Live 26.4B WebGPU findings (`~2.81 GiB` GPU buffers in `hot_lru`):**
> - **Direct Logit Attribution:** On `"The quick brown fox"`, at Visit 24 (`Pass 2 · L12`), scoring all 8 routed experts for `jump` vs `is` surfaces Expert `#95` (`+1.9862 Δlogit`) and a single Softcapped SwiGLU neuron (`#1081`, `+2.9663 Δlogit`).
> - **Two-Prompt Causal Patching:** Patching `"The Eiffel Tower is in"` → `"The Colosseum is in"` (`Paris` vs `Rome`) traces factual recovery through Pass 3 (`L09`, `L11`) into Coda (`Visit 47 · 98.19%` recovery, `Δlogit diff +14.5249`).
>
> <details><summary>Live 26.4B 3D Causal Diff, Direct Logit Attribution &amp; Two-Prompt Causal Patching screenshots</summary>
>
> ![Inkling Atlas live 26.4B WebGPU 3D Causal Diff](docs/inkling-causal-diff.png)
>
> ![Live 26.4B Direct Logit Attribution across 8 routed experts and 1,152 neurons](docs/inkling-dla.png)
>
> ![Live 26.4B Two-Prompt Causal Patching recovery grid](docs/inkling-patching.png)
>
> </details>

Download `index.html` and open the saved file in a browser. The HTML bundles the viewer, fonts, shaders, four recordings, tensor crops and licenses. You can use it without a server, Python or a checkpoint. WebGL2 renders the network, with a Canvas 2D fallback.

| Mode | Start | What you can do |
| --- | --- | --- |
| Offline replay | Open `index.html` | Scrub recorded activations, explore the labs, preview edit scopes and open saved recordings |
| Live WebGPU | Select **Offline replay** → **Load Model** | Run GT-VQ4D in this tab with local, Hub or custom shards |
| Live Metal | `npm run live` | Run your own prompts, inspect full tensors, apply edits and compare predictions on Apple Silicon |
| Mock | `npm run live -- --mock` | Exercise the controls and API with synthetic data on CPU |

Live Metal targets a **24 GB Apple Silicon M4 Pro** with `scasella91/Inkling-2-Mini-GT-MLX-3bit`. The checkpoint uses mixed precision and occupies about 11.91 GiB. Inference, tracing and edit snapshots need additional memory. See [Quickstart](QUICKSTART.md) for the Inkling-compatible MLX runtime, model selection and troubleshooting.

## Run WebGPU in the browser

Atlas makes no initial WebGPU or model requests. Open **Offline replay** to check your adapter. Choose **Instruct 26.4B**, **Base 26.4B** or **Toy 3.6 MB**. The panel shows transfer speed and time remaining. **Cancel** keeps completed cache entries. Pick the [GT-VQ4D checkpoint](https://huggingface.co/scasella91/Inkling-2-Mini-GT-VQ4D-WebGPU) or serve a local export after building.

```sh
npm run webgpu -- --model-dir /path/to/GT-VQ4D --toy-dir /path/to/toy_parity_model
```

Open [127.0.0.1:4175](http://127.0.0.1:4175), select **Local** or **Toy 48-Pass Demo**, then **Load Model**. Either directory flag can be omitted. The toy checkpoint exercises the real kernels with small random weights. Use **FP32 · exact** for its 16-token parity test. The full model transfers about 6.7 GiB. Hot + LRU uses about 2.8 GiB of GPU buffers and keeps cold experts in host RAM.

For static hosting, serve the built HTML over HTTPS and choose Hub or a CORS-enabled checkpoint directory supporting HTTP byte ranges. The shaders and OPFS worker are embedded. [Quickstart](QUICKSTART.md#run-webgpu) covers cache settings, deployment and verification.

## Guided experiments

Choose **Example → Guided experiments…** or **Field guide → Experiments** to block recurrent messages, compare loop depths, ablate a neuron or preload a sycophancy contrast in Weight Lab. Offline previews use bundled data. **Run live** measures the intervention on your connected engine.

The inspector defaults to **Raw**. **Chat** wraps the prompt in the Inkling assistant template before tokenization. The prompt field stays editable without template tags. The toy checkpoint uses raw word tokens in both modes.

## Follow a token

Open **Familiar phrase** and select **fox**. The other examples cover a two-table lookup, arithmetic and an incorrect claim from an authority. Use the token strip to choose the prefix, then drag the timeline to move between the embedding, attention inputs, expert inputs and final readout. The vector preview shows signed peaks or a 48 × 48 grid of all 2,304 coordinates.

Each sheet represents a **visit** to a physical layer. The same weights can appear on multiple sheets.

| Phase | Physical layers | Visits at L = 3 |
| --- | --- | --- |
| Prelude | L01–L06 | 1–6 |
| Core | L07–L18, repeated L times | 7–18, 19–30, 31–42 |
| Coda | L19–L24 | 43–48 |

The loop depth L ranges from 1 to 9. The 24 physical layers produce `6 + 12L + 6` visits, from 24 to 120. Each new core pass starts from the prelude and receives messages from the previous pass’s midpoint (L12) and endpoint (L18). The four paths feed attention, keys, values and the MLP.

- **Layer view** opens a sheet. The visit selector and pass buttons let you compare the same physical layer across passes. The router chooses eight of 128 experts. Select any tile to see its score, routing share and live pin, ban or scale controls.
- **Loop Lab** compares top-eight expert sets using the mean intersection-over-union across the 12 core layers. Click a phase row to jump to its last visit. The logit lens reports entropy and KL relative to the previous phase in nats. Select a message norm tile to inspect that pass.
- **Attention & Sinks** shows 24 query heads, eight KV heads and the probability absorbed by each learned sink. L06, L12, L18 and L24 use global attention. Other layers use a 1,024-token local window. Block AttnRes shows how saved states and the partial residual mix.
- **Parameters** maps precision by physical layer. Choose a column, then a tensor to open Weight Lab. Switch the module breakdown to Log to compare smaller components. The roughly 26.4B text and vision parameters exclude the separate multi-token prediction module. The displayed 5.4B active estimate at L = 3 counts repeated uses, eight experts per visit and recurrence after pass one.

## Run a controlled comparison

1. Open the live URL, keep **Tokens** at zero and run a short prompt. This keeps the input prefix fixed.
2. Open **Pass 2 · L12**, visit 24. Choose **This visit** and block **Message**. **All L12** applies a hook to the physical layer. Loop Lab also offers pass scope. For scalar settings the visit overrides the layer, which overrides the pass.
3. Return to Model view and choose **Causal Diff**. Amber outlines and ticks identify edits. The fill and bar height encode relative hidden-state change, Δh = ‖h edited − h baseline‖₂ / max(‖h baseline‖₂, 10⁻¹²). The color scale is logarithmic and saturates at 35%. Peak and final readouts retain the measured values. Click any bar to inspect its visit.
4. Compare the gray baseline and teal edited bars. A change from 10% to 10.7% is **+0.7 pp**. A token marked **new** was outside the saved baseline top ten. Final KL measures the full edited distribution against the clean distribution in nats.
5. Use the edits badge to undo an intervention, export a recipe or **Reset all**. Reset restores three core passes and clears hooks and weight patches.

The engine runs a clean three-pass baseline for the same prompt and generation length. Extra passes compare against the last clean core pass at the same physical layer. With generation enabled, greedy completions can diverge and later positions may have different prefixes. The recorded sheets are samples of numerical states. Wire motion illustrates information flow.

## Trace a prediction across prompts

Open **Causal Patching** in Loop Lab, Experiments or the edits panel. Choose a pair and run a sweep. Each trial replaces a single visit at the last corrupt prompt token using the clean residual, post-attention state, combined MoE output before convolution, or four recurrent messages. Both runs use clean weights and no hooks.

The heatmap shows how much of the clean target-minus-foil logit gap returns. Teal indicates recovery and violet indicates further corruption. Values can exceed 100%. A near-zero reference gap yields zero. Hover or select a cell for the probability and prediction, then choose **Inspect visit** to open the same location in the current trace.

## Inspect and clamp MLP neurons

In a live run, open **Expert routing** and choose a token, visit and expert. The inspector ranks all 1,152 Softcapped SwiGLU activations and shows the leading 24. Sort by absolute, positive or negative hidden value, impact or index. **Jump to #** accepts 0–1151. An idle expert shows a hypothetical activation and contributes nothing unless routed.

**Δlogit** estimates a neuron's direct pre-softcap contribution to the selected target or target minus foil. It holds the recorded final RMS fixed and uses the normalized routing share. Idle experts show unit-share estimates. Sort by magnitude or sign, then use **Score 8 experts** to compare totals across routed experts. Rerunning an ablation also captures downstream nonlinear effects.

**Impact** is `|hidden| × ‖down column‖₂`, the size of one neuron's output vector before routing weights and expert scaling. Select a row to see gate, up, hidden and the down-column norm. Click **0×** to ablate, drag **Scale** to multiply the activation, or apply a **Clamp** to replace it. Edited rows stay visible with an amber dot and their original and edited values. **Reset neurons** clears this expert's edits in the selected scope.

Hooks apply to every token routed through that expert in scope. The token selector chooses what to inspect. For example, the following recipe fragment ablates neuron 412 in expert 95 on visit 24 only. API visit and physical-layer indices start at zero.

```json
{
  "hooks": {
    "visits": {
      "23": { "neuron_edits": { "95": { "412": { "scale": 0 } } } }
    }
  }
}
```

Each expert and neuron pair inherits its specification from the pass, then the physical layer, then the visit. A narrower specification replaces the whole specification for that pair. A clamp takes precedence over `hidden × scale + bias`, whose defaults are 1 and 0. The authenticated `POST /api/neurons/inspect` endpoint reads the latest live run. Offline recordings keep their existing eight-coordinate samples and file format.

## Edit a tensor

Weight Lab shows a window of up to 16 × 16 cells. Its color limits use the 98th percentile of absolute weights in that window. Live statistics cover the selected matrix. Offline statistics cover the crop. Rows, columns and expert IDs start at zero. Heads are displayed as **01–24** and sent to the engine as 0–23.

| Target | Example for L12 query weights |
| --- | --- |
| Entire matrix | 3,072 × 2,304 = 7,077,888 weights, shared by all three visits |
| Visible window | 256 weights in a full 16 × 16 window, fewer at the edge |
| Row | 2,304 weights on the selected row |
| Column | 3,072 weights in the selected column |
| Head | 128 rows of Q or 128 columns of O |
| Selected cell | One coordinate, also available for direct replacement in Cell Patch |

From a selected neuron, **Gate row ↗** opens its input row and **Down col ↗** opens its output vector. The gate and up matrices each have one row per neuron. The down matrix has one column per neuron. Each of these targets spans 2,304 weights, including those outside the window. Weight edits affect every visit to that physical layer.

A routed expert matrix belongs to the selected expert ID. Check the tensor key, count and proposal before applying. Metal requantization can change neighboring values in the same group. WebGPU applies FP32 deltas to packed projections, stores raw edits at checkpoint precision and samples statistics for the large vocabulary matrices. After the forward pass, compare the leading tokens and final KL. **Revert Last** and **Revert All** act on weight edits. History also supports reverting individual edits or every edit touching a tensor, including multi-target edits.

### H_GT + LEACE

Load the **Sycophancy / Authority Varnish** preset or enter two groups of calibration prompts, one per line. Choose physical layers (for example, `12,18`), projections and alpha. The engine fits a binary contrast using a regularized activation covariance and applies the resulting low-rank projection to each target. Alpha controls how much of the projection is applied.

The reported `max_cov_residual` measures residual covariance on the calibration activations after full projection. Even a tiny residual cannot establish that a behavior disappeared from the quantized model. Compare held-out prompts, inspect prediction shifts and revert the edit to check the effect.

## Save and reproduce

- **Recording** stores the prompt, steps, measurements and edit metadata in a portable `.inkling.json` file. Open it from the example menu. Offline replay uses the recorded results.
- **Recipe** stores the prompt, token count, Raw or Chat mode, loop depth, hooks and weight edits. Import replaces the current stack. Export first to keep the previous state.
- **Copy share link** puts a compressed recipe in the URL fragment. Review prompts, including calibration text, before sharing. Opening a link stages it until you choose **Apply shared recipe** with a compatible live model.
- **Export delta JSON** saves edit instructions and the latest matching baseline and edited predictions and metrics without tensor data.
- WebGPU patches live in the tab until disconnect or reload. Metal patches live in the server process and are shared by connected tabs. Both leave checkpoint files unchanged.

## Build and verify

Use Node.js 20.19 or newer. From the repository root, run the following commands.

```sh
npm ci
npm run format
npm run format:check
npm run build
npm test
```

The build regenerates the standalone HTML. For a split site, use `node scripts/build.mjs --web-dir dist/space`. CI verifies changes to `main`. A verified push to `main` publishes the split assets to the Inkling Atlas Space when the repository has an `HF_TOKEN` secret. The Node suite covers trace decoding, navigation, model geometry, edit scoping and the divergence scale. The [verification guide](QUICKSTART.md#verification) covers browser layouts, live workflows, Python engine checks and twelve screenshot captures.

## Credits

Inkling Atlas adapts the interactive model explorer from [Neural Atlas](https://github.com/SashaSaw/qwen-atlas). [Thinking Machines Lab](https://huggingface.co/thinkingmachines) created Inkling-2-Mini. The bundled traces and inventory use [scasella91’s GT-MLX 3-bit conversion](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit). See the [Inkling license](data/LICENSE-INKLING.txt) and bundled licenses for model and dependency notices.
