import { shareBanner } from '../share.js'
import { surgery as s, liveKey } from '../surgery.js'
import { bytes, esc } from '../model.js'
import { HUB_ID } from './adapter.js'
import { getOpfsCacheSummary, clearOpfsCache } from './safetensors_opfs.js'

const web = () => ['http:', 'https:'].includes(location.protocol)
let selection = {
  source: 'hf',
  repoId: HUB_ID,
  runtimeMode: 'hot_lru',
  kvMode: 'gtkv_4bit_so4',
  useOpfs: true,
  url: '',
}
let picked = false
let loadingModel = null,
  controller,
  reportLoad
const presets = [
  ['instruct', 'Instruct 26.4B', HUB_ID],
  ['base', 'Base 26.4B', 'scasella91/Inkling-2-Mini-Base-GT-VQ4D-WebGPU'],
  ['toy', 'Toy 3.6 MB', null],
]

export function downloadMeter(start = performance.now()) {
  let shard,
    previous = 0,
    bytes = 0
  return (text, info, now = performance.now()) => {
    if (!info?.done || !Number.isFinite(info.remaining) || info.remaining < 0) return text
    if (info.shard !== shard) previous = 0
    shard = info.shard
    bytes += Math.max(0, info.done - previous)
    previous = info.done
    const speed = bytes / Math.max(0.001, (now - start) / 1000)
    const seconds = Math.ceil(info.remaining / speed)
    const time = (seconds >= 60 ? Math.floor(seconds / 60) + 'm ' : '') + (seconds % 60) + 's'
    return text + ' · ' + (speed / 1e6).toFixed(1) + ' MB/s · ~' + time + ' left'
  }
}

export function backendPanel() {
  const ctrl = new AbortController()
  let framed = false
  try {
    framed = window.self !== window.top
  } catch {
    framed = true
  }
  return {
    title: 'WebGPU engine',
    kicker: 'Live inference · Inkling Atlas',
    body: `<section class="gpu-board">
      <div><span class="eyebrow">Adapter</span><b id="gpu-hardware">Checking WebGPU…</b></div>
      <div><span class="eyebrow">Engine</span><b id="gpu-engine">${esc(s.label)}</b></div>
      <span id="gpu-limits" class="fine"></span><span id="gpu-memory" class="fine"></span>
    </section>
    ${framed ? `<aside class="gpu-notice fine">Open in a standalone tab so OPFS shard caching persists across sessions. <a href="${esc(location.href)}" target="_blank" rel="noopener noreferrer">Open standalone tab ↗</a></aside>` : ''}
    ${shareBanner(s)}
    <fieldset id="gpu-options">
      <div class="gpu-presets segmented" role="group" aria-label="Model presets">${presets.map(([key, label]) => `<button type="button" data-gpu-preset="${key}">${label}</button>`).join('')}</div>
      <label class="select-label">Model source<select id="gpu-source">
        <option value="local" disabled>Local · /model</option>
        <option value="hf">Hugging Face Hub</option>
        <option value="custom">Custom shard URL</option>
        <option value="toy" ${web() ? '' : 'disabled'}>Toy 48-Pass Demo · 3.6 MB</option>
      </select></label>
      <div id="gpu-hf">
        <label class="select-label">Hugging Face repo<input id="gpu-repo" type="text" autocomplete="off" placeholder="${HUB_ID}" value="${esc(selection.repoId)}"></label>
        <label class="select-label">HF token · optional, memory only<input id="gpu-token" type="password" autocomplete="off" placeholder="hf_…"></label>
      </div>
      <label id="gpu-custom" class="select-label">Checkpoint directory<input type="url" id="gpu-url" placeholder="https://example.org/checkpoint" value="${esc(selection.url)}"></label>
      <div class="gpu-modes">
        <label class="select-label">Weight residency<select id="gpu-mode">
          <option value="hot_lru">Hot + LRU · ~2.8 GiB</option>
          <option value="full_gpu">Full GPU · ~6.8 GiB</option>
          <option value="iphone_8gb">iPhone 8 GB · ~1.25 GiB</option>
        </select></label>
        <label class="select-label">KV cache<select id="gpu-kv">
          <option value="gtkv_4bit_so4">GT-KV · 4-bit SO(4)</option>
          <option value="fp32_exact">FP32 · exact</option>
        </select></label>
      </div>
      <div class="gpu-cache"><label><input type="checkbox" id="gpu-opfs"> Keep shards in OPFS</label>
        <span class="gpu-cache-meta"><span class="fine" id="gpu-cache-summary"></span><button type="button" class="quiet" id="gpu-clear">Clear cache</button></span></div>
    </fieldset>
    <button type="button" id="gpu-parity" class="outline-button" hidden>Run 16/16 Parity Self-Test</button>
    <div class="gpu-feedback">
      <progress id="gpu-progress" value="0" max="1"></progress>
      <output id="gpu-status" role="status"></output>
    </div>
    <div class="gpu-actions"><button type="button" id="gpu-disconnect" class="outline-button">Disconnect</button>
      <button type="button" id="gpu-cancel" class="outline-button" hidden>Cancel</button>
      <button type="button" id="gpu-load" class="wide-action">Load Model</button></div>
    <p class="fine" id="gpu-help">${liveKey() ? 'Disconnect WebGPU anytime to switch back to the local Metal engine.' : 'Prefer a local Metal GPU? Start <code>npm run live</code> and open its local URL.'}</p>`,
    dispose() {
      reportLoad = null
      ctrl.abort()
    },
    mount(root) {
      // Keep references scoped to this instance if the user closes during load.
      const $ = id => root.querySelector('#gpu-' + id)
      const source = $('source'),
        mode = $('mode'),
        kv = $('kv'),
        repo = $('repo'),
        token = $('token'),
        url = $('url'),
        opfs = $('opfs')
      const local = source.querySelector('[value=local]')
      const options = $('options'),
        parity = $('parity'),
        load = $('load'),
        cancel = $('cancel'),
        disconnect = $('disconnect'),
        clear = $('clear')
      const status = $('status'),
        progress = $('progress'),
        memory = $('memory'),
        engine = $('engine')
      let available = false,
        running = false
      source.value = selection.source
      mode.value = selection.runtimeMode
      kv.value = selection.kvMode
      opfs.checked = selection.useOpfs
      function report(text, fraction = 0, error = false) {
        status.textContent = text
        status.classList.toggle('failure', error)
        progress.value = fraction
      }
      reportLoad = report
      function controls() {
        cancel.hidden = !s.loading
        load.hidden = s.loading
        const apply = root.querySelector('[data-apply-recipe]')
        if (apply) {
          apply.disabled = !s.live || s.loading || running
          apply.previousElementSibling.textContent = s.live
            ? 'Applying this replaces your current stack.'
            : 'Connect a live engine to load and run it.'
        }
        options.disabled = running || s.webgpu || s.loading
        load.disabled = !available || options.disabled || s.busy || source.selectedOptions[0]?.disabled
        disconnect.disabled = running || !s.webgpu
        clear.disabled = running || s.webgpu || s.loading
        parity.hidden = s.webgpu
          ? !s.status.toy || s.status.kv_mode !== 'fp32_exact'
          : source.value !== 'toy' || kv.value !== 'fp32_exact'
        parity.disabled =
          running || !available || s.loading || (!s.webgpu && source.selectedOptions[0]?.disabled)
      }
      const toy = source.querySelector('[value=toy]')
      cancel.onclick = () => controller?.abort()
      for (const [key, , id] of presets) {
        root.querySelector('[data-gpu-preset=' + key + ']').onclick = () => {
          source.value = id ? 'hf' : 'toy'
          if (id) repo.value = id
          mode.value = 'hot_lru'
          source.onchange()
        }
      }
      function select() {
        for (const [key, , id] of presets) {
          const button = root.querySelector('[data-gpu-preset=' + key + ']')
          button.disabled = !id && toy.disabled
          const match = id
            ? source.value === 'hf' && repo.value.trim() === id && kv.value === 'gtkv_4bit_so4'
            : source.value === 'toy' && kv.value === 'fp32_exact'
          button.setAttribute('aria-pressed', match && mode.value === 'hot_lru')
        }
        $('hf').hidden = source.value !== 'hf'
        $('custom').hidden = source.value !== 'custom'
        controls()
      }
      source.onchange = () => {
        picked = true
        kv.value = source.value === 'toy' ? 'fp32_exact' : 'gtkv_4bit_so4'
        select()
        report(
          source.value === 'toy'
            ? 'Compact 48-visit test network with a simple word tokenizer.'
            : 'First run downloads ~6.7 GiB of quantized shards (cached in OPFS if enabled).',
        )
      }
      repo.oninput = kv.onchange = select
      mode.onchange = () => {
        if (mode.value === 'iphone_8gb') opfs.checked = true
        select()
      }
      const describe = async () => {
        const summary = await getOpfsCacheSummary()
        if (ctrl.signal.aborted) return
        $('cache-summary').textContent = summary.available
          ? summary.files + ' files · ' + bytes(summary.totalBytes)
          : 'OPFS unavailable'
        opfs.disabled = !summary.available
        if (opfs.disabled) opfs.checked = false
        engine.textContent = s.label
        memory.textContent = s.webgpu
          ? (await s.request('status')).memory.active_webgpu_buffer_gib + ' GiB active'
          : 'No WebGPU buffers'
      }
      async function probe() {
        if (loadingModel) report('Loading model…')
        if (web() && !liveKey()) {
          try {
            const res = await fetch('/api/webgpu-local', { signal: ctrl.signal })
            const data = res.ok ? await res.json() : {}
            if (ctrl.signal.aborted) return
            local.disabled = !data.model
            if (data.toy === false) toy.disabled = true
            select()
            if (!picked && !s.webgpu && (data.model || data.toy)) {
              source.value = data.model ? 'local' : 'toy'
              kv.value = data.model ? 'gtkv_4bit_so4' : 'fp32_exact'
              select()
            }
          } catch {
            /* Static hosts may not expose a local model endpoint. */
          }
        }
        if (ctrl.signal.aborted) return
        let canceled = false
        if (loadingModel)
          await loadingModel.catch(err => {
            canceled = err.name === 'AbortError'
          })
        if (ctrl.signal.aborted) return
        const adapter = s.webgpu
          ? s.backend.engine.adapter
          : await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
        if (ctrl.signal.aborted) return
        available = !!adapter
        const info = adapter?.info
        $('hardware').textContent = adapter
          ? [info?.vendor, info?.architecture].filter(Boolean).join(' · ') || 'WebGPU available'
          : 'WebGPU unavailable'
        $('limits').textContent = adapter
          ? 'Subgroups ' +
            (adapter.features.has('subgroups') ? 'yes' : 'no') +
            ' · max buffer ' +
            bytes(adapter.limits.maxBufferSize)
          : 'Use HTTPS or localhost'
        report(
          !available
            ? 'WebGPU isn’t available in this browser or context.'
            : s.webgpu
              ? 'Model ready. Disconnect first to load another checkpoint.'
              : s.loading
                ? 'Loading model…'
                : source.value === 'toy'
                  ? 'The 3.6 MB toy network runs locally in your browser.'
                  : 'First run downloads ~6.7 GiB of quantized shards (cached in OPFS if enabled).',
          s.webgpu ? 1 : 0,
          !available,
        )
        if (canceled) report('Load canceled.')
        controls()
        await describe()
      }
      const task = fn => async () => {
        if (running) return
        running = true
        controls()
        try {
          await fn()
          await describe()
        } catch (error) {
          if (error.name === 'AbortError') {
            report('Load canceled.')
            await describe()
          } else report(error.message, 0, true)
        } finally {
          running = false
          controls()
        }
      }
      const connect = async () => {
        selection = {
          source: source.value,
          repoId: repo.value.trim() || HUB_ID,
          runtimeMode: mode.value,
          kvMode: kv.value,
          useOpfs: opfs.checked,
          url: url.value.trim(),
        }
        const custom = source.value === 'custom'
        if (custom && !/^https?:\/\//i.test(selection.url))
          throw Error('Enter a valid HTTP or HTTPS URL for the checkpoint directory.')
        report('Preparing WebGPU…')
        const authToken = source.value === 'hf' ? token.value.trim() : null
        token.value = ''
        picked = true
        controller = new AbortController()
        const meter = downloadMeter()
        let shown = 0
        const pending = s.connectWebGPU(
          {
            ...selection,
            url: custom ? selection.url : undefined,
            authToken,
          },
          (text, fraction, info) => {
            shown = Math.max(shown, fraction)
            reportLoad?.(meter(text, info), shown)
          },
          controller.signal,
        )
        loadingModel = pending
        controls()
        const status = await pending.finally(() => {
          controller = null
          loadingModel = null
        })
        const fallback = status.memory.opfs_fallback_shards
        report(
          s.label +
            ' is ready. ' +
            (fallback ? 'Streaming some shards over HTTP Range. ' : '') +
            'Close this dialog to run a prompt.',
          1,
        )
      }
      load.onclick = task(connect)
      disconnect.onclick = task(async () => {
        await s.disconnectWebGPU()
        report('WebGPU buffers released.')
      })
      parity.onclick = task(async () => {
        if (!s.webgpu) await connect()
        const result = await s.backend.runToyParityTest((done, total) =>
          report('Verifying greedy tokens… ' + done + ' / ' + total, done / total),
        )
        const { passed, matched, total, maxLogitDiff } = result
        const comparison =
          maxLogitDiff == null ? '4-bit token reference' : 'max |Δlogit| ' + maxLogitDiff.toExponential(4)
        report(
          (passed ? 'Passed' : 'Mismatch') + ' · ' + matched + '/' + total + ' tokens · ' + comparison,
          1,
          !passed,
        )
      })
      clear.onclick = task(async () => {
        const result = await clearOpfsCache()
        if (!result.cleared) throw Error(result.reason)
        report('Cleared cached WebGPU shards from OPFS.')
      })
      select()
      probe().catch(error => report(error.message, 0, true))
    },
  }
}
