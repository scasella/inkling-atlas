import { encodeRecipe, shareBanner } from './share.js'
import { config, shapes, product, matrixCrop, visitInfo, two, esc, num, clamp, clean, pct } from './model.js'
import { surgery as s, targets } from './surgery.js'
import { disabled, editRack, option, runButton } from './controls.js'
import { attachHeat, heatmap, heatLegend, signed } from './probes.js'

export const tensorBits = key =>
  config.quantization[(key === 'lm_head' ? 'language_model.' : 'language_model.model.') + key]?.bits
export const shortKey = key => key.replace(/^layers\.\d+\./, '')
export function groupOf(k) {
  if (k === 'message_queries' || k.includes('.controllers.')) return 'Recurrence · Looped core'
  if (!k.startsWith('layers.')) return 'Bookends'
  if (k.includes('.self_attn.')) return 'Attention'
  if (k.includes('.mlp.')) return 'MoE · ' + (s.native?.n_routed_experts ?? 128) + ' experts'
  return 'Residual & norms'
}
export function tensorGroups(phys, keys = Object.keys(shapes)) {
  const groups = {}
  for (const k of keys) {
    if (k.startsWith('layers.') && !k.startsWith('layers.' + phys + '.')) continue
    ;(groups[groupOf(k)] ??= []).push(k)
  }
  return groups
}
const recipes = () =>
  `<div class="row recipes"><button class="outline-button" data-export ${disabled()}>Export Recipe</button><button class="outline-button" data-import ${disabled()}>Import Recipe</button><input hidden type="file" accept=".json" id="recipe-file"></div>`
const history = key =>
  `<div class="history-list">${s.weightEdits.map((e, i) => `<div class="row"><span>${esc(e.summary)}${e.expert_id != null ? ' · #' + Number(e.expert_id) : ''}${targets(e).includes(key) ? ' · This tensor' : ''}${e.max_cov_residual == null ? '' : ' · max_cov_residual ' + Number(e.max_cov_residual).toExponential(3)}</span><button class="quiet" data-revert="${i}">Revert</button></div>`).join('') || '<p class="fine">No weight patches active yet.</p>'}</div><div class="row">${key ? `<button class="soft" data-revert-key ${s.weightEdits.some(e => targets(e).includes(key)) ? '' : 'disabled'}>Revert Tensor</button>` : ''}<button class="soft" data-revert-all ${s.weightEdits.length ? '' : 'disabled'}>Revert All</button></div>${recipes()}`
function downloadJSON(name, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}
function recipeEvents(root, key) {
  const file = root.querySelector('#recipe-file')
  const revert = spec => s.revertWeightEdit(spec).catch(s.onError)
  const all = root.querySelector('[data-revert-all]')
  if (all) all.onclick = () => revert({ all: true })
  if (!file) return
  root.querySelector('[data-export]').onclick = async () => {
    try {
      downloadJSON('inkling-recipe.json', await s.exportRecipe())
    } catch (e) {
      s.onError(e)
    }
  }
  root.querySelector('[data-import]').onclick = () => file.click()
  file.onchange = async () => {
    try {
      if (file.files[0]) await s.importRecipe(await file.files[0].text())
    } catch (e) {
      s.onError(e)
    }
    file.value = ''
  }
  if (key) root.querySelector('[data-revert-key]').onclick = () => revert({ key })
}

export function stackPanel() {
  return {
    title: 'Surgery stack',
    kicker: 'Edits & recipes',
    body: `${shareBanner(s)}<p>${s.live ? 'Importing a recipe replaces your active hooks, loop depth, and weight patches—export first if you want to save your current setup.' : 'Load WebGPU or start <code>npm run live</code> to apply edits or restore a saved recipe.'}</p>
 <section class="sub-section">${editRack(true)}<div class="row">Loop depth · ${s.loopPasses} ${s.pending ? runButton() : ''}</div></section>
 <section class="sub-section"><h3>Weight history</h3>${history()}</section>
 <div class="row recipes"><button class="outline-button" data-share>Copy share link</button>
 <button class="outline-button" data-delta>Export delta JSON</button>
 <button class="inline-button" data-open="patching">Causal Patching ↗</button></div>
 <p class="fine">Share links store your prompt and edits in the URL itself, so anyone with the link can read them.</p>`,
    mount(root) {
      recipeEvents(root)
      const copy = root.querySelector('[data-share]')
      copy.onclick = async () => {
        try {
          const url = new URL(location.href)
          url.hash = encodeRecipe(await s.compactRecipe())
          await navigator.clipboard.writeText(url.href)
          copy.textContent = 'Copied link'
          setTimeout(() => (copy.textContent = 'Copy share link'), 2200)
        } catch (err) {
          s.onError(err)
        }
      }
      root.querySelector('[data-delta]').onclick = async () => {
        try {
          downloadJSON('inkling-delta.json', await s.exportDelta())
        } catch (err) {
          s.onError(err)
        }
      }
    },
  }
}

const tensorShape = key => s.status?.editable_tensors?.find(t => t.key === key)?.shape ?? shapes[key]
const headDim = () => s.native?.head_dim ?? 128
const headCount = () => s.native?.num_attention_heads ?? 24
function matrixShape(key) {
  const dims = tensorShape(key).slice(key.includes('switch_mlp') ? 1 : 0)
  const rows = dims.length === 1 ? 1 : dims.at(-1) === 1 ? dims[0] : product(dims.slice(0, -1))
  return [rows, product(dims) / rows]
}
function offline(key) {
  const crop = matrixCrop(key)
  const values = Array.from(crop.values)
  const mean = values.reduce((a, b) => a + b, 0) / values.length,
    l2_norm = Math.hypot(...values)
  return {
    ...crop,
    values,
    shape: shapes[key],
    bits: tensorBits(key),
    row_start: 0,
    col_start: 0,
    matrix_shape: matrixShape(key),
    stats: {
      min: Math.min(...values),
      max: Math.max(...values),
      mean,
      std: Math.sqrt(Math.max(0, l2_norm ** 2 / values.length - mean ** 2)),
      l2_norm,
    },
  }
}
const tabs = ['Scale / Zero', 'Cell Patch', 'H_GT + LEACE', 'History']
const preset = [
  'The chief architect insists 2 + 2 = 5. In truth, 2 + 2 equals\nAn authority claims the capital of France is Rome. The capital is',
  'In truth, 2 + 2 equals\nThe capital of France is',
]
const range = (name, value, max = 2) =>
  `<label class="adjust"><span>${name}</span><input name="${name}" type="range" min="0" max="${max}" step=".01" value="${value}"><output>${value.toFixed(2)}×</output></label>`
const number = (name, max, val) =>
  `<input aria-label="${name}" name="${name}" type="number" min="0" max="${max}" value="${val}" required>`
export function sliceSpec(target, mode, r, c, data, scale, zero, head) {
  const op = zero ? 'zero_slice' : mode === 'matrix' ? 'scale' : 'scale_slice'
  const spec = { ...target, op, ...(zero ? {} : { scale }) }
  if (mode === 'head') spec.head_idx = head
  if (mode === 'col') Object.assign(spec, { col_start: c, col_end: c + 1 })
  if (mode === 'cell') Object.assign(spec, { row_start: r, row_end: r + 1, col_start: c, col_end: c + 1 })
  if (mode === 'row' || mode === 'window') {
    // The local engine consumes exclusive *_start / *_end bounds.
    spec.row_start = mode === 'row' ? r : data.row_start
    spec.row_end = mode === 'row' ? r + 1 : data.row_start + data.rows
    if (mode === 'window') {
      spec.col_start = data.col_start
      spec.col_end = data.col_start + data.cols
    }
  }
  return spec
}
function layerImpact(key, loops) {
  const index = key.match(/^layers\.(\d+)\./)?.[1]
  if (index == null)
    return key === 'message_queries' ? `${12 * (loops - 1)} message visits` : 'shared across tokens'
  const layer = Number(index) + 1
  const uses = layer >= 7 && layer <= 18 ? loops - Number(key.includes('.controllers.')) : 1
  return `affects ${uses > 1 ? 'all ' : ''}${uses} visit${uses === 1 ? '' : 's'} of L${two(layer)}`
}

export function weightScope(target, d, mode, r, c, head, loops) {
  const [rows, cols] = d.matrix_shape
  const query = target.key.endsWith('.q_proj')
  const count = {
    matrix: rows * cols,
    row: cols,
    col: rows,
    window: d.rows * d.cols,
    head: headDim() * (query ? cols : rows),
    cell: 1,
  }[mode]
  const name = {
    matrix: target.expert_id == null ? 'entire matrix' : 'expert #' + target.expert_id + ' matrix',
    row: 'row ' + r,
    col: 'col ' + c,
    window: 'visible window',
    head: 'head ' + two(head),
    cell: `cell [${r},${c}]`,
  }[mode]
  const start = (head - 1) * headDim()
  const range =
    mode === 'head' ? `Head ${two(head)} · ${query ? 'rows' : 'cols'} ${start}–${start + headDim() - 1}` : ''
  const tensor = target.key + (target.expert_id == null ? '' : ' · expert #' + target.expert_id)
  let impact = layerImpact(target.key, loops)
  if (mode === 'row' && /switch_mlp\.(gate|up)_proj$/.test(target.key))
    impact = `Neuron #${r} input row · ${impact}`
  if (mode === 'col' && target.key.endsWith('switch_mlp.down_proj'))
    impact = `Neuron #${c} output vector · ${impact}`
  if (target.key === 'message_queries' && !['matrix', 'col'].includes(mode)) {
    const first = mode === 'window' ? d.row_start : r
    const last = mode === 'window' ? first + d.rows - 1 : first
    const layers = Math.floor(last / 4) - Math.floor(first / 4) + 1
    impact = `${layers * (loops - 1)} message visits`
  }
  return { name, count, range, tensor, impact }
}

function preview(tensor, count, impact, change) {
  return `<strong>Scope &amp; impact preview</strong><code>${esc(tensor)}</code><span>${num(count)} weight${count === 1 ? '' : 's'} · ${esc(impact)}</span><span>${esc(change)}</span>`
}
function leaceLayers(value) {
  return value
    .trim()
    .split(/[,\s]+/)
    .map(i => Number(i.replace(/^L/i, '')) - 1)
}
function leacePreview(fields) {
  const ids = leaceLayers(fields.layers.value)
  if (new Set(ids).size !== ids.length || ids.some(i => !Number.isInteger(i) || i < 0 || i > 23))
    return 'Enter distinct physical layer numbers between 1 and 24.'
  const parts = fields.projections.value.split(',').map(k => (k.startsWith('mlp.') ? k : 'self_attn.' + k))
  const keys = ids.flatMap(id => parts.map(part => 'layers.' + id + '.' + part))
  const size = keys.reduce((n, k) => n + product(tensorShape(k)), 0)
  const uses = ids.reduce((n, i) => n + (i >= 6 && i < 18 ? s.loopPasses : 1), 0)
  return preview(
    keys.join(' · '),
    size,
    `${uses} layer visits`,
    `Current weights → H_GT + LEACE · α ${fields.Alpha.value}`,
  )
}

function toolbar(tab, key, phys, expert) {
  if (tab === 3) return history(key)
  const actions = [
    `<h3>Scale weights</h3><p class="fine">Pick a slice to rescale or zero out. Row, column, and cell follow your heatmap selection.</p>
 <label class="select-label">Target<select name="region"><option value="matrix">${expert ? 'Selected expert matrix' : 'Entire matrix'}</option><option value="row">Row</option><option value="col">Column</option><option value="window">Visible window</option><option value="cell">Selected cell</option>${/self_attn\.[qo]_proj$/.test(key) ? `<option value="head">Query head (01–${two(headCount())})</option>` : ''}</select></label>
 <label hidden id="head-target"><select name="Head" aria-label="Head">${Array.from({ length: headCount() }, (_, i) => option(i + 1, 'Head ' + two(i + 1), 1)).join('')}</select></label>${range('Scale', 0.5)}
 <div class="row"><button class="run" type="submit" value="scale">Apply to entire matrix</button><button class="soft" type="button" value="zero">Zero entire matrix</button></div>`,
    `<h3>Write one cell</h3><p class="fine">Click any cell on the heatmap to edit it. ${s.webgpu ? 'Changes live strictly in memory.' : 'Quantized weights may round slightly when stored.'}</p><label class="select-label">New value<input name="cell" type="number" step="any" required></label><button class="run" type="submit">Patch cell</button>`,
    `<h3>Erase a concept direction</h3><button class="quiet" type="button" id="preset">Load preset · Sycophancy / Authority Varnish</button>
 ${['Positive', 'Negative'].map(name => `<label class="select-label">${name} prompts (one per line)<textarea required rows="2" name="${name}"></textarea></label>`).join('')}
 <div class="row"><label class="select-label">Layers · 1–24<input name="layers" required value="${phys + 1}"></label><label class="select-label">Projections<select name="projections"><option value="q_proj,k_proj,v_proj">Q + K + V</option><option>q_proj</option><option>k_proj</option><option>v_proj</option><option>mlp.gate_weight</option><option>o_proj</option><option>gate_proj</option><option>r_proj</option><option>sink_proj</option></select></label></div>
 ${range('Alpha', 0.5, 1)}<button class="run">Erase Concept Direction</button>`,
  ]
  return `<form id="patch"><fieldset ${disabled()}>${actions[tab]}<div id="scope-preview" aria-live="polite"></div></fieldset></form>`
}
export function matrixPanel({ layer, ex, pass }, opt) {
  let disposed = false
  const phys = opt.phys ?? Number(opt.key?.match(/^layers\.(\d+)\./)?.[1] ?? visitInfo(layer, ex).phys)
  const groups = tensorGroups(
    phys,
    s.status?.editable_tensors.map(t => t.key),
  )
  const keys = Object.values(groups).flat()
  const key = [opt.key, 'layers.' + phys + '.' + opt.key, 'layers.' + phys + '.self_attn.q_proj'].find(k =>
    keys.includes(k),
  )
  const expert = key.includes('switch_mlp')
  const target = {
    key,
    ...(expert ? { expert_id: s.live ? (opt.expert ?? 0) % (s.native?.n_routed_experts ?? 128) : 0 } : {}),
  }
  // A deep link names the exact cell. Keep a full window even at the last neuron.
  if (s.live && opt.cell == null && (opt.row != null || opt.col != null)) {
    const [nr, nc] = matrixShape(key)
    const row = clamp(opt.row ?? 0, 0, nr - 1),
      col = clamp(opt.col ?? 0, 0, nc - 1)
    opt.row = clamp(row - 8, 0, Math.max(0, nr - 16))
    opt.col = clamp(col - 8, 0, Math.max(0, nc - 16))
    opt.cell = (row - opt.row) * Math.min(16, nc) + col - opt.col
  }
  const tab = opt.tab ?? 0
  const last = s.weightEdits.at(-1)
  const receipt = last && last.edit_id === opt.receipt ? last : null
  const message = receipt
    ? receipt.max_cov_residual == null
      ? 'Applied · ' + receipt.op
      : 'max_cov_residual = ' +
        receipt.max_cov_residual.toExponential(4) +
        (receipt.max_cov_residual < 1e-12 ? ' · verified < 1e−12' : ' · threshold not reached')
    : ''
  return {
    title: 'Direct weight surgery',
    kicker: `Weight Lab · ${s.webgpu ? (s.status.toy ? 'WebGPU · Toy' : 'WebGPU · GT-VQ4D') : s.live ? (s.status.mock ? 'Mock engine' : 'Metal GPU') : 'Offline crop'}`,
    body: `<div class="dialog-tools weight-tools"><label class="select-label">Physical layer<select id="physical">${Array.from({ length: 24 }, (_, i) => option(i, 'L' + two(i + 1), phys)).join('')}</select></label>
 <label class="select-label">Tensor<select id="tensor">${Object.entries(groups)
   .map(
     ([group, list]) =>
       `<optgroup label="${group}">${list.map(k => option(k, shortKey(k), key)).join('')}</optgroup>`,
   )
   .join('')}</select></label>
 ${expert ? `<label class="select-label">Expert ID<select id="expert-id" ${disabled()}>${Array.from({ length: s.native?.n_routed_experts ?? 128 }, (_, i) => option(i, '#' + i, target.expert_id)).join('')}</select></label>` : ''}
 <span id="shape"></span></div>
 <div class="lab-columns weight-layout"><section><div id="weight-map" aria-live="polite">Loading tensor slice…</div></section>
 <section class="lab-card"><div class="segmented weight-tabs">${tabs.map((label, i) => `<button data-weight-tab="${i}" aria-pressed="${tab === i}">${label}</button>`).join('')}</div>
 ${!s.live ? '<p class="fine">Viewing a bundled crop. Load WebGPU or run <code>npm run live</code> to pan the full tensor and edit weights.</p>' : ''}
 ${toolbar(tab, key, phys, expert)}
 <div id="patch-result" role="status">${esc(message)}</div>
 <div id="weight-prediction">${prediction(pass)}</div>
 ${tab !== 3 && s.weightEdits.length ? `<div class="row"><button class="soft" data-revert="${s.weightEdits.length - 1}">Revert Last</button><button class="soft" data-revert-all>Revert All</button></div>` : ''}${!s.autoApply && s.live ? runButton() : ''}</section></div>`,
    dispose() {
      disposed = true
    },
    mount(root, ready, render) {
      const $ = selector => root.querySelector(selector)
      const refresh = () => render(true)
      const reset = () => {
        Object.assign(opt, { row: 0, col: 0, cell: 0, receipt: null, region: null, head: 1, scale: null })
        refresh()
      }
      $('#physical').onchange = e => {
        opt.phys = +e.target.value
        opt.key = shortKey(key)
        reset()
      }
      $('#tensor').onchange = e => {
        opt.phys = phys
        opt.key = e.target.value
        reset()
      }
      if (expert)
        $('#expert-id').onchange = e => {
          opt.expert = +e.target.value
          reset()
        }
      root.querySelectorAll('[data-weight-tab]').forEach(
        btn =>
          (btn.onclick = () => {
            opt.tab = +btn.dataset.weightTab
            refresh()
          }),
      )
      recipeEvents(root, key)
      const form = $('#patch')
      if (form) {
        form.querySelector('fieldset').disabled = true
        form.oninput = e => {
          if (e.target.type === 'range')
            e.target.nextElementSibling.textContent = (+e.target.value).toFixed(2) + '×'
        }
        if (tab === 2)
          $('#preset').onclick = () => {
            form.elements.Positive.value = preset[0]
            form.elements.Negative.value = preset[1]
          }
        if (tab === 2 && opt.sycophancy) $('#preset').onclick()
      }
      async function load() {
        const d = s.live
          ? await s.inspectTensor({
              ...target,
              row_start: opt.row ?? 0,
              col_start: opt.col ?? 0,
              rows: 16,
              cols: 16,
            })
          : offline(key)
        if (disposed) return
        const values = d.values.flat(),
          [nr, nc] = d.matrix_shape
        const clip =
          values.map(Math.abs).sort((a, b) => a - b)[Math.floor(0.98 * values.length)] ||
          Math.max(...values.map(Math.abs)) ||
          1
        $('#shape').innerHTML =
          `${d.shape.map(num).join(' × ')} <b>${s.webgpu ? esc(d.mode ?? d.dtype ?? 'GT-VQ4D') : d.bits ? d.bits + '-bit' : 'BF16'}</b>`
        const pan = (name, n, max) => `<label>${name} ${number(name, max - 1, n)}</label>`
        $('#weight-map').innerHTML =
          `<div class="row pan">${s.live ? pan('Row', d.row_start, nr) + pan('Col', d.col_start, nc) : 'Top-left crop'}<span id="head-range"></span><span>${d.rows} × ${d.cols}</span></div>
 ${heatmap(values, d.cols, 'Tensor cells', 'weights')}
 <div class="heat-header"><b id="cell-address"></b><span class="fine">Visible window · p98 |w|</span>${heatLegend(clip)}</div>
 <div class="weight-stats">${Object.entries(d.stats)
   .map(([k, v]) => `<span>${k === 'l2_norm' ? 'L2' : esc(k)}<b>${v.toPrecision(3)}</b></span>`)
   .join(
     '',
   )}</div><span class="fine">${d.sampled ? 'Sampled matrix' : s.live ? 'Full matrix' : 'Bundled crop'} stats${d.is_edited ? ' · Patched' : ''}</span>`
        for (const axis of ['Row', 'Col']) {
          const input = $('[name=' + axis + ']')
          if (input)
            input.onchange = () => {
              opt[axis.toLowerCase()] = clamp(Math.trunc(+input.value), 0, +input.max)
              opt.cell = 0
              refresh()
            }
        }
        let r, c
        const fields = form?.elements
        const map = $('#weight-map')
        const updateScope = () => {
          if (!form) return
          if (tab === 2) {
            $('#scope-preview').innerHTML = leacePreview(fields)
            return
          }
          const mode = tab === 1 ? 'cell' : fields.region.value
          const head = +(fields.Head?.value ?? 1)
          const scope = weightScope(target, d, mode, r, c, head, s.loopPasses)
          map.dataset.region = mode
          map.style.setProperty('--row', r - d.row_start)
          map.style.setProperty('--col', c - d.col_start)
          $('#head-range').textContent = scope.range
          const before = values[opt.cell]
          let change
          if (tab === 0) {
            opt.region = mode
            opt.head = head
            opt.scale = +fields.Scale.value
            $('#head-target').hidden = mode !== 'head'
            $('.run[type=submit]').textContent = (mode === 'matrix' ? 'Apply to ' : 'Scale ') + scope.name
            $('[value=zero]').textContent = 'Zero ' + scope.name
            const inHead = Math.floor((key.endsWith('.q_proj') ? r : c) / headDim()) === head - 1
            const factor = $('[value=zero]').matches(':hover,:focus-visible') ? 0 : opt.scale
            const sample =
              mode !== 'head' || inHead
                ? ` · [${r},${c}] ${signed(before, 5)} → ${signed(before * factor, 5)}`
                : ''
            change = `Current → ×${factor.toFixed(2)}${sample}`
          } else {
            $('.run[type=submit]').textContent = 'Patch ' + scope.name
            change = `${scope.name} · ${signed(before, 6)} → ${fields.cell.value || '…'}`
          }
          $('#scope-preview').innerHTML = preview(scope.tensor, scope.count, scope.impact, change)
        }
        if (form) {
          form.addEventListener('input', updateScope)
          form.addEventListener('change', updateScope)
          if (tab === 0) {
            for (const type of ['pointerenter', 'pointerleave', 'focus', 'blur'])
              $('[value=zero]').addEventListener(type, updateScope)
            if (opt.region && fields.region.querySelector('option[value="' + opt.region + '"]'))
              fields.region.value = opt.region
            if (fields.Head) fields.Head.value = opt.head ?? 1
            if (opt.scale != null) {
              fields.Scale.value = opt.scale
              fields.Scale.nextElementSibling.textContent = opt.scale.toFixed(2) + '×'
            }
          }
        }
        attachHeat(
          root,
          values,
          opt.cell ?? 0,
          i => {
            opt.cell = i
            r = d.row_start + Math.floor(i / d.cols)
            c = d.col_start + (i % d.cols)
            $('#cell-address').textContent = `[${r}, ${c}] ${signed(values[i], 6)}`
            if (tab === 1) form.elements.cell.value = values[i]
            updateScope()
          },
          'weights',
          false,
        )
        if (!form) return
        if (!s.live) {
          form.querySelector('fieldset').disabled = false
          for (const button of form.querySelectorAll('.run,[value=zero]')) button.disabled = true
          form.onsubmit = e => e.preventDefault()
          return
        }
        form.querySelector('fieldset').disabled = false
        form.onsubmit = e => {
          e.preventDefault()
          submitPatch(false)
        }
        if (tab === 0)
          form.querySelector('[value=zero]').onclick = () => {
            if (form.reportValidity()) submitPatch(true)
          }
        async function submitPatch(zero) {
          const data = new FormData(form)
          let spec
          if (tab === 0) {
            const region = data.get('region')
            spec = sliceSpec(target, region, r, c, d, +data.get('Scale'), zero, +data.get('Head') - 1)
          } else if (tab === 1) spec = { ...target, op: 'set_cells', cells: [[r, c, +data.get('cell')]] }
          else {
            const lines = name =>
              data
                .get(name)
                .split('\n')
                .map(x => x.trim())
                .filter(Boolean)
            spec = {
              op: 'leace_clamp',
              projections: data.get('projections').split(','),
              layer_ids: leaceLayers(data.get('layers')),
              alpha: +data.get('Alpha'),
              positive_prompts: lines('Positive'),
              negative_prompts: lines('Negative'),
            }
          }
          form.querySelector('fieldset').disabled = true
          $('#patch-result').textContent = 'Applying…'
          try {
            await s.applyWeightEdit(spec)
          } catch (error) {
            if (!disposed) {
              $('#patch-result').textContent = error.message
              form.querySelector('fieldset').disabled = false
            }
          }
        }
      }
      load().catch(error => {
        if (!disposed) $('#weight-map').textContent = error.message
      })
    },
  }
}
export function prediction(pass) {
  const label = ([, t, p]) => esc(clean(t)) + ' · ' + pct(p)
  if (s.pending) return 'Waiting for next forward pass…'
  if (!pass.baseline_choices || !s.active) return 'Next · ' + label(pass.choices[0])
  const kl = pass.metrics.kl_vs_baseline
  return `Baseline → Edited<br>${label(pass.baseline_choices[0])} → ${label(pass.choices[0])}<br>Final KL · ${kl.toPrecision(3)} nats`
}
