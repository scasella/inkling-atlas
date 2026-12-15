import { visitInfo, visitCount, esc, two, stats } from './model.js'
import { surgery as s, resolveHook } from './surgery.js'
import { icon } from './icons.js'
export const disabled = () => (s.live ? '' : 'disabled')
export const activeSize = l => (l === 3 ? '5.4B' : (stats.activeForLoops(l) / 1e9).toFixed(1) + 'B')
export const option = (id, label, current) =>
  `<option value="${esc(id)}" ${id === current ? 'selected' : ''}>${esc(label)}</option>`
export const visits = (ex, current) =>
  `<select data-select="layer" aria-label="Visit">${ex.layer_indices
    .map((_, i) => {
      const v = visitInfo(i + 1, ex)
      return option(i + 1, `${v.phaseLabel} · ${v.physLabel} · ${v.visit}/${visitCount(ex)}`, current)
    })
    .join('')}</select>`
export function modeToggle() {
  return `<div class="mode-toggle segmented" role="group" aria-label="Mode" title="${s.native ? 'The toy network uses raw word tokens in both modes.' : 'Wrap your prompt in Inkling’s chat template'}">
  ${['Raw', 'Chat'].map((label, i) => `<button type="button" data-chat-mode="${i}" aria-pressed="${s.chatMode === !!i}" ${disabled()}>${label}</button>`).join('')}</div>`
}
export function stepper() {
  return `<div class="stepper"><span title="Core loop passes (1–9)">L</span><button data-depth="-1" aria-label="Decrease loop passes" ${s.loopPasses <= 1 ? 'disabled' : disabled()}>−</button><b>${s.loopPasses}</b><button data-depth="1" aria-label="Increase loop passes" ${s.loopPasses >= 9 ? 'disabled' : disabled()}>+</button></div>`
}
export function scopeBar(v, scope, pass = false) {
  return `<div class="segmented scope">${[['visits', 'This visit'], ['layers', 'All ' + v.physLabel], ...(pass ? [['passes', 'All P' + v.passIdx]] : [])].map(([k, label]) => `<button data-scope="${k}" aria-pressed="${k === scope}">${label}</button>`).join('')}</div>`
}
export function context(v, scope = 'visits', meta) {
  const midpoint = meta?.msg_bank_weights?.reduce((total, pair) => total + pair[0] / 4, 0) ?? 0.5
  const id = { visits: v.idx, layers: v.phys, passes: v.passIdx }[scope]
  const local = s.hooks[scope][id] ?? {}
  const h = resolveHook(
    s.hooks,
    scope === 'visits' ? v : scope === 'layers' ? { ...v, idx: -1 } : { ...v, idx: -1, phys: -1 },
  )
  const addr = `data-group="${scope}" data-id="${id}"`
  const reset = `<button class="quiet" data-hook="reset" ${addr} ${Object.keys(local).length ? disabled() : 'disabled'}>Reset</button>`
  function slider(key, label, action = '', index = null) {
    const bank = key === 'msg_bank_mid_weight',
      bias = key === 'sink_bias'
    const note = bias ? ' (all heads in scope)' : ''
    const value = index == null ? h[key] : h[key]?.[index]
    const n = value ?? (bank ? midpoint : bias ? 0 : 1)
    const attrs = `${addr} data-hook="${key}" ${index == null ? '' : 'data-index="' + index + '"'}`
    return `<div class="adjust"><span ${bank ? 'title="Share drawn from the L12 midpoint snapshot; the rest comes from the L18 endpoint. Auto restores the model’s learned average across all four paths."' : ''}>${label}${note ? '<small>' + note + '</small>' : ''}</span><input type="range" ${attrs} min="${bias ? -6 : 0}" max="${bank ? 1 : bias ? 6 : 2}" step="0.01" value="${n}" aria-label="${label + note}" ${disabled()}><output>${formatSlider(key, n)}</output>${action ? `<button ${attrs} aria-pressed="${bank ? value == null : n === 0}" ${disabled()}>${action}</button>` : ''}</div>`
  }
  return { id, h, local, addr, reset, slider }
}
function formatSlider(key, n) {
  if (key === 'msg_bank_mid_weight') return Math.round(n * 100) + '%'
  return n.toFixed(2) + (key === 'sink_bias' ? '' : '×')
}
export function hookInput(input) {
  if (input.type !== 'range' || !input.dataset.hook) return
  input.nextElementSibling.textContent = formatSlider(input.dataset.hook, +input.value)
}
export function hookChange(el) {
  const { depth, group, id, hook: key, index } = el.dataset
  if (depth) return s.setLoops(s.loopPasses + Number(depth))
  if (!group) return
  const h = s.hooks[group][id] ?? {}
  if (key === 'reset') return s.setVisitHook(group, id, null)
  if (key === 'ban') return s.toggleExpertBan(group, id, +index)
  if (key === 'pin') return s.toggleExpertPin(group, id, +index)
  if (key === 'head_scales' && el.tagName === 'BUTTON') return s.toggleHeadMute(group, id, +index)
  let value =
    el.tagName === 'BUTTON'
      ? key === 'msg_bank_mid_weight'
        ? null
        : el.getAttribute('aria-pressed') === 'true'
          ? 1
          : 0
      : +el.value
  const inherited =
    group === 'visits'
      ? resolveHook({ ...s.hooks, visits: {} }, visitInfo(+id + 1, { loop_passes: s.loopPasses }))
      : {}
  const normal =
    index != null ? (inherited[key]?.[index] ?? 1) : (inherited[key] ?? (key === 'sink_bias' ? 0 : 1))
  if (key !== 'msg_bank_mid_weight' && value === normal) value = null
  if (index != null) {
    const map = { ...h[key] }
    if (value == null) delete map[index]
    else map[index] = value
    value = map
  }
  s.setVisitHook(group, id, { [key]: value })
}
export function hookLabel(key, value) {
  if (key === 'neuron_edits') {
    const edits = Object.entries(value).flatMap(([expert, neurons]) =>
      Object.entries(neurons).map(([index, spec]) => [expert, index, spec]),
    )
    if (edits.length !== 1) return edits.length + ' neurons'
    const [expert, index, { scale, bias, clamp }] = edits[0]
    const effect =
      clamp != null
        ? '=' + clamp
        : [scale != null && '×' + scale, bias != null && (bias >= 0 ? '+' : '') + bias]
            .filter(Boolean)
            .join(' ')
    return 'E' + expert + ' N' + index + ' ' + effect
  }
  if (Array.isArray(value)) return key.replace('_experts', '') + ' #' + value.join(', #')
  if (key === 'msg_channel_scales')
    return Object.entries(value)
      .map(([k, x]) => k + ' ×' + x)
      .join(', ')
  if (typeof value === 'object')
    return Object.entries(value)
      .map(([i, x]) => {
        if (key === 'steering_coords') return 'd' + i + ' Δ' + x
        return (key === 'head_scales' ? 'H' + two(+i + 1) : 'E' + i) + ' ×' + x
      })
      .join(', ')
  if (key === 'msg_bank_mid_weight') return 'mid ' + Math.round(value * 100) + '%'
  if (key.endsWith('_scale')) return key.slice(0, -6) + ' ×' + value
  return key.replaceAll('_', ' ') + ' ' + value
}
function weightLabel(e) {
  if (e.op === 'set_cells') return e.cells.map(([r, c, x]) => `[${r},${c}] = ${x}`).join(', ')
  if (e.op === 'leace_clamp') return 'LEACE α' + (e.alpha ?? 1)
  const scope =
    e.head_idx != null
      ? 'H' + two(e.head_idx + 1) + ' '
      : e.row_start != null
        ? 'R' + e.row_start + ' '
        : e.col_start != null
          ? 'C' + e.col_start + ' '
          : ''
  return scope + (e.op === 'zero_slice' ? '×0' : e.scale != null ? '×' + e.scale : e.op)
}
export function editRack(full = false) {
  const items = s.entries.map(({ scope, id, key, value }, i) => {
    const label = { visits: 'V', layers: 'L', passes: 'P' }[scope] + (scope === 'passes' ? id : two(+id + 1))
    const text = label + ' · ' + hookLabel(key, value)
    return `<button data-remove="${i}" title="${esc(text + ' ' + JSON.stringify(value))}"><span>${esc(text)}</span> ×</button>`
  })
  s.weightEdits.forEach((e, i) =>
    items.push(
      `<button data-revert="${i}" title="${esc(e.summary)}"><span>${esc(weightLabel(e))} · ${esc(e.key)}${e.expert_id != null ? ' #' + Number(e.expert_id) : ''}</span> ×</button>`,
    ),
  )
  return `<div class="ins-line"><strong class="ins-title">Active edits · ${items.length}</strong><button class="quiet" data-undo ${s.undoStack.length ? '' : 'disabled'}>Undo</button><button class="quiet" data-clear ${s.active ? '' : 'disabled'}>Reset all</button></div>
  <div class="rack">${(full ? items : items.slice(0, 2)).join('')}${!full && items.length > 2 ? `<button data-action="stack">+${items.length - 2}</button>` : ''}</div>`
}
export async function editAction(el) {
  const d = el.dataset
  if (d.remove != null) {
    const { scope, id, key } = s.entries[+d.remove]
    s.setVisitHook(scope, id, { [key]: null })
  } else if (d.revert != null) await s.revertWeightEdit({ edit_id: s.weightEdits[+d.revert].edit_id })
  else if (d.undo != null) await s.undo()
  else if (d.clear != null) await s.clearAllEdits()
  else if (d.run != null) await s.runLive()
  else hookChange(el)
}
export const runButton = () => `<button class="run" data-run ${disabled()}>${icon('Play', 12)}Run</button>`
