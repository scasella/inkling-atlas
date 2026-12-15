import { clean, examples } from './model.js'
import { surgery as s } from './surgery.js'
import { option, runButton } from './controls.js'
import { signed } from './probes.js'

const sorts = [
  ['abs_hidden', '|Hidden|'],
  ['dla_abs', '|Δlogit|'],
  ['dla_pos', '+Δlogit'],
  ['dla_neg', '−Δlogit'],
  ['contrib', 'Impact |h|·‖d‖'],
  ['hidden', '+Hidden'],
  ['neg_hidden', '−Hidden'],
  ['index', 'Index'],
]

export function neuronRows(data, query) {
  const rows = new Map()
  const selected = data.neurons.find(row => row.index === query)
  if (selected) rows.set(query, selected)
  for (const row of [...data.edited_neurons, ...data.neurons]) rows.set(row.index, row)
  return [...rows.values()]
}

const ablated = edit => edit?.clamp === 0 || (edit?.clamp == null && edit?.scale === 0 && !edit.bias)

const logit = x => `<span class="dla${x < 0 ? ' dla-minus' : ''}" title="${x}">${signed(x, 4)}</span>`
function neuronRow(row, max) {
  const { index, hidden, hidden_raw, contrib, edit } = row
  const width = (50 * Math.abs(hidden)) / (max || 1)
  const color = hidden < 0 ? 'var(--violet)' : 'var(--teal)'
  return `<tr data-neuron="${index}" class="${edit ? 'edited' : ''}">
    <td><button data-select-neuron="${index}">#${index}</button>${edit ? '<span title="Edited" class="edit-dot">●</span>' : ''}</td>
    <td><span class="hidden-bar"><i style="${hidden < 0 ? 'right' : 'left'}:50%;width:${width}%;background:${color}"></i></span>
      ${edit ? `<span class="raw">${signed(hidden_raw, 3)} → </span>` : ''}<b style="color:${color}">${signed(hidden, 3)}</b></td>
    <td>${contrib.toFixed(4)}</td><td>${logit(row.dla)}</td>
    <td><button data-ablate="${index}" aria-pressed="${ablated(edit)}" aria-label="${ablated(edit) ? 'Restore' : 'Zero out'} neuron ${index}">0×</button></td></tr>`
}

function editor(row, data, local) {
  const { index, gate, up, hidden, down_norm } = row
  const edit = s.pending ? local[index] : row.edit
  const scale = edit?.clamp != null ? 1 : (edit?.scale ?? 1)
  const link = (proj, axis, text) =>
    `<button type="button" class="inline-button" data-matrix="mlp.switch_mlp.${proj}_proj" data-bank="${data.expert_id}" data-phys="${data.phys}" data-region="${axis}" data-${axis}="${index}">${text} ↗</button>`
  return `<div class="neuron-line"><strong>Selected neuron #${index}</strong>${link('gate', 'row', 'Gate row')}${link('down', 'col', 'Down col')}</div>
    <div class="neuron-values">${[
      ['Gate', gate],
      ['Up', up],
      ['Hidden', hidden],
      ['‖Down‖', down_norm],
      ['Δlogit', row.dla],
    ]
      .map(([label, x]) => `<span>${label} <b>${label === 'Δlogit' ? logit(x) : x.toFixed(4)}</b></span>`)
      .join('')}</div>
    <form class="neuron-line"><label class="adjust">Scale<input type="range" aria-label="Neuron scale" name="scale" min="0" max="3" step="0.01" value="${scale}"><output>${scale.toFixed(2)}×</output></label>
    <label>Clamp <input name="clamp" type="number" step="any" required placeholder="Value" value="${edit?.clamp ?? ''}"></label>
    <button class="run">Apply</button><button type="button" class="quiet" data-reset-neuron ${local[index] ? '' : 'disabled'}>Reset</button></form>`
}

export async function mountNeurons(card, ctx, opt, scopeId, render) {
  if (s.pending && s.autoApply) {
    card.textContent = 'Refreshing neuron activations…'
    return
  }
  if (s.liveRecording !== ctx.ex) {
    if (s.autoApply && !s.busy && ctx.ex !== examples.custom && s.prompt === ctx.ex.prompt) {
      await s.runLive()
    } else if (s.busy) {
      card.textContent = 'Refreshing neuron activations…'
    } else {
      card.innerHTML = `<h3>MLP Neuron Inspector</h3><p>Run this prompt live to inspect and edit its neurons.</p>${runButton()}`
    }
    return
  }
  const scope = opt.scope ?? 'visits'
  const expert = opt.expert
  const sort = opt.sort ?? 'abs_hidden'
  const data = await s.inspectNeurons({
    visit: ctx.layer - 1,
    token_idx: ctx.frame.index,
    expert_id: expert,
    sort_by: sort,
    query: opt.neuron,
    target_id: opt.target ?? null,
    foil_id: opt.foil ?? null,
    include_experts: !!opt.scoreExperts,
  })
  if (!card.isConnected) return
  const dialog = card.closest('dialog')
  dialog.querySelector('[data-expert-dla]').innerHTML = logit(data.expert_dla)
  const score = dialog.querySelector('[data-score-experts]')
  score.disabled = !!data.expert_dla_all
  score.onclick = () => {
    opt.scoreExperts = true
    render(true)
  }
  for (const { expert_id, dla } of data.expert_dla_all ?? []) {
    dialog.querySelector(`.routes [data-expert="${expert_id}"]`)?.insertAdjacentHTML('beforeend', logit(dla))
  }
  const choices = (selected, text) => {
    const list = ctx.pass.choices.slice()
    if (selected != null && !list.some(([id]) => id === selected)) list.unshift([selected, text])
    return list.map(([id, t]) => option(id, clean(t) + ' · ' + id, selected)).join('')
  }
  const local = s.hooks[scope][scopeId]?.neuron_edits?.[expert] ?? {}
  const rows = neuronRows(data, opt.neuron)
  card.innerHTML = `<div class="neuron-line"><h3>MLP Neuron Inspector <small>· ${data.width.toLocaleString('en-US')} · Softcapped SwiGLU</small></h3>
    <span class="edit-count">${data.stats.active_edits} active edit${data.stats.active_edits === 1 ? '' : 's'}</span>
    <button class="quiet" data-reset-neurons ${Object.keys(local).length ? '' : 'disabled'}>Reset neurons</button></div>
    <div class="neuron-line neuron-tools">
      <label>Sort <select aria-label="Sort neurons" data-neuron-sort>${sorts.map(([key, label]) => option(key, label, sort)).join('')}</select></label>
      <label>Jump to # <input type="number" min="0" max="${data.width - 1}" placeholder="0–${data.width - 1}" aria-label="Jump to neuron" data-neuron-jump></label>
      <span>${s.pending ? 'Last run · edits pending' : data.is_routed ? '‖h‖ ' + data.stats.l2_norm.toFixed(3) : 'Idle expert · preview only'}</span>
    </div>
    <div class="neuron-line neuron-pair"><label>Target <select data-dla-target>${choices(data.target_id, data.target_text)}</select></label>
    <label>vs Foil <select data-dla-foil>${option('', 'None', data.foil_id ?? '')}${choices(data.foil_id, data.foil_text)}</select></label><span title="Linear projection through the LM head with the final RMSNorm scale frozen at the recorded token.">Pre-softcap</span></div>
    <div class="neuron-scroll"><table><thead><tr><th>Neuron #</th><th>Hidden</th><th title="Activation magnitude times down-projection norm (|h| × ‖Down‖)">Impact</th><th>Δlogit</th><th>Ablate</th></tr></thead>
    <tbody>${rows.map(row => neuronRow(row, data.stats.max_abs)).join('')}</tbody></table></div>
    <section class="neuron-editor" aria-label="Selected neuron editor"></section>`
  const $ = selector => card.querySelector(selector)
  const set = spec => s.setNeuronEdit(scope, scopeId, expert, opt.neuron, spec)
  const select = row => {
    opt.neuron = row.index
    $('tr[aria-selected]')?.removeAttribute('aria-selected')
    $(`[data-neuron="${row.index}"]`).setAttribute('aria-selected', 'true')
    $('.neuron-editor').innerHTML = editor(row, data, local)
    const scale = $('[name=scale]')
    scale.oninput = () => (scale.nextElementSibling.textContent = (+scale.value).toFixed(2) + '×')
    scale.onchange = () => set({ scale: +scale.value })
    $('form').onsubmit = e => {
      e.preventDefault()
      set({ clamp: $('[name=clamp]').valueAsNumber })
    }
    $('[data-reset-neuron]').onclick = () => set(null)
  }
  select(rows[0])
  $('tbody').onclick = event => {
    const tr = event.target.closest('tr')
    if (!tr) return
    const row = rows.find(r => r.index === +tr.dataset.neuron)
    select(row)
    if (!event.target.closest('[data-ablate]')) return
    if (ablated(s.pending ? local[row.index] : row.edit)) {
      set(local[row.index] ? null : { scale: 1 })
    } else set({ scale: 0 })
  }
  $('[data-reset-neurons]').onclick = () => s.clearExpertNeuronEdits(scope, scopeId, expert)
  $('[data-neuron-sort]').onchange = event => {
    opt.sort = event.target.value
    delete opt.neuron
    render(true)
  }
  for (const key of ['target', 'foil']) {
    $('[data-dla-' + key + ']').onchange = event => {
      const { value } = event.target
      opt[key] = value === '' ? null : +value
      delete opt.neuron
      render(true)
    }
  }
  const jump = $('[data-neuron-jump]')
  jump.onchange = () => {
    if (!jump.value || !jump.reportValidity()) return
    opt.neuron = jump.valueAsNumber
    render(true)
  }
  jump.onkeydown = event => {
    if (event.key !== 'Enter') return
    event.preventDefault()
    event.stopPropagation()
    jump.blur()
  }
}
