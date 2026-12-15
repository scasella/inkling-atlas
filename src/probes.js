import { icon } from './icons.js'
import {
  num,
  clean,
  parts,
  esc,
  two,
  clamp,
  stagesCount,
  finalStage,
  stageName,
  vectorFor,
  sum,
  VOCAB,
} from './model.js'

export const signed = (n, d = 5) => (n < 0 ? '−' : '+') + Math.abs(n).toFixed(d)
const option = (value, label, on) => `<option value="${value}" ${on ? 'selected' : ''}>${label}</option>`
const text = t => esc(clean(t))
export const tokenSelect = (ex, index) => `<label class="select-label">Token
  <select data-select="token">${ex.steps.map((step, i) => option(i, two(i + 1) + ' · ' + text(step.text), index === i)).join('')}</select></label>`
export const miniStat = (title, value, color = '') =>
  `<div class="stat"><span>${title}</span><strong style="color:${color}">${value}</strong></div>`
export const readout = (label, value) => `<div class="readout"><span>${label}</span><b>${value}</b></div>`
export const go = (page, label, ico = 'ArrowRight') =>
  `<button class="inline-button" data-open="${page}">${label} ${icon(ico, 15)}</button>`
export const csv = label =>
  `<button class="outline-button" data-do="csv">${icon('Download', 15)} ${label}</button>`
export function download(filename, rows) {
  const url = URL.createObjectURL(new Blob([rows.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename + '.csv'
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}

export function colorValue(x, max) {
  const color = x < 0 ? [168, 134, 255] : [75, 241, 218]
  const base = [27, 36, 52]
  const t = clamp(Math.abs(x) / (max || 1), 0, 1) ** 0.7
  return 'rgb(' + base.map((v, i) => Math.round(v + t * (color[i] - v))).join(',') + ')'
}
export function heatLegend(clip) {
  return `<div class="heat-legend"><span>−${clip.toPrecision(3)}</span><i></i><span>+${clip.toPrecision(3)}</span></div>`
}
export function heatmap(data, cols, label, id = 'heat') {
  const rows = Math.ceil(data.length / cols)
  const sorted = Array.from(data, Math.abs).sort((a, b) => a - b)
  const clip = sorted[Math.floor(0.98 * sorted.length)] || sorted.at(-1) || 1
  return `<div class="heat-wrap" style="--cols:${cols};--rows:${rows}">
    <canvas id="${id}" tabindex="0" role="slider" aria-valuemin="0" aria-valuemax="${data.length - 1}" aria-valuenow="0" aria-label="${label}. Arrow keys change the selected cell." data-clip="${clip}" data-cols="${cols}"></canvas>
    <span class="heat-focus"></span></div>`
}
export function attachHeat(panel, data, selected, onPick, id = 'heat', hover = true) {
  const canvas = panel.querySelector('#' + id)
  const cols = Number(canvas.dataset.cols)
  const rows = Math.ceil(data.length / cols)
  const unit = 24
  const clip = Number(canvas.dataset.clip)
  const g = canvas.getContext('2d')
  canvas.width = cols * unit
  canvas.height = rows * unit
  for (let i = 0; i < data.length; i++) {
    g.fillStyle = colorValue(data[i], clip)
    g.fillRect((i % cols) * unit + 1, Math.floor(i / cols) * unit + 1, unit - 2, unit - 2)
  }
  const box = canvas.nextElementSibling
  let cursor = -1
  function pick(n) {
    const i = clamp(n, 0, data.length - 1)
    if (i === cursor) return
    cursor = i
    canvas.setAttribute('aria-valuenow', i)
    canvas.setAttribute('aria-valuetext', `${i}, ${data[i]}`)
    box.style.transform = `translate(${(i % cols) * 100}%,${Math.floor(i / cols) * 100}%)`
    onPick(i)
  }
  const update = e => {
    const r = canvas.getBoundingClientRect()
    const x = clamp(Math.floor((cols * (e.clientX - r.left)) / r.width), 0, cols - 1)
    const y = clamp(Math.floor((rows * (e.clientY - r.top)) / r.height), 0, rows - 1)
    pick(y * cols + x)
  }
  if (hover) canvas.addEventListener('pointermove', update)
  canvas.addEventListener('pointerdown', update)
  canvas.addEventListener('keydown', e => {
    const delta = {
      ArrowUp: -cols,
      ArrowDown: cols,
      ArrowLeft: -1,
      ArrowRight: 1,
      Home: -data.length,
      End: data.length,
    }[e.key]
    if (delta) {
      e.preventDefault()
      pick(cursor + delta)
    }
  })
  pick(selected)
  return pick
}

function historyChart(pass, dim, stage, experts) {
  const series = [
    pass.embed[dim],
    ...pass.layers.map(l => (experts ? l.moe[dim] : l.attention[dim])),
    pass.output[dim],
  ]
  const mx = Math.max(...series.map(Math.abs)) || 1
  const marks = series
    .map((v, i) => {
      const y = (Math.abs(v) / mx) * 32
      const focus =
        (i === 0 && stage === 0) ||
        (i === series.length - 1 && stage === finalStage(pass)) ||
        (stage !== finalStage(pass) && stage > 0 && i === Math.ceil(stage / 2))
      return `<rect x="${i * 10 + 1}" y="${v >= 0 ? 34 - y : 36}" width="8" height="${Math.max(0.6, y)}" rx="1.4" fill="${v >= 0 ? '#5be9d6' : '#ad96ff'}" opacity="${focus ? 1 : 0.62}" ${focus ? 'stroke="white"' : ''}><title>${i === 0 ? 'Embedding' : i === series.length - 1 ? 'Readout' : 'Layer ' + i} · ${signed(v)}</title></rect>`
    })
    .join('')
  return `<svg class="history" viewBox="0 0 ${series.length * 10} 70" preserveAspectRatio="none" role="img" aria-label="Dimension ${dim} at the embedding, ${pass.layers.length} ${experts ? 'expert' : 'attention'} inputs and final readout"><path d="M0 35H${series.length * 10}" stroke="#39475c"/>${marks}</svg>`
}

export function vectorPanel(ctx, opt) {
  const { pass, frame, ex } = ctx
  const { index, stage } = frame
  const vec = vectorFor(pass, stage)
  const experts = frame.kind === 'moe'
  const mean = sum(vec) / vec.length
  const norm = Math.sqrt(vec.reduce((a, b) => a + b * b, 0))
  const selected = opt.dim ?? 0
  return {
    title: 'Inside the token vector',
    kicker: text(pass.text) + '  /  ID ' + pass.id,
    body: `<div class="dialog-tools">
      ${tokenSelect(ex, index)}
      ${`<label class="select-label">Stage
        <select data-select="stage">${Array.from({ length: stagesCount(ex) }, (_, i) => option(i, stageName(i, ex), stage === i)).join('')}</select></label>
      <div class="button-pair"><button class="square" data-do="earlier" aria-label="Previous operation" ${!stage ? 'disabled' : ''}>${icon('ChevronLeft')}</button><button class="square" data-do="later" aria-label="Next operation" ${stage === finalStage(pass) ? 'disabled' : ''}>${icon('ChevronRight')}</button></div>`}
      ${csv('CSV')}
    </div>
    <p>${stage === 0 ? 'This token’s ID pulls a single 2,304-number row straight from the embedding table.' : stage === finalStage(ex) ? 'This final normalized vector is multiplied by the LM head to score every next-token candidate.' : experts ? 'The router and all eight selected experts read from this normalized 2,304-number vector.' : 'Attention reads this normalized 2,304-number input vector.'}</p>
    <div class="heat-header"><span class="ins-title">48 × 48 · All 2,304 values</span><span class="heat-tip">Hover or tap any square to inspect</span></div>
    ${heatmap(vec, 48, 'Token vector')}
    <div class="heat-header"><label class="probe-index">Dimension <input id="dim" type="number" min="0" max="2303" value="${selected}"><b id="read-value"></b></label><span id="vector-legend"></span></div>
    <div class="stat-grid">${miniStat('Minimum', signed(Math.min(...vec), 4), 'var(--violet)')}${miniStat('Mean', signed(mean, 5))}${miniStat('Maximum', signed(Math.max(...vec), 4), 'var(--teal)')}${miniStat('L₂ norm', norm.toFixed(4))}</div>
    <section class="sub-section"><h3>Track dimension <span id="coordinate"></span> across the network</h3>
      <div id="history"></div>
      <div class="axis"><span>Embedding</span><span>${pass.layers.length} ${experts ? 'expert' : 'attention'} inputs</span><span>Readout</span></div></section>
    <p class="fine">Dimensions run 0–2,303 from left to right in each row. Colors clip at the 98th percentile of absolute values, and replays store activations in 16-bit half precision.</p>
    <div class="sub-actions">${go('matrices', 'Explore the weights')}${go('math', 'Compute a logit')}</div>`,
    mount(root) {
      const input = root.querySelector('#dim')
      const pick = attachHeat(root, vec, selected, i => {
        opt.dim = i
        input.value = i
        root.querySelector('#read-value').textContent = signed(vec[i], 7)
        root.querySelector('#read-value').style.color = vec[i] < 0 ? 'var(--violet)' : 'var(--teal)'
        root.querySelector('#coordinate').textContent = i
        root.querySelector('#history').innerHTML = historyChart(pass, i, stage, experts)
      })
      input.onchange = () => {
        pick(Math.round(+input.value))
        input.value = opt.dim
      }
      root.querySelector('#vector-legend').innerHTML = heatLegend(+root.querySelector('#heat').dataset.clip)
    },
    csv() {
      download(`Inkling-token-${index + 1}-${pass.id}-${stage}`, [
        'dimension,value',
        ...Array.from(vec, (v, i) => i + ',' + v),
      ])
    },
  }
}

export function temperatureChoices(pass, index) {
  const t = [0.5, 1, 1.5, 2][index]
  return pass.choices.map(([id, txt, prob, logit]) => [
    id,
    txt,
    Math.exp((logit - pass.choices[0][3]) / t) / pass.partition[index],
    logit,
  ])
}
export function probabilitiesPanel({ pass, frame, ex }, opt) {
  const applied = pass.edits_applied
  const diff =
    pass.baseline_choices &&
    (pass.loop_passes !== 3 ||
      applied?.weight_edits?.length ||
      Object.values(applied?.hooks ?? {}).some(g => Object.keys(g).length))
  const temp = opt.temp ?? 1
  const choices = temperatureChoices(pass, temp)
  const rest = clamp(1 - sum(choices.map(x => x[2])), 0, 1)
  const [id, picked] = choices[0]
  const prompt = frame.index < ex.count - 1
  const last = frame.index === ex.steps.length - 1
  return {
    title: 'Which token comes next?',
    kicker: 'Prediction after “' + text(pass.text) + '”',
    body: `<p>The language model head scores all ${num(VOCAB)} vocabulary slots. Softmax turns those raw scores—called logits—into probabilities that add up to 100%.</p>
      <div class="dialog-tools temperature">${tokenSelect(ex, frame.index)}
      <div class="choice-group"><span>Temperature</span><div class="segmented">${[0.5, 1, 1.5, 2].map((n, i) => `<button data-temp="${i}" aria-pressed="${temp === i}">${n.toFixed(1)}</button>`).join('')}</div></div></div>
      ${
        diff
          ? `<h3>Baseline → Edited · T = 1 ${last ? ' · KL ' + pass.metrics.kl_vs_baseline.toPrecision(4) + ' nats' : ''}</h3>
      <table class="compare"><thead><tr><th>Token</th><th>Logit</th><th>Probability</th><th>Δ pp</th></tr></thead><tbody>
      ${[...new Set([...pass.choices, ...pass.baseline_choices].map(x => x[0]))]
        .map(id => {
          const a = pass.baseline_choices.find(r => r[0] === id),
            b = pass.choices.find(r => r[0] === id)
          const delta = a && b ? 100 * (b[2] - a[2]) : null
          const format = (r, k) => (!r ? '—' : k === 2 ? (100 * r[k]).toFixed(2) + '%' : r[k].toFixed(3))
          return `<tr><td>${text((a ?? b)[1])}</td>${[3, 2].map(k => `<td>${format(a, k)} → ${format(b, k)}</td>`).join('')}<td class="${delta < 0 ? 'loss' : 'gain'}">${delta == null ? '—' : signed(delta, 2)}</td></tr>`
        })
        .join(
          '',
        )}</tbody></table><p class="fine">A dash means the token fell outside the recorded top ten. Δ shows percentage-point shifts, and KL divergence is computed on the final token.</p>`
          : ''
      }
      <div class="score-table"><div class="score-row score-header"><span>Token</span><span>ID</span><span>Logit</span><span>Probability</span></div>
      ${choices.map(([k, txt, p, l], i) => `<div class="score-row ${i === 0 ? 'best' : ''}"><strong title="${esc(parts(txt))}">${esc(parts(txt))}</strong><span>${k}</span><span>${l.toFixed(3)}</span><div><i style="--v:${p * 100}%"></i><b>${(p * 100).toFixed(2)}%</b></div></div>`).join('')}
      <div class="score-row other"><span>All other slots</span><div><i style="--v:${rest * 100}%"></i><b>${(rest * 100).toFixed(2)}%</b></div></div></div>
      <p class="callout-note">${prompt ? `The prompt actually continues with <b>${text(ex.steps[frame.index + 1].text)}</b> next—while reading a prompt, the model’s top guess won’t always match the incoming text.` : last ? `This trace ends here, with <b>${text(picked)}</b> as the model’s leading guess for what would come next.` : `Greedy decoding picks <b>${text(picked)}</b> (ID ${id}), appends it to the sequence, and feeds it back in on the next step.`}</p>
      <p class="fine">Lower temperatures concentrate probability on the top scores; higher ones spread it out. Adjusting temperature here previews the distribution while keeping the recorded greedy sequence fixed (Model view uses 1.0). The symbol ␣ marks a space.</p>
      <div class="sub-actions">${go('output', 'Inspect the LM head')}${go('math', 'Calculate the top logit')}</div>`,
  }
}
