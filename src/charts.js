import { num, esc, pct, clean, clamp, visitInfo } from './model.js'
import { diffColor, normalizeDiff } from './divergence.js'
import { colorValue } from './probes.js'

export function wave(values, bars = 116) {
  // Keep both signs in each bin. An outlier should not hide every other bar.
  const positive = [],
    negative = []
  for (let i = 0; i < bars; i++) {
    const part = values.subarray(
      Math.floor((i * values.length) / bars),
      Math.floor(((i + 1) * values.length) / bars),
    )
    positive.push(Math.max(0, ...part))
    negative.push(-Math.min(0, ...part))
  }
  const peak = [...positive, ...negative].sort((a, b) => a - b)[Math.floor(bars * 1.97)] || 1
  let lines = ''
  for (let i = 0; i < bars; i++) {
    const x = i * 3 + 0.5
    const up = clamp(positive[i] / peak, 0, 1) * 47,
      down = clamp(negative[i] / peak, 0, 1) * 47
    lines += `<rect x="${x}" y="${49 - up}" width="2" height="${up}" rx=".9" fill="#59e9d9" opacity="${0.54 + up / 100}"/><rect x="${x}" y="51" width="2" height="${down}" rx=".9" fill="#a28bff" opacity="${0.54 + down / 100}"/>`
  }
  return `<svg viewBox="0 0 ${bars * 3} 100" preserveAspectRatio="none" aria-label="Signed vector peaks across ${num(values.length)} dimensions" role="img"><path d="M0,50 H${bars * 3}" stroke="#354054"/>${lines}</svg>`
}

const ramp = Array.from({ length: 511 }, (_, i) => colorValue(i - 255, 255))
export function drawGrid(canvas, values) {
  const ctx = canvas.getContext('2d')
  const magnitudes = Float32Array.from(values, Math.abs).sort()
  const bound = magnitudes[Math.floor(values.length * 0.98)] || magnitudes.at(-1) || 1
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  for (let i = 0; i < values.length; i++) {
    ctx.fillStyle = ramp[255 + clamp(Math.round((values[i] * 255) / bound), -255, 255)]
    ctx.fillRect(i % 48, Math.floor(i / 48), 1, 1)
  }
}

export function chanceRows(choices) {
  return choices
    .map(
      ([id, t, p]) => `
    <div class="chance" title="${esc(t)} · ID ${id} · ${(p * 100).toFixed(4)}%">
      <b>${esc(clean(t))}</b><div class="prob-bar"><div style="width:${p * 100}%"></div></div><span>${pct(p)}</span>
    </div>`,
    )
    .join('')
}

export function comparison(pass) {
  const applied = pass.edits_applied
  return (
    !!pass.baseline_choices &&
    (pass.loop_passes !== 3 ||
      applied?.weight_edits?.length > 0 ||
      Object.values(applied?.hooks ?? {}).some(g => Object.keys(g).length))
  )
}
export function badges(pass, ex) {
  const kl = pass.metrics.kl_vs_baseline
  return `<div class="badges">${pass.index === ex.steps.length - 1 ? `<span>KL ${kl.toPrecision(3)} nats</span>` : ''}${pass.choices[0][0] !== pass.baseline_choices[0][0] ? '<span class="warm">Top-1 Flipped</span>' : ''}</div>`
}
export function comparisonRows(pass) {
  return pass.choices
    .slice(0, 4)
    .map(([id, t, p]) => {
      const b = pass.baseline_choices.find(row => row[0] === id)?.[2]
      const delta = p - b
      const precision = Math.abs(delta) < 0.001 ? 3 : 1
      return `<div class="chance diff-row" title="${esc(t)} · ${b == null ? 'Outside baseline top 10' : pct(b)} → ${pct(p)}"><b>${esc(clean(t))}</b><div class="dual"><i style="width:${100 * (b ?? 0)}%"></i><i style="width:${100 * p}%"></i></div><span>${pct(p)}</span><span class="${delta < 0 ? 'loss' : 'gain'}">${b == null ? 'new' : (delta < 0 ? '−' : '+') + (Math.abs(delta) * 100).toFixed(precision) + ' pp'}</span></div>`
    })
    .join('')
}

export function divergenceStrip(pass, edited) {
  const values = pass.visit_meta.map(m => m.divergence)
  const bars = values.map((d, i) => {
    const v = visitInfo(i + 1, pass)
    const isEdit = edited.has(i + 1)
    const label =
      `Visit ${i + 1} · ${v.phaseLabel} · ${v.physLabel} · Δh ${pct(d)}` + (isEdit ? ' · Edited' : '')
    return `<button data-visit="${i + 1}" class="${isEdit ? 'incision' : ''}" aria-label="${label}" title="${label}" style="--height:${3 + normalizeDiff(d) * 15}px;--fill:${diffColor(d)}"></button>`
  })
  const group = (name, items) =>
    `<div class="diff-group" style="flex:${items.length}"><small>${name}</small>${items.join('')}</div>`
  return (
    group('Prelude', bars.slice(0, 6)) +
    group('Core', bars.slice(6, -6)) +
    group('Coda', bars.slice(-6)) +
    `<div class="diff-summary">Peak Δh <b>${pct(Math.max(...values))}</b>Final Δh <b>${pct(values.at(-1))}</b></div>`
  )
}
