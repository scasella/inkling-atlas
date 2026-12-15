import foxRanking from '../data/fox-neurons.json' with { type: 'json' }
import { examples, clean, esc, pct, two, visitInfo, expertSamples, sum, clamp } from './model.js'
import { go, signed, tokenSelect } from './probes.js'
import { context, scopeBar, visits, disabled, stepper, runButton } from './controls.js'
import { mountNeurons } from './neurons.js'
import { expertMap } from './inspect.js'
import { surgery as s } from './surgery.js'

const word = t => (t.trim() ? esc(clean(t)) : 'Space')
const bar = (value, label = '') => `<span class="meter"><i style="width:${value * 100}%"></i></span>${label}`
const header = (ctx, opt) => {
  const { pass, ex, layer, frame } = ctx,
    v = visitInfo(layer, ex)
  const scope = opt.scope ?? 'visits'
  const edit = context(v, scope)
  return {
    ...edit,
    v,
    info: pass.layers[v.idx],
    kicker: `${v.phaseLabel} · ${v.physLabel} / ${word(pass.text)}`,
    tools: `<div class="dialog-tools lab-tools">${tokenSelect(ex, frame.index)}<label class="select-label">Visit${visits(ex, layer)}</label>${scopeBar(v, scope)}${edit.reset}${!s.autoApply && s.live ? runButton() : ''}</div>`,
  }
}
function residualBars(meta) {
  return [
    ['Attention', meta.attn_res_weights],
    ['MoE', meta.mlp_res_weights],
  ]
    .map(
      ([label, weights]) =>
        `<div class="mix-row"><span>${label}</span>${weights.map((x, i) => `<div>${i === weights.length - 1 ? 'Partial' : 'Block ' + (i + 1)} · ${pct(x)}${bar(x)}</div>`).join('')}</div>`,
    )
    .join('')
}

export function attentionPanel(ctx, opt) {
  const { pass, ex, frame } = ctx
  const { info, v, kicker, tools, slider, h } = header(ctx, opt)
  const t = frame.index + 1,
    head = opt.head ?? 0
  const tokens = ex.steps.slice(0, t)
  const row = idx => info.attn_weights.slice(idx * t, (idx + 1) * t)
  const sel = row(head),
    best = sel.indexOf(Math.max(...sel))
  const mode = v.isGlobal ? 'Global Learned-Sink + DynamicSConv4' : 'Local SWA-1024 + Static SConv4'
  return {
    title: 'Attention & learned sinks',
    kicker,
    body:
      tools +
      `<div class="lab-columns attention-layout"><section>
 <div class="ins-line"><h3>${s.native?.num_attention_heads ?? 24} heads × ${t} tokens</h3><span class="note">Learned sink</span></div>
 <div class="heads" style="--t:${t}"><div class="head-row"><span>Q</span><div>${tokens.map(a => `<span title="${word(a.text)}">${word(a.text)}</span>`).join('')}</div><span>Mass</span></div>
 ${Array.from(info.sinks.slice(0, s.native?.num_attention_heads), (sink, i) => `<button class="head-row" data-head="${i}" aria-pressed="${head === i}"><span>${two(i + 1)}</span><div>${Array.from(row(i), (p, j) => `<i style="--a:${0.06 + 0.94 * Math.sqrt(p)}" title="${word(tokens[j].text)} · ${pct(p)}"></i>`).join('')}</div><span>${bar(sink)}<span class="sink-mass">${pct(sink)}</span></span></button>`).join('')}</div></section>
 <section class="lab-card"><span class="eyebrow">${mode}</span><h3>Query head ${two(head + 1)}</h3>
 <p>Attends most to <b>${word(tokens[best].text)} (${pct(sel[best])})</b>, while parking <b>${pct(info.sinks[head])}</b> in the learned sink without pulling in any token.</p>
 <button class="soft" data-group="${opt.scope ?? 'visits'}" data-id="${opt.scope === 'layers' ? v.phys : v.idx}" data-hook="head_scales" data-index="${head}" aria-pressed="${h.head_scales?.[head] === 0}" ${disabled()}>${h.head_scales?.[head] === 0 ? 'Unmute head' : 'Mute head'}</button>
 ${slider('head_scales', 'Scale head', '', head)}${slider('sink_bias', 'Learned sink bias')}

 <section class="sub-section"><h3>Block AttentionResidual</h3>${residualBars(info.meta)}</section>
 <div class="sub-actions">${go('residual', 'Steer a coordinate')}${go('matrices', 'Query weights')}</div></section></div>`,
  }
}

function offlineNeurons(sample, ranking) {
  if (ranking)
    return `<div class="lab-card recorded-neurons">
    <div class="neuron-line"><h3>MLP Neuron Inspector</h3><label>Sort <select data-neuron-sort disabled><option value="contrib">Impact |h|·‖d‖</option></select></label></div>
    <p class="fine">Showing the recorded top 24 neurons. Load WebGPU or run <code>npm run live</code> to score Δlogit and ablate individual neurons.</p>
    <div class="neuron-scroll"><table><thead><tr><th>Neuron</th><th>Hidden</th><th>‖Down‖</th><th>Impact</th></tr></thead>
    <tbody>${ranking.map(([n, h, norm, impact]) => `<tr><td>#${n}</td><td>${signed(h, 3)}</td><td>${norm.toFixed(3)}</td><td>${impact.toFixed(3)}</td></tr>`).join('')}</tbody></table></div></div>`

  return `
 <div class="lab-card"><h3>Softcapped SwiGLU</h3><code>4 tanh(g/4) × σ(g) × 25 tanh(u/25)</code>
 ${
   sample
     ? `<table><thead><tr><th>Dim</th><th>Gate</th><th>Up</th><th>Hidden</th><th>Down</th></tr></thead><tbody>${Array.from(
         sample.gate,
         (g, i) => {
           const u = sample.up[i],
             z = ((4 * Math.tanh(g / 4)) / (1 + Math.exp(-g))) * 25 * Math.tanh(u / 25)
           return `<tr><td>${i}</td>${[g, u, z, sample.down[i]].map(x => `<td>${x.toFixed(3)}</td>`).join('')}</tr>`
         },
       ).join('')}</tbody></table>`
     : '<p>Pick a routed expert to preview its first eight neurons, or pin this expert and rerun.</p>'
 }<p class="fine">Connect a live engine to inspect all 1,152 ranked neurons and clamp or ablate them per visit.</p></div>`
}

export function expertPanel(ctx, opt) {
  const { info, kicker, tools, slider, h, addr, v, id: scopeId } = header(ctx, opt)
  const E = s.native?.n_routed_experts ?? 128,
    K = s.native?.num_experts_per_tok ?? 8
  const ids = info.ids.slice(0, K)
  const id =
    opt.expert < E ? opt.expert : (ids[opt.rank ?? info.scores.indexOf(Math.max(...info.scores))] ?? 0) % E
  opt.expert = id
  const rank = ids.indexOf(id)
  const sample = s.live || rank < 0 ? null : expertSamples(info, rank)
  const preview =
    opt.sort === 'contrib' &&
    ctx.ex === examples.fox &&
    ctx.frame.index === ctx.ex.count - 1 &&
    v.visit === 24
      ? foxRanking[id]
      : null
  const button = (key, label) =>
    `<button class="soft ${key}" ${addr} data-hook="${key}" data-index="${id}" aria-pressed="${!!h[key + '_experts']?.includes(id)}" ${disabled()}>${label}</button>`
  return {
    title: 'Expert routing',
    kicker,
    body:
      tools +
      `<div class="ins-line"><h3>${E} experts · ${K} routed</h3><span class="note">Sigmoid router · ${K}× route scale</span></div>
 ${expertMap(info, v, id)}
 <div class="routes">${Array.from(ids, (n, i) => `<button data-expert="${n}" aria-pressed="${id === n}">#${n} <b>${pct(info.scores[i])}</b></button>`).join('')}</div>
 <div class="lab-columns expert-layout"><div class="lab-card"><h3>Expert #${id} · ${rank < 0 ? 'idle' : 'active'}</h3><p>Router score ${pct(info.router[id])}${rank < 0 ? ' (not routed)' : ' · mix share ' + pct(info.scores[rank])}</p>
 ${s.live ? `<div class="expert-score"><span>Expert Δlogit <b data-expert-dla>…</b></span><button class="quiet" data-score-experts disabled>Score ${K} experts</button></div>` : ''}
 <div class="row">${button('ban', 'Ban (−∞)')}${button('pin', 'Pin (+Force)')}</div>
 ${slider('expert_scales', 'Output scale', '', id)}
 <div class="expert-links">${['gate', 'down'].map(proj => `<button class="inline-button" data-matrix="mlp.switch_mlp.${proj}_proj" data-bank="${id}" data-phys="${v.phys}">Inspect ${proj} weights ↗</button>`).join('')}</div></div>
 ${
   s.live
     ? '<div class="lab-card neuron-card">Loading live neuron activations…</div>'
     : offlineNeurons(sample, preview)
 }</div>`,
    mount(root, ready, render) {
      const card = root.querySelector('.neuron-card')
      if (card)
        mountNeurons(card, ctx, opt, scopeId, render).catch(error => {
          if (card.isConnected) card.textContent = error.message
        })
    },
  }
}

export function residualPanel(ctx, opt) {
  const { info, kicker, tools, addr, h } = header(ctx, opt)
  return {
    title: 'Block AttentionResidual',
    kicker,
    body:
      tools +
      `<p>At the end of every six-layer block, the network saves a snapshot of its hidden state. Before attention—and again before the experts—learned queries decide how much of each saved block to blend with the current partial residual.</p>
 ${residualBars(info.meta)}
 <section class="sub-section"><h3>Sparse steering</h3>
 <form class="row" id="steer" ${addr}><label>Dimension # <input name="dim" type="number" min="0" max="${(s.native?.hidden_size ?? 2304) - 1}" required value="42"></label><label>Δ <input name="delta" type="number" step="any" required value="1"></label><button class="soft" ${disabled()}>Add Δ to dim</button></form>
 <p class="fine">Set Δ to 0 to clear an offset on that dimension. ${Object.entries(h.steering_coords ?? {})
   .map(([i, x]) => '#' + Number(i) + ' ' + signed(x, 3))
   .join(' · ')}</p></section>
 <div class="sub-actions">${go('vector', 'Trace dimensions')}${go('flow', 'Matrix flow')}</div>`,
  }
}

export function jaccard(pass) {
  const ids = pass.layers.map(l => (l.scores ? l.ids.filter((_, i) => l.scores[i] > 0) : l.ids))
  return Array.from({ length: pass.loop_passes }, (_, i) =>
    Array.from({ length: pass.loop_passes }, (_, j) => {
      let total = 0
      for (let p = 6; p < 18; p++) {
        const common = ids[p + 12 * i].filter(n => ids[p + 12 * j].includes(n)).length
        const union = ids[p + 12 * i].length + ids[p + 12 * j].length - common
        total += union ? common / union : 1
      }
      return total / 12
    }),
  )
}
export function loopPanel({ pass, layer, ex, frame }, opt) {
  const current = visitInfo(layer, ex),
    l = pass.loop_passes
  const phys = opt.phys ?? (current.isCore ? current.phys : 11)
  const p = clamp(opt.pass ?? current.passIdx, 2, l)
  const v = visitInfo(phys + 1 + 12 * (p - 1), ex),
    m = pass.visit_meta[v.idx]
  const scope = opt.scope ?? 'visits'
  const { slider, reset } = context(v, scope, m)
  const overlap = jaccard(pass)
  const norms = Array.from(
    { length: l - 1 },
    (_, i) => sum(pass.visit_meta[phys + 12 * (i + 1)].msg_norms ?? []) / 4,
  )
  const name = i => (i === 0 ? 'Prelude' : i === l + 1 ? 'Coda' : 'Pass ' + i)
  const select = (key, values, n, label) =>
    `<select aria-label="${key}" data-option="${key}">${values.map(i => `<option value="${i}" ${i === n ? 'selected' : ''}>${label(i)}</option>`).join('')}</select>`
  return {
    title: 'Loop & message recurrence',
    kicker: 'Loop Lab · ' + word(pass.text),
    body: `<div class="row depth"><button class="inline-button" data-open="patching">Causal Patching ↗</button><strong>Loop depth</strong>${stepper()}<span class="note">${12 + 12 * s.loopPasses} visits</span>${tokenSelect(ex, frame.index)}${!s.autoApply && s.live ? runButton() : ''}</div>
 <div class="lab-columns loop-layout"><section><h3>Router Jaccard</h3><span class="fine">Average top-8 expert overlap across the 12 core layers (0.0 to 1.0)</span>
 <div class="jaccard${l >= 8 ? ' dense' : ''}" style="--l:${l}"><span></span>${overlap.map((_, i) => '<span>P' + (i + 1) + '</span>').join('')}${overlap.map((row, i) => `<span>P${i + 1}</span>${row.map((x, j) => `<b class="${x > 0.52 ? 'bright' : ''}" style="--a:${x}" title="P${i + 1} ↔ P${j + 1} · ${pct(x)}">${x === 1 ? '1.00' : x.toFixed(2).slice(1)}</b>`).join('')}`).join('')}</div></section>
 <section><h3>Pass logit lens</h3><span class="fine">Top three guesses per stage · entropy H and KL vs. prior pass (in nats)</span>
 <table class="lens-table"><thead><tr><th>Phase</th><th>First</th><th>Second</th><th>Third</th><th>H</th><th>KL</th></tr></thead><tbody>${pass.pass_lens
   .map(
     a =>
       `<tr data-jump="${Number(a.visit) + 1}"><td><button>${name(a.pass_idx)}</button></td>${a.choices
         .slice(0, 3)
         .map(([, t, x]) => `<td title="${esc(t)} · ${pct(x)}">${word(t)}<small>${pct(x)}</small></td>`)
         .join(
           '',
         )}<td>${Number(a.entropy).toFixed(2)}</td><td>${a.kl_from_prev == null ? '—' : Number(a.kl_from_prev).toFixed(2)}</td></tr>`,
   )
   .join('')}</tbody></table></section></div>
 <section class="sub-section"><div class="row"><h3>Message bank</h3><span class="bank-legend"><b>Teal: Mid L12</b> · <b>Violet: End L18</b></span>${
   l > 1
     ? select(
         'pass',
         norms.map((_, i) => i + 2),
         p,
         name,
       ) +
       select(
         'phys',
         Array.from({ length: 12 }, (_, i) => i + 6),
         phys,
         i => 'L' + two(i + 1),
       ) +
       scopeBar(v, scope, true) +
       reset
     : ''
 }</div>
 ${
   l === 1
     ? '<p>Increase loop depth to 2 or more passes to inspect the midpoint and endpoint messages carried from the previous pass.</p>'
     : m.msg_bank_weights
       ? `<div class="lab-columns"><div><table class="bank-table"><thead><tr><th>Path</th><th>Mid L12 ↔ End L18</th><th>Forget</th><th>Gain</th></tr></thead><tbody>${[
           'Attn',
           'K',
           'V',
           'MLP',
         ]
           .map((c, i) => {
             const [mid, end] = m.msg_bank_weights[i]
             return `<tr><td>${c}</td><td>${bar(mid)}${pct(mid)} · ${pct(end)}</td><td>${signed(m.msg_forget[i], 3)}</td><td>${signed(m.msg_gain[i], 3)}</td></tr>`
           })
           .join('')}</tbody></table>
 <span class="fine">Signed averages · forget = tanh(W_f z) · gain = tanh(W_m z)</span></div>
 <div><span class="fine">Message norm ‖m‖ averaged across all four paths</span>
 <div class="norms">${norms.map((x, i) => `<button data-pass="${i + 2}" aria-pressed="${p === i + 2}">P${i + 2} ${bar(x / Math.max(...norms, 0.001))}${x.toFixed(1)}</button>`).join('')}</div>
 ${slider('forget_scale', 'Forget scale')}${slider('gain_scale', 'Gain scale')}${slider('msg_scale', 'Msg scale', 'Block')}${slider('msg_bank_mid_weight', 'Mid L12 share', 'Auto')}</div></div>`
       : '<p>No recurrent message data was recorded for this visit.</p>'
 }</section>`,
  }
}
