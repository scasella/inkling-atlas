import { shapes, stats, product, short, num, two } from './model.js'
import { tensorBits } from './matrices.js'
import { activeSize } from './controls.js'

const names = {
  routed: 'Expert banks',
  tokens: 'Embedding & LM head',
  localAttn: 'Local attention',
  globalAttn: 'Global attention',
  recurrence: 'Message recurrence',
  routers: 'Expert routers',
  sconv: 'Short convolutions',
  attnRes: 'Block AttnRes',
  norms: 'Normalization',
  vision: 'Vision encoder',
}
const colors = { 2: '#ad96ff', 3: '#68c4ff', 4: '#5be9d6', 6: '#ffc578', BF16: '#91a1b8' }
const inventory = Object.entries(shapes)
const tiers = Object.keys(colors).map(bit => [
  bit,
  inventory.reduce(
    (total, [key, shape]) => (String(tensorBits(key) ?? 'BF16') === bit ? total + product(shape) : total),
    0,
  ),
])
export function scaleView(root, { read, open }) {
  let focus = 11,
    log = false
  const amount = n => 100 * (log ? Math.log10(n) / Math.log10(stats.routed) : n / stats.routed)
  function render() {
    const { ex } = read(),
      loops = ex.loop_passes
    const key = (p, part) => 'layers.' + p + '.' + part
    const axes = [
      ['Gate', 'mlp.switch_mlp.gate_proj'],
      ['Up', 'mlp.switch_mlp.up_proj'],
      ['Down', 'mlp.switch_mlp.down_proj'],
      ['Query', 'self_attn.q_proj'],
      ['Key', 'self_attn.k_proj'],
      ['Value', 'self_attn.v_proj'],
      ['Output', 'self_attn.o_proj'],
      ['Router', 'mlp.gate_weight'],
    ]
    const cell = (p, part) => {
      const k = key(p, part),
        bit = tensorBits(k) ?? 'BF16'
      return `<button class="${p === focus ? 'selected-layer' : ''} ${bit === 'BF16' ? 'bf16' : ''}" data-weight="${k}" style="--bit:${colors[bit]}" title="L${two(p + 1)} · ${part} · ${bit}">${bit}</button>`
    }
    const columns = f => Array.from({ length: 24 }, (_, p) => f(p)).join('')
    root.innerHTML = `<div class="scale-inner"><div class="scale-intro"><div><span class="eyebrow">Inkling-2-Mini</span><h1>Parameter map</h1></div><span class="note">GT-MLX · mixed precision</span></div>
 <div class="scale-metrics"><section><b>26.4B</b><span>Text + vision · 24 physical layers</span></section><section><b>${activeSize(loops)}</b><span>Active per token · ${loops}× core · ${ex.layer_indices.length} visits</span></section><section><b>11.91 GiB</b><span>GT-MLX 3-bit checkpoint</span></section></div>
 <div class="scale-body"><div class="panel precision"><div class="ins-line"><h2>Precision by layer</h2><span class="note">Click any cell to open it in Weight Lab</span></div>
 <div class="bits"><span></span>${columns(p => `<button data-phys="${p}" aria-pressed="${p === focus}">${two(p + 1)}</button>`)}${axes.map(([name, part]) => `<span>${name}</span>${columns(p => cell(p, part))}`).join('')}</div>
 <div class="precision-foot"><span>Prelude</span><span>Looped core · L07–L18</span><span>Coda</span></div>
 <div class="tier-bar">${tiers.map(([bit, n]) => `<i style="background:${colors[bit]};flex:${n}"></i>`).join('')}</div>
 <div class="tier-labels">${tiers.map(([bit, n]) => `<span style="color:${colors[bit]}">${bit === 'BF16' ? bit : bit + '-bit'} <b>${short(n)}</b></span>`).join('')}</div>
 <p class="note">Counts cover the text backbone. Each expert bank packs 128 separate networks, and the router picks eight per visit.</p>
 <div class="row"><button data-flow="${focus}" class="soft">L${two(focus + 1)} · Matrix flow ↗</button><button data-weight="message_queries" class="quiet">Message queries ↗</button></div></div>
 <div class="panel breakdown"><header><h2>Where the weights live</h2><div class="segmented" aria-label="Weight count scale"><button data-log="0" aria-pressed="${!log}">Linear</button><button data-log="1" aria-pressed="${log}">Log</button></div></header>${Object.entries(
   names,
 )
   .sort(([a], [b]) => stats[b] - stats[a])
   .map(
     ([k, name]) =>
       `<div title="${num(stats[k])}"><span>${name}</span><i style="--amount:${amount(stats[k])}%"></i><b>${short(stats[k])}</b></div>`,
   )
   .join('')}
 <p class="note">Adding the separate ${short(stats.mtp)} multi-token prediction head brings the full checkpoint to ${short(stats.total)}. Active counts include reused core visits and message controllers from Pass 2 onward.</p></div></div></div>`
  }
  root.onclick = e => {
    const d = e.target.closest('button')?.dataset
    if (!d) return
    if (d.log != null) {
      log = !!+d.log
      render()
      root.querySelector('[data-log="' + d.log + '"]').focus({ preventScroll: true })
    }
    if (d.weight) {
      if (d.weight.startsWith('layers.')) {
        focus = Number(d.weight.split('.')[1])
        render()
        root.querySelector('[data-weight="' + d.weight + '"]').focus({ preventScroll: true })
      }
      open('matrices', { key: d.weight })
    }
    if (d.phys != null) {
      focus = +d.phys
      render()
    }
    if (d.flow != null) open('flow', { visit: focus + 1 })
  }
  return render
}
