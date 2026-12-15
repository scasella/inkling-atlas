import {
  DEFAULT_LOOPS,
  K,
  visitCount,
  visitInfo,
  layerName,
  matrixCrop,
  clean,
  expertSamples,
  clamp,
} from './model.js'

// The diagram uses the same scene description in WebGL and in the low-power
// fallback. Sheets are in the y-z plane, with information flowing along +x.
export const palette = {
  mint: '#46f5de',
  cyan: '#35d9ff',
  blue: '#508eff',
  indigo: '#8174ff',
  violet: '#b17aff',
  pink: '#e292ff',
  gold: '#ffc36b',
  amber: '#ff9e54',
}
const { mint, cyan, blue, indigo, violet, pink, gold } = palette

export function rgb(hex) {
  const n = parseInt(hex.slice(1), 16)
  return [n >> 16, (n >> 8) & 255, n & 255].map(c => c / 255)
}
function blend(a, b, f) {
  const A = rgb(a),
    B = rgb(b)
  return (
    '#' +
    A.map((n, i) =>
      Math.round(255 * (n + f * (B[i] - n)))
        .toString(16)
        .padStart(2, '0'),
    ).join('')
  )
}
function randomSeed(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 4294967296
  }
}

export const kinds = {
  local: { name: 'Local SWA', from: cyan, to: violet },
  global: { name: 'Global Sink', from: '#d08aff', to: '#ff8ad8' },
}

export function layerTint(visit, ex) {
  const { phys, phase, passIdx, isGlobal } = visitInfo(visit, ex)
  if (isGlobal) return blend(kinds.global.from, kinds.global.to, (visit - 1) / (visitCount(ex) - 1))
  if (phase === 'prelude') return blend(mint, cyan, phys / 4)
  if (phase === 'coda') return blend(violet, pink, (phys - 18) / 4)
  const t = (passIdx - 1) / Math.max(1, (visitCount(ex) - 12) / 12 - 1)
  const hue = t < 0.5 ? blend('#56bcff', indigo, 2 * t) : blend(indigo, violet, 2 * t - 1)
  return blend(hue, blue, (phys - 6) * 0.012)
}

const messageColor = '#ffbe63'
export function applySurgery(graph, { editedVisits, blockedMsgPasses, diffMode, visitDivergence } = {}) {
  graph.diffMode = !!diffMode
  for (const p of graph.plates) {
    const v = p.layer ?? (graph.mode === 'layer' ? graph.layer : null)
    const info = p.layer ? p : graph.info
    p.messagesBlocked = !!v && info.hasMessages && !!blockedMsgPasses?.has(info.passIdx)
    p.edited = !!v && (!!editedVisits?.has(v) || (p.messagesBlocked && p.id === 'msggate'))
    p.diffMode = !!v && graph.diffMode
    p.relativeL2 = v ? Math.max(0, visitDivergence?.[v - 1] ?? 0) : 0
    p.divergence = clamp(p.relativeL2, 0, 1)
  }
  let changed = false
  for (const c of graph.cables) {
    if (!c.loopArc && !c.message) continue
    const blocked = !!blockedMsgPasses?.has(c.loopArc ? c.passIdx : graph.info.passIdx)
    if (blocked === c.blocked) continue
    changed = true
    c.blocked = blocked
    c.from = c.to = c.blocked ? '#db6865' : messageColor
    c.alpha = c.blocked ? 0.4 : 0.96
  }
  if (changed && graph.revision != null) graph.revision++
}

export function makeNetwork(mode, layer = 1, opts = {}) {
  const { layerIndices, loopPasses = layerIndices ? (layerIndices.length - 12) / 12 : DEFAULT_LOOPS } = opts
  const ex = { loop_passes: loopPasses, layer_indices: layerIndices }
  const n = visitCount(ex)
  const info = visitInfo(layer, ex)
  const rand = randomSeed(3495)
  const between = (a, b) => a + (b - a) * rand()
  const plates = [],
    cables = [],
    labels = [],
    dots = [],
    nodes = []
  function plate(id, x, y, z, h, d, color, opts = {}) {
    const p = { id, x, y, z, h, d, color, w: 0.07, cols: 48, rows: 48, opacity: 1, ...opts }
    plates.push(p)
    nodes.push(p)
    return p
  }
  function label(target, title, subtitle, side, opts = {}) {
    labels.push({ target, title, subtitle, side, color: target.color, ...opts })
  }
  function bead(owner, p, color, radius, intensity = 1, id = null, side = 0) {
    dots.push({ owner, p, color, radius, intensity, id, side })
  }
  function endPoint(sheet, sign, fy, fz) {
    return [sheet.x + sign * sheet.w * 0.45, sheet.y + fy * sheet.h, sheet.z + fz * sheet.d]
  }
  function wire(source, target, a, b, c, d, from, to, alpha, speed, t0, t1, spark = true) {
    const cable = { source, target, a, b, c, d, from, to, alpha, speed, phase: rand(), t0, t1, spark }
    cables.push(cable)
    return cable
  }
  // Lines are representative channels. Both endpoints are sampled on their
  // own matrix face. A few strands follow the same row for a sense of depth.
  function bundle(a, b, count, options = {}) {
    const {
      alpha = 0.23,
      spread = 0.22,
      cross = 0.4,
      from = a.color,
      to = b.color,
      t0 = a.t,
      t1 = b.t,
      hot = 0.17,
      spark = 0.37,
      direct = false,
    } = options
    const dx = b.x - a.x
    for (let i = 0; i < count; i++) {
      const fy = between(-0.49, 0.49),
        fz = between(-0.49, 0.49)
      const sway = between(-1, 1) * spread,
        roll = between(-1, 1) * spread
      const y2 = rand() < cross ? between(-0.49, 0.49) : fy
      const z2 = rand() < cross ? between(-0.49, 0.49) : fz
      const u = endPoint(a, 1, fy, fz),
        v = endPoint(b, -1, y2, z2)
      const dist = direct ? 0.33 : between(0.28, 0.62)
      const p = [u[0] + dist * dx, u[1] + sway, u[2] + roll]
      const q = [v[0] - dist * dx, v[1] + sway, v[2] + roll]
      const flares = rand() < hot
      const power = alpha * (flares ? between(1.3, 2.6) : between(0.18, 0.88))
      wire(a, b, u, p, q, v, from, to, power, between(0.16, 0.38), t0, t1, rand() < spark)
      if (flares) {
        bead(a, u, from, between(1.0, 2.55), 0.9, null, 1)
        bead(b, v, to, between(1.0, 2.55), 0.9, null, -1)
      }
    }
  }
  function bypass(a, b, top, n, color, height) {
    for (let i = 0; i < n; i++) {
      const z = (i - (n - 1) / 2) * 0.28
      const y = top * height
      const start = endPoint(a, 1, top * 0.43, 0)
      const end = endPoint(b, -1, top * 0.43, 0)
      start[2] += z
      end[2] += z
      const dx = (b.x - a.x) * 0.21
      wire(
        a,
        b,
        start,
        [a.x + dx, y, z],
        [b.x - dx, y, z],
        end,
        color,
        b.color,
        0.34,
        0.11 + i * 0.03,
        a.t,
        b.t,
      )
    }
  }
  function token(id, x, color, t) {
    const node = { id, x, y: 0, z: 0, d: 0.22, h: 0.25, w: 0.03, color, t }
    nodes.push(node)
    bead(node, [x, 0, 0], color, 44, 0.36)
    bead(node, [x, 0, 0], color, 18, 0.55)
    bead(node, [x, 0, 0], color, 9.2, 1.7, id)
    bead(node, [x, 0, 0], '#ffffff', 5.2, 1.5)
    for (let i = 0; i < 52; i++) {
      const r = between(0.1, 0.55),
        a = rand() * Math.PI * 2
      bead(
        node,
        [x + between(-0.16, 0.16), r * Math.cos(a), r * Math.sin(a)],
        color,
        between(0.6, 1.9),
        between(0.24, 0.86),
      )
    }
    return node
  }

  // Both control points stay above the sheet rims. The long midpoint arc
  // crests higher than the short endpoint arc sharing its destination.
  function arch(source, target, height, z, loopArc = false) {
    const a = endPoint(source, 1, 0.49, z)
    const d = endPoint(target, -1, 0.49, z)
    const dx = (d[0] - a[0]) * 0.23
    const c = wire(
      source,
      target,
      a,
      [a[0] + dx, height, a[2]],
      [d[0] - dx, height, d[2]],
      d,
      messageColor,
      messageColor,
      0.96,
      0.23,
      source.t,
      target.t,
    )
    if (loopArc) Object.assign(c, { loopArc: true, passIdx: target.passIdx })
    else c.message = true
  }
  if (mode === 'model') {
    const start = token('token', -11.3, mint, -0.05)
    const embed = plate('embed', -8.65, 0, 0, 4.65, 2.62, mint, {
      w: 0.18,
      t: 0.02,
      src: 'embed',
      cover: true,
    })
    const output = plate('output', 8.65, 0, 0, 4.65, 2.62, gold, {
      w: 0.18,
      t: 0.98,
      src: 'output',
      cover: true,
    })
    const end = token('next', 11.3, gold, 1.05)
    const layers = []
    // Budget extra space for block and pass boundaries, keeping the endpoints
    // inside the same camera frame even for the longest recording.
    const offsets = [0]
    for (let i = 1; i < n; i++) {
      const boundary = i % 12 === 6
      offsets.push(offsets[i - 1] + (boundary ? 11.5 : i % 6 === 0 ? 2.25 : 1))
    }
    const width = Math.min(13.2, 10.5 + loopPasses * 0.9)
    for (let i = 0; i < n; i++) {
      const v = visitInfo(i + 1, ex)
      const x = width * (offsets[i] / offsets[n - 1] - 0.5)
      const face = plate(
        'layer-' + v.visit,
        x,
        0,
        0,
        v.isGlobal ? 6.18 : 5.72,
        v.isGlobal ? 2.58 : 2.38,
        layerTint(v.visit, ex),
        {
          ...v,
          layer: v.visit,
          dense: v.isGlobal,
          w: 0.035,
          opacity: v.isGlobal ? 0.97 : 0.56,
          t: 0.08 + (i / (n - 1)) * 0.84,
          src: 'layer',
        },
      )
      layers.push(face)
    }
    bundle(start, embed, 152, { alpha: 0.27, spread: 0.28, cross: 0.9 })
    bundle(embed, layers[0], 262, { alpha: 0.21, from: mint, to: cyan, spread: 0.46, cross: 0.62 })
    for (let i = 1; i < n; i++) {
      const gap = i % 6 === 0
      if (layers[i].hasMessages && layers[i].phys === 6) {
        // A new pass resets to the prelude. Only the message bank carries
        // information from the previous pass across this gap.
        arch(layers[i - 7], layers[i], 5.12, -0.18, true)
        arch(layers[i - 1], layers[i], 4.32, 0.18, true)
        continue
      }
      bundle(layers[i - 1], layers[i], gap ? 88 : 12, {
        alpha: gap ? 0.2 : 0.11,
        cross: gap ? 0.19 : 0.05,
        direct: true,
        spread: gap ? 0.14 : 0.02,
        hot: 0.16,
        spark: gap ? 0.16 : 0.06,
      })
    }
    bundle(layers[n - 1], output, 262, { alpha: 0.23, from: pink, to: gold, spread: 0.44, cross: 0.62 })
    bundle(output, end, 152, { alpha: 0.27, spread: 0.28, cross: 0.9 })
    label(start, 'Input', '', -1, { token: 'input', length: 45 })
    label(embed, 'Embedding', '', 1, { length: 31 })
    label(layers[2], 'Prelude (6)', '', 1, { length: 70 })
    label(layers[n / 2 - 1], 'Looped Core', '×' + loopPasses, 1, {
      length: 88,
      color: '#a999ff',
      id: 'stack',
      x: 0,
    })
    label(layers[n - 3], 'Coda (6)', '', 1, { length: 60 })
    label(output, 'LM head', '', 1, { length: 42 })
    const global = layers.filter(l => l.isGlobal)
    label(layers[Math.floor(n / 4) - 2], kinds.local.name, '×' + (n - global.length), -1, { length: 38 })
    label(global[Math.floor(global.length * 0.75) - 1], kinds.global.name, '×' + global.length, -1, {
      length: 38,
    })
    label(end, 'Next token', '', -1, { token: 'output', length: 45 })
  } else {
    const mix = plate('mix', -10.3, 0, 0, 4.55, 1.7, mint, { t: 0, src: 'attention' })
    const projections = ['q_proj', 'k_proj', 'v_proj', 'r_proj'].map((key, i) => {
      const p = plate(
        'projection-' + i,
        -7.12,
        (1.5 - i) * 1.58,
        0,
        1.22,
        2.06,
        blend(cyan, '#66bcff', i / 3),
        {
          rows: 16,
          cols: 16,
          t: 0.17,
          src: 'self_attn.' + key,
          secondary: ['self_attn.gate_proj', null, null, 'self_attn.sink_proj'][i],
        },
      )
      bundle(mix, p, 48, { spread: 0.2, alpha: 0.24 })
      return p
    })
    const attn = plate('attention', -4.15, 0, 0, 5.5, 2.13, info.isGlobal ? '#b587ff' : blue, {
      t: 0.32,
      src: 'attn_weights',
      rows: 24,
      cols: 16,
    })
    const out = plate('attnOut', -2.02, 0, 0, 4.9, 1.86, indigo, {
      t: 0.41,
      src: 'self_attn.o_proj',
      cols: 16,
      rows: 16,
    })
    for (const p of projections) bundle(p, attn, 46, { alpha: 0.26 })
    bundle(attn, out, 130, { cross: 0.29, alpha: 0.22 })
    const moe = plate('moeMix', 0.33, 0, 0, 4.92, 1.7, indigo, { t: 0.51, src: 'moe' })
    if (info.hasMessages) {
      const msg = plate('msggate', -9.26, 3.18, 0, 1.05, 1.54, '#ffba66', {
        t: 0.08,
        src: 'msg_bank_weights',
        rows: 4,
        cols: 2,
      })
      const bank = {
        id: 'bank',
        x: -11.38,
        y: 3.18,
        z: 0,
        h: 0.18,
        d: 0.22,
        w: 0.03,
        t: -0.04,
        color: messageColor,
      }
      nodes.push(bank)
      bead(bank, [bank.x, bank.y, 0], messageColor, 15, 0.78)
      bead(bank, [bank.x, bank.y, 0], messageColor, 5, 1.6)
      arch(bank, msg, 3.96, 0)
      for (const p of projections.slice(0, 3)) arch(msg, p, 3.85, 0.18)
      arch(msg, moe, 4.8, -0.14)
      label(msg, 'MsgGate', '', 1, { length: 34 })
    }
    const router = plate('router', 2.75, 0, 0, 4.5, 2.98, violet, {
      t: 0.64,
      src: 'router',
      rows: 8,
      cols: 16,
    })
    bundle(out, moe, 98, { alpha: 0.3, cross: 0.52 })
    bundle(moe, router, 98, { alpha: 0.25, cross: 0.42 })
    const collect = plate('collect', 10.3, 0, 0, 4.7, 1.9, gold, {
      t: 1,
      src: 'mlp_sconv',
      rows: 16,
      cols: 4,
    })
    const experts = []
    for (let i = 0; i < K; i++) {
      const x = i < 4 ? 5.7 : 7.69,
        y = (1.5 - (i % 4)) * 1.55,
        z = i < 4 ? 0.38 : -0.38
      const sheets = ['gate_proj', 'up_proj', 'down_proj'].map((key, j) =>
        plate('expert-' + i, x + (j - 1) * 0.27, y, z, 1.04, 1.37, blend(violet, pink, i / 7), {
          expert: i,
          rows: 4,
          cols: 2,
          opacity: j === 2 ? 1 : 0.73,
          t: 0.74 + 0.06 * j,
          src: 'mlp.switch_mlp.' + key,
        }),
      )
      experts.push(sheets[1])
      for (const input of sheets.slice(0, 2)) {
        bundle(router, input, 11, { alpha: 0.25, spread: 0.17 })
        bundle(input, sheets[2], 6, { alpha: 0.27 })
      }
      bundle(sheets[2], collect, 21, { alpha: 0.24 })
    }
    bypass(mix, moe, -1, 4, cyan, 4.7)
    bypass(moe, collect, 1, 4, violet, 4.85)
    label(mix, 'AttnRes', '', -1, { length: 43 })
    label(projections[0], 'Q · K · V · Rel', '', 1, { length: 68 })
    label(attn, layerName(layer, ex), '', -1, { length: 62 })
    label(out, 'Out · SConv4', '', 1, { length: 66 })
    label(moe, 'MLP AttnRes', '', -1, { length: 36 })
    label(router, 'Router', '128', 1, { length: 42 })
    label(experts[0], 'Experts', '×8', 1, { x: 6.55, length: 67 })
    label(collect, 'Merge', '', -1)
  }
  const graph = { nodes, plates, cables, labels, dots, mode, layer, info, visitCount: n, loopPasses }
  applySurgery(graph, opts)
  return graph
}

export function titleFor(id, visit = 1, ex) {
  // Accept the original (id, pass, visit) form as well.
  if (typeof visit === 'object') [visit, ex] = [ex ?? 1, visit]
  if (id.startsWith('layer-')) {
    const v = visitInfo(+id.slice(6), ex)
    return [v.phaseLabel, v.physLabel, layerName(v.visit, ex)].join(' · ')
  }
  if (id.startsWith('expert-')) {
    const slot = +id.slice(7)
    const expert = ex?.layers?.[visit - 1]?.ids[slot]
    return expert == null ? 'Routed expert · slot ' + (slot + 1) : 'Expert #' + expert
  }
  return {
    token: ex?.text ? 'Input token · ' + clean(ex.text) : 'Input token',
    next: ex?.choices ? 'Top prediction · ' + clean(ex.choices[0][1]) : 'Next token',
    stack: 'Looped core',
    embed: 'Token embedding',
    output: 'Language model head',
    mix: 'Block AttnRes',
    bank: 'Message bank',
    msggate: 'MsgGate',
    'projection-0': 'Q · Gate',
    'projection-1': 'K + SConv',
    'projection-2': 'V + SConv',
    'projection-3': 'Rel · Sink',
    attention: layerName(visit, ex) + ' · 24Q / 8KV',
    attnOut: 'Output projection · SConv4',
    moeMix: 'MLP AttnRes',
    router: 'Expert router',
    collect: 'MLP SConv4 · Residual merge',
  }[id]
}

export function surfaceData(p, pass, layer) {
  const info = pass.layers[(p.layer ?? layer) - 1]
  if (pass.surface) return pass.surface(p, info, layer)
  if (p.expert != null) {
    const samples = expertSamples(info, p.expert)
    return p.src.endsWith('down_proj') ? samples.down : p.src.endsWith('up_proj') ? samples.up : samples.gate
  }
  switch (p.src) {
    case 'embed':
      return pass.embed
    case 'output':
      return pass.output
    case 'layer':
      return p.expertInput ? info.moe : info.attention
    case 'attention':
    case 'attn_weights':
    case 'moe':
    case 'router':
      return info[p.src]
    case 'msg_bank_weights':
      return Float32Array.from(info.meta.msg_bank_weights?.flat() ?? new Array(8).fill(0))
    default: {
      const crop = key => matrixCrop(key, visitInfo(layer, pass))?.values
      const values = crop(p.src)
      if (!p.secondary) return values
      // Split the two paired projection plates into equal top and bottom halves.
      const pair = new Float32Array(values.length)
      pair.set(values.subarray(0, pair.length / 2))
      pair.set(crop(p.secondary).subarray(0, pair.length / 2), pair.length / 2)
      return pair
    }
  }
}
