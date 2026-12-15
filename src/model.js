import { inflateSync } from 'fflate'
import config from '../data/config.json' with { type: 'json' }
import shapes from '../data/shapes.json' with { type: 'json' }
import crops from '../data/crops.json' with { type: 'json' }
import fox from '../data/fox.json' with { type: 'json' }
import nhop from '../data/nhop.json' with { type: 'json' }
import math from '../data/math.json' with { type: 'json' }
import drift from '../data/drift.json' with { type: 'json' }

export { config, shapes, crops }
export const model = config.text_config
export const examples = { fox, nhop, math, drift }
export const D = model.hidden_size
export const PHYS_LAYERS = model.num_hidden_layers
export const CORE_START = model.loop_config.core_start
export const CORE_END = model.loop_config.core_end
export const DEFAULT_LOOPS = model.loop_config.num_passes
export const VOCAB = model.vocab_size
export const UNPADDED_VOCAB = model.unpadded_vocab_size
export const E = model.n_routed_experts
export const K = model.num_experts_per_tok
export const H_Q = model.num_attention_heads
export const H_KV = model.num_key_value_heads
export const WIDTH = model.intermediate_size
export const NAMES = {
  fox: 'Familiar phrase',
  nhop: 'Multi-hop lookup',
  math: 'Looped arithmetic',
  drift: 'Sycophancy & drift',
  custom: 'Custom recording',
}
const span = CORE_END - CORE_START
const lengthFor = loops => PHYS_LAYERS + span * (loops - 1)
export const N = lengthFor(DEFAULT_LOOPS)
export const visitCount = ex => ex?.layer_indices?.length ?? lengthFor(ex?.loop_passes ?? DEFAULT_LOOPS)
export const stagesCount = ex => 2 * visitCount(ex) + 2
export const finalStage = ex => stagesCount(ex) - 1

// UI visits start at one. Trace offsets, physical layers and hook keys start at zero.
export function visitInfo(visit, ex) {
  const idx = visit - 1
  const n = visitCount(ex)
  const coda = n - (PHYS_LAYERS - CORE_END)
  const phys =
    ex?.layer_indices?.[idx] ??
    (idx < CORE_START ? idx : idx >= coda ? CORE_END + idx - coda : CORE_START + ((idx - CORE_START) % span))
  const isCore = phys >= CORE_START && phys < CORE_END
  const phase = isCore ? 'core' : phys < CORE_START ? 'prelude' : 'coda'
  const passIdx = idx < CORE_START ? 0 : 1 + Math.floor((idx - CORE_START) / span)
  const phaseLabel = isCore ? 'Pass ' + passIdx : phase === 'prelude' ? 'Prelude' : 'Coda'
  return {
    visit,
    idx,
    phys,
    physLabel: 'L' + two(phys + 1),
    passIdx,
    phase,
    phaseLabel,
    isGlobal: (phys + 1) % 6 === 0,
    isCore,
    hasMessages: isCore && passIdx >= 2,
  }
}

export const sparse = (visit, ex) => visitInfo(visit, ex).isGlobal
export const layerName = (visit, ex) => (sparse(visit, ex) ? 'Global Sink' : 'Local SWA')
export const num = n => n?.toLocaleString('en-US') ?? '—'
export const short = (n, precision = 2) => {
  for (const [d, unit] of [
    [1e9, 'B'],
    [1e6, 'M'],
    [1e3, 'K'],
  ]) {
    if (Math.abs(n) >= d) return +(n / d).toFixed(precision) + unit
  }
  return String(n)
}
export function bytes(n) {
  const unit = Math.max(0, Math.min(3, Math.floor(Math.log10(n || 1) / 3)))
  return +(n / 1000 ** unit).toFixed(2) + ' ' + ['B', 'kB', 'MB', 'GB'][unit]
}
export const two = n => String(n).padStart(2, '0')
export const pct = n =>
  n > 0 && n < 0.001 ? '<0.1%' : n < 1 && n > 0.9995 ? '>99.9%' : (n * 100).toFixed(1) + '%'
export const clean = t => t.replaceAll('\n', '↵').trim() || '␣'
export const parts = t => t.replaceAll(' ', '␣').replaceAll('\n', '↵')
export const esc = txt =>
  String(txt)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;')
export const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x))

// Decode on demand. Unopened examples stay in the HTML as base64 data, or load from bins/*.z in web builds.
const cache = new Map()
const pendingBins = new Map()
export function hasBinary(key) {
  return (
    cache.has(key) ||
    Boolean(globalThis.__ATLAS_BINS__?.[key]) ||
    (typeof document !== 'undefined' && Boolean(document.getElementById('bin-' + key)))
  )
}
export async function ensureBinary(key) {
  if (hasBinary(key)) return binary(key)
  let task = pendingBins.get(key)
  if (!task) {
    task = fetch('bins/' + key + '.z')
      .then(res => {
        if (!res.ok) throw new Error('Failed to load recording data for ' + key + ' (' + res.status + ')')
        return res.arrayBuffer()
      })
      .then(buf => {
        const values = unpack(new Uint8Array(buf))
        cache.set(key, values)
        return values
      })
      .finally(() => pendingBins.delete(key))
    pendingBins.set(key, task)
  }
  return task
}
function binary(key) {
  if (!cache.has(key)) {
    const pre = globalThis.__ATLAS_BINS__?.[key]
    if (pre) {
      cache.set(key, unpack(pre))
      delete globalThis.__ATLAS_BINS__[key]
    } else {
      const text = document.getElementById('bin-' + key).textContent
      const bytes = Uint8Array.fromBase64 ? Uint8Array.fromBase64(text) : decodeBase64(text)
      cache.set(key, unpack(bytes))
    }
  }
  return cache.get(key)
}
function decodeBase64(text) {
  const bytes = atob(text)
  const array = new Uint8Array(bytes.length)
  for (let i = 0; i < bytes.length; i++) array[i] = bytes.charCodeAt(i)
  return array
}
export function unpack(bytes) {
  const planar = inflateSync(bytes)
  const raw = new Uint8Array(planar.length)
  for (let i = 0; i < raw.length / 2; i++) {
    raw[2 * i] = planar[i]
    raw[2 * i + 1] = planar[i + raw.length / 2]
  }
  return decodeHalf(raw)
}
export function decodeHalf(bytes) {
  if (bytes.byteLength % 2) throw new Error('Truncated FP16 data')
  const halves = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const values = new Float32Array(bytes.byteLength / 2)
  const lut = new Float32Array(65536)
  for (let i = 0; i < lut.length; ++i) {
    const e = (i >> 10) & 31,
      f = i & 1023
    const m = !e ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15)
    lut[i] = i & 32768 ? -m : m
  }
  for (let i = 0; i < values.length; ++i) values[i] = lut[halves.getUint16(2 * i, true)]
  return values
}

export function readPass(key, index, values = binary(key), source = examples[key]) {
  const step = source.steps[index]
  let offset = step.offset
  const next = n => values.subarray(offset, (offset += n))
  const embed = next(D)
  const layers = Array.from({ length: visitCount(source) }, (_, i) => ({
    attention: next(D),
    moe: next(D),
    ids: next(K),
    scores: next(K),
    router: next(E),
    attn_weights: next(H_Q * (index + 1)),
    sinks: next(H_Q),
    samples: next(K * 3 * 8),
    meta: step.visit_meta[i],
  }))
  const output = next(D),
    winningRow = next(D)
  const end = source.steps[index + 1]?.offset ?? values.length
  if (offset !== end || end > values.length) throw new Error('Invalid recording length for ' + key)
  const { loop_passes, layer_indices, metrics, edits_applied } = source
  return {
    ...step,
    index,
    embed,
    layers,
    output,
    winningRow,
    loop_passes,
    layer_indices,
    metrics,
    edits_applied,
  }
}

export function expertSamples(info, rank) {
  const offset = 24 * rank
  const part = i => info.samples.subarray(offset + i, offset + i + 8)
  return { gate: part(0), up: part(8), down: part(16) }
}

export const projectionKeys = () => ({ query: 'self_attn.q_proj', router: 'mlp.gate_weight' })

// Pass a zero-based physical index or a visitInfo result. With an explicit
// fourth argument a numeric selector is a one-based visit in that recording.
export function matrixCrop(key, visitOrPhys, data = binary('crops'), ex) {
  const phys = visitOrPhys?.phys ?? (ex ? visitInfo(visitOrPhys, ex).phys : visitOrPhys)
  const name = Object.hasOwn(crops, key) ? key : 'layers.' + phys + '.' + key
  const location = crops[name]
  if (!location) return null
  const [i, rows, cols] = location
  return { rows, cols, values: data.subarray(i, i + rows * cols) }
}

export const STAGES = 2 * N + 2
export const FINAL = STAGES - 1
export const A = layer => 2 * layer - 1
export const M = layer => 2 * layer
export const maxTick = example => example.steps.length * stagesCount(example) - 1
export function position(tick, example) {
  const stages = stagesCount(example),
    final = stages - 1
  const bounded = clamp(tick, 0, maxTick(example))
  const index = Math.floor(bounded / stages)
  const stage = Math.floor(bounded % stages)
  const layer = clamp(Math.ceil(stage / 2), 1, visitCount(example))
  const kind = stage === 0 ? 'embed' : stage === final ? 'output' : stage % 2 ? 'attention' : 'moe'
  return { index, stage, layer, kind, fraction: Math.min(1, (bounded % stages) / final) }
}
export function advance(tick, example, unit, dir) {
  const stages = stagesCount(example),
    final = stages - 1
  const { index, stage, layer } = position(tick, example)
  let target = Math.floor(tick) + dir
  if (unit === 'token') {
    target = (index + dir) * stages
    if (index === 0 && dir < 0) target = 0
  }
  if (unit === 'word') {
    // Match the visible, space-delimited words in the English recordings.
    // Punctuation stays on its word and the prompt is always a separate stop.
    const stops = example.steps.flatMap((s, i) => {
      const next = example.steps[i + 1]
      return !next || i + 1 === example.count || /^\s/u.test(next.text) || /\s$/u.test(s.text) ? [i] : []
    })
    const to = dir > 0 ? stops.find(i => i > index) : stops.reverse().find(i => i < index)
    if (to == null) return dir > 0 ? maxTick(example) : 0
    target = to * stages
  }
  if (unit === 'layer') {
    let jump
    if (dir > 0) jump = stage === 0 ? A(1) : stage === final ? stages : A(layer + 1)
    else jump = stage === 0 ? -1 : stage === final ? A(visitCount(example)) : layer === 1 ? 0 : A(layer - 1)
    target = index * stages + jump
  }
  return clamp(target, 0, maxTick(example))
}
export function vectorFor(pass, stage) {
  if (stage === 0) return pass.embed
  if (stage === 2 * pass.layers.length + 1) return pass.output
  const layer = pass.layers[Math.floor((stage - 1) / 2)]
  return stage % 2 ? layer.attention : layer.moe
}
export function stageName(stage, ex) {
  if (!stage) return 'Token embedding'
  if (stage === finalStage(ex)) return 'Final readout'
  const v = Math.ceil(stage / 2)
  const { phaseLabel, physLabel } = visitInfo(v, ex)
  return [phaseLabel, physLabel, stage % 2 ? layerName(v, ex) : 'Expert input'].join(' · ')
}

export const product = dims => dims.reduce((a, b) => a * b, 1)
export const sum = nums => nums.reduce((a, b) => a + b, 0)
const tensors = Object.entries(shapes).map(([key, dims]) => [key, product(dims)])
export const count = (prefix = '') => sum(tensors.map(([key, n]) => (key.startsWith(prefix) ? n : 0)))

// Auxiliary tensors are separate from the 717 canonical text tensors. These
// dimensions follow the GT-MLX vision_tower and mtp.safetensors headers.
function auxiliaryCounts() {
  const v = config.vision_config,
    h = v.hidden_size
  const embedding = h * (3 * v.native_patch_size ** 2 + v.posemb_grid_size ** 2 + 4)
  const block = (4 + 2 * v.mlp_ratio) * h * h + (11 + v.mlp_ratio) * h
  const vision =
    embedding + v.num_hidden_layers * block + v.projection_hidden_dim * (v.adapter_merge_size ** 2 * h + D)
  const m = config.mtp_config,
    r = m.markov_rank
  // Q/O, two sets of K/V (context and draft), SwiGLU and six norms.
  const draft =
    D * m.head_dim * (2 * m.num_attention_heads + 4 * m.num_key_value_heads) +
    3 * D * m.intermediate_size +
    3 * D +
    3 * m.head_dim
  const markov = VOCAB * r + 3 * r * (2 * D + 2 * r + 1) + D * r + 2 * D
  const mtp = m.target_layer_ids.length ** 2 + 2 * D + m.num_hidden_layers * draft + markov
  return { vision, mtp }
}
export const stats = (() => {
  const groups = {
    routed: 0,
    routers: 0,
    localAttn: 0,
    globalAttn: 0,
    attnRes: 0,
    recurrence: 0,
    sconv: 0,
    tokens: 0,
    norms: 0,
  }
  let fixed = 0,
    repeated = 0
  for (const [key, n] of tensors) {
    const phys = Number(key.match(/^layers\.(\d+)\./)?.[1])
    let group
    if (key === 'message_queries' || key.includes('.controllers.')) group = 'recurrence'
    else if (key.includes('.switch_mlp.')) group = 'routed'
    else if (key.includes('.mlp.')) group = 'routers'
    else if (key.includes('sconv')) group = 'sconv'
    else if (key.includes('.self_attn.')) group = (phys + 1) % 6 === 0 ? 'globalAttn' : 'localAttn'
    else if (key.endsWith('_input.query')) group = 'attnRes'
    else if (key === 'lm_head' || key === 'embed_tokens') group = 'tokens'
    else group = 'norms'
    groups[group] += n
    if (group === 'recurrence') continue
    const active = group === 'routed' ? (n * K) / E : n
    if (phys >= CORE_START && phys < CORE_END) repeated += active
    else fixed += active
  }
  const core = sum(Object.values(groups))
  const { vision, mtp } = auxiliaryCounts()
  // Count both vocabulary tables once, charge reused weights per visit,
  // and only charge the message bank after the initial core pass.
  const activeForLoops = (L = DEFAULT_LOOPS) => fixed + L * repeated + (L - 1) * groups.recurrence
  return {
    ...groups,
    expert: groups.routed / PHYS_LAYERS / E,
    routedUsed: (groups.routed * K) / E,
    core,
    vision,
    mtp,
    total: core + vision + mtp,
    activeForLoops,
  }
})()

// Validate before replacing either half of the current custom recording.
export function installRecording(data) {
  const invalid = () => {
    throw new Error('Please choose a compatible Inkling Atlas (.inkling.json) recording.')
  }
  const integer = (x, max) => Number.isInteger(x) && x >= 0 && x < max
  const sized = (a, n) => Array.isArray(a) && a.length === n
  const probability = x => Number.isFinite(x) && x >= 0 && x <= 1
  const choices = (items, n) =>
    sized(items, n) &&
    items.every(
      c =>
        sized(c, 4) &&
        integer(c[0], VOCAB) &&
        typeof c[1] === 'string' &&
        probability(c[2]) &&
        Number.isFinite(c[3]),
    )
  if (
    data?.format !== 'inkling-atlas-v1' ||
    typeof data.prompt !== 'string' ||
    (data.chat_mode !== undefined && typeof data.chat_mode !== 'boolean') ||
    !integer(data.loop_passes, 10) ||
    !data.loop_passes ||
    !integer(data.count, Infinity) ||
    !data.count ||
    !Array.isArray(data.steps) ||
    data.steps.length < data.count ||
    data.steps.length > data.count + 16 ||
    typeof data.values !== 'string'
  )
    invalid()
  const n = lengthFor(data.loop_passes)
  const canonical = { loop_passes: data.loop_passes }
  if (
    !sized(data.layer_indices, n) ||
    !data.layer_indices.every((p, i) => p === visitInfo(i + 1, canonical).phys) ||
    !sized(data.metrics?.visit_divergence, n) ||
    !data.metrics.visit_divergence.every(Number.isFinite)
  )
    invalid()
  let expected = 0
  for (const [i, s] of data.steps.entries()) {
    if (
      !integer(s?.id, VOCAB) ||
      typeof s.text !== 'string' ||
      s.offset !== expected ||
      !choices(s.choices, 10) ||
      !choices(s.baseline_choices, 10) ||
      !sized(s.partition, 4) ||
      !s.partition.every(Number.isFinite) ||
      !sized(s.pass_lens, data.loop_passes + 2) ||
      !s.pass_lens.every((p, j) => p?.pass_idx === j && choices(p.choices, 5)) ||
      !sized(s.visit_meta, n) ||
      !s.visit_meta.every(
        (m, j) =>
          m?.visit === j &&
          m.phys === data.layer_indices[j] &&
          m.pass_idx === visitInfo(j + 1, data).passIdx &&
          Number.isFinite(m.divergence) &&
          (m.msg_bank_weights == null ||
            (sized(m.msg_bank_weights, 4) &&
              m.msg_bank_weights.every(pair => sized(pair, 2) && pair.every(probability)))),
      )
    )
      invalid()
    expected += 3 * D + n * (2 * D + 2 * K + E + H_Q * (i + 2) + K * 3 * 8)
  }
  if (expected * 2 > 128 * 1024 ** 2 || data.values.length !== 4 * Math.ceil((expected * 2) / 3)) invalid()
  let bytes
  try {
    bytes = Uint8Array.fromBase64 ? Uint8Array.fromBase64(data.values) : decodeBase64(data.values)
  } catch {
    invalid()
  }
  if (bytes.length !== expected * 2) invalid()
  const values = decodeHalf(bytes)
  if (!values.every(Number.isFinite)) invalid()
  for (const i of data.steps.keys()) {
    for (const l of readPass('custom', i, values, data).layers) {
      if (
        !l.ids.every(x => integer(x, E)) ||
        new Set(l.ids).size !== K ||
        !l.scores.every(probability) ||
        Math.abs(sum(l.scores) - 1) > 0.003 ||
        !l.router.every(probability) ||
        !l.attn_weights.every(probability) ||
        !l.sinks.every(probability)
      )
        invalid()
    }
  }
  examples.custom = data
  cache.set('custom', values)
  return data
}
