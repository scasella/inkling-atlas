import { f16BitsToF32 } from './safetensors_opfs.js'
import { D, E, K, H_Q, visitInfo } from '../model.js'
import { dot, halfBits, integer } from './overlay.js'

export const FORMAT = 'inkling-atlas-v1'
const norm = a => Math.sqrt(dot(a, a))
const sum = a => a.reduce((s, x) => s + x, 0)
const entropy = a => a.reduce((s, x) => s - x * Math.log(Math.max(x, 1e-30)), 0)
const kl = (p, q) =>
  Math.max(
    0,
    p.reduce((s, x, i) => s + x * (Math.log(x) - Math.log(q[i])), 0),
  )

export function distribution(logits, decode, n) {
  const ids = []
  for (let i = 0; i < logits.length; i++) {
    if (ids.length === n && logits[ids[n - 1]] >= logits[i]) continue
    let j = ids.length
    while (j && logits[ids[j - 1]] < logits[i]) j--
    ids.splice(j, 0, i)
    if (ids.length > n) ids.pop()
  }
  const peak = logits[ids[0]]
  const prob = Float64Array.from(logits, x => Math.exp(x - peak))
  const total = sum(prob)
  for (let j = 0; j < prob.length; j++) prob[j] /= total
  return { prob, peak, choices: ids.map(id => [id, decode(id), prob[id], logits[id]]) }
}

function divergence(x, ref) {
  if (!ref) return 0
  let sq = 0
  for (let i = 0; i < x.length; i++) sq += (x[i] - ref[i]) ** 2
  return Math.sqrt(sq) / Math.max(norm(ref), 1e-12)
}

function metadata(v, i, recording, base) {
  const { phys, passIdx, isGlobal } = visitInfo(i + 1, recording)
  const match = phys < 6 ? phys : phys >= 18 ? phys + 24 : phys + Math.min(2, passIdx - 1) * 12
  const total = Math.max(sum(v.router), 1e-30)
  const meta = {
    visit: i,
    phys,
    pass_idx: passIdx,
    global: isGlobal,
    attn_norm: norm(v.attention),
    moe_norm: norm(v.moe),
    router_entropy: entropy(Float64Array.from(v.router, x => x / total)),
    divergence: divergence(v.state, base?.[match]),
  }
  for (const key of [
    'attn_res_weights',
    'mlp_res_weights',
    'msg_bank_weights',
    'msg_norms',
    'msg_forget',
    'msg_gain',
    'msg_overwrite',
  ])
    meta[key] = v[key] ?? null
  return meta
}

function jaccard(visits, loops) {
  const passes = Array.from({ length: loops }, (_, p) =>
    visits.slice(6 + 12 * p, 18 + 12 * p).map(v => new Set(v.ids)),
  )
  return passes.map(a =>
    passes.map(
      b =>
        a.reduce((s, set, i) => {
          const both = [...set].filter(id => b[i].has(id)).length
          return s + both / (set.size + b[i].size - both)
        }, 0) / 12,
    ),
  )
}

function words(tokens, n) {
  return tokens * (3 * D + n * (2 * D + 2 * K + E + H_Q + 24 * K)) + (n * H_Q * tokens * (tokens + 1)) / 2
}
function base64(bytes) {
  if (bytes.toBase64) return bytes.toBase64()
  let text = ''
  for (let i = 0; i < bytes.length; i += 24576)
    text += btoa(String.fromCharCode(...bytes.subarray(i, i + 24576)))
  return text
}

// Distribute the tiny FP16 rounding remainder to a representable share.
// This keeps the toy's four extra (idle) slots exactly zero.
function toyShares(scores) {
  const half = x => f16BitsToF32(halfBits(x))
  const shares = Array.from(scores, half)
  const delta = 1 - sum(shares)
  for (let i = 0; i < shares.length; i++) {
    const v = shares[i] + delta
    if (v >= 0 && v <= 1 && half(v) === v) {
      shares[i] = v
      return shares
    }
  }
  // Extremely imbalanced routes can cross a half exponent boundary.
  let cumulative = 0,
    assigned = 0
  return Array.from(scores, x => {
    cumulative += x
    const end = Math.round(2048 * cumulative)
    const value = (end - assigned) / 2048
    assigned = end
    return value
  })
}

// The recording format has fixed dimensions. Only this export boundary
// expands small checkpoints. Inference and cached neuron inputs stay native.
export class TraceWriter {
  constructor(total, n) {
    const capacity = words(total, n)
    if (!total || capacity * 2 > 128 * 1024 ** 2)
      throw Error('Enter a nonempty prompt with a trace under 128 MiB')
    this.data = typeof Float16Array === 'function' ? new Float16Array(capacity) : new Uint16Array(capacity)
    this.cursor = 0
  }
  put(values, width = values.length) {
    if (values.length > width) throw Error('Unsupported Atlas dimension')
    if (this.data instanceof Uint16Array) {
      for (let i = 0; i < values.length; i++) this.data[this.cursor + i] = halfBits(values[i])
    } else this.data.set(values, this.cursor)
    this.cursor += width
  }
  append(trace, t) {
    const offset = this.cursor
    this.put(trace.embed, D)
    for (const v of trace.visits) {
      this.put(v.attention, D)
      this.put(v.moe, D)
      const ids = Array.from(v.ids)
      // Prefer unused Atlas IDs so padding never reintroduces a banned toy expert.
      for (let i = v.router.length; ids.length < K; i++) if (!ids.includes(i % E)) ids.push(i % E)
      this.put(ids)
      this.put(v.scores.length === K ? v.scores : toyShares(v.scores), K)
      this.put(v.router, E)
      this.put(v.attn_weights, H_Q * t)
      this.put(v.sinks)
      for (let i = v.sinks.length; i < H_Q; i++) this.put([1])
      this.put(v.samples, K * 24)
    }
    this.put(trace.output, D)
    this.put(trace.winningRow, D)
    return offset
  }
  finish() {
    const bits = new Uint16Array(this.data.buffer, 0, this.cursor)
    for (let i = 0; i < bits.length; i++)
      if ((bits[i] & 0x7c00) === 0x7c00) throw Error('Trace exceeds FP16 range')
    return base64(new Uint8Array(bits.buffer, 0, this.cursor * 2))
  }
}

export async function collect(
  backend,
  { prompt, tokens = 0, loop_passes = 3, hooks = {}, chat_mode = false },
  baseline,
  onProgress,
  signal,
  summaryOnly = false,
) {
  const { engine: e, modelId } = backend
  const { ids, texts } = backend.tokenize(prompt, chat_mode)
  const n = ids.length,
    total = n + tokens
  const indices = e._getScheduleForPasses(loop_passes).map(v => v.li)
  if (words(total, indices.length) * 2 > 128 * 1024 ** 2)
    throw Error('Trace exceeds 128 MiB. Reduce prompt length or loop passes.')
  const writer = summaryOnly ? null : new TraceWriter(total, indices.length)
  const preparedHooks = e.prepareHooks(loop_passes, hooks)
  const steps = [],
    states = [],
    choices = [],
    preNormRms = [],
    neurons = []
  const recording = {
    format: FORMAT,
    model_id: modelId,
    prompt,
    chat_mode,
    count: n,
    loop_passes,
    layer_indices: indices,
    edits_applied: { hooks, weight_edits: e.weights.edits },
    steps,
  }
  const decode = id => backend.decode(id)
  let prob
  e.resetCaches()
  onProgress?.(0, total)
  for (let i = 0; i < total; i++) {
    signal?.throwIfAborted()
    const id = ids[i]
    const { nextToken, trace } = await e.forwardToken(id, {
      numPasses: loop_passes,
      captureTrace: true,
      preparedHooks,
    })
    signal?.throwIfAborted()
    const logits = trace.pass_lens.at(-1).logits
    const dist = distribution(logits, decode, 10)
    prob = dist.prob
    states.push(trace.visits.map(v => v.state))
    choices.push(dist.choices)
    if (!summaryOnly) {
      const j = baseline ? Math.min(i, baseline.states.length - 1) : i
      const visit_meta = trace.visits.map((v, idx) => metadata(v, idx, recording, baseline?.states[j]))
      let prev
      const pass_lens = trace.pass_lens.map(({ visit, logits }, p) => {
        const head = p === loop_passes + 1 ? dist : distribution(logits, decode, 5)
        const label = !p ? 'Prelude' : p === loop_passes + 1 ? 'Coda' : 'Core ' + p
        const lens = {
          label,
          pass_idx: p,
          visit,
          choices: head.choices.slice(0, 5),
          entropy: entropy(head.prob),
          kl_from_prev: prev ? kl(head.prob, prev) : null,
        }
        prev = head.prob
        return lens
      })
      const partition = [0.5, 1, 1.5, 2].map(t =>
        logits.reduce((s, x) => s + Math.exp((x - dist.peak) / t), 0),
      )
      const offset = writer.append(trace, i + 1)
      steps.push({
        id,
        text: texts?.[i] ?? decode(id),
        choices: dist.choices,
        baseline_choices: baseline?.choices[j] ?? dist.choices,
        partition,
        pass_lens,
        visit_meta,
        offset,
      })
      preNormRms.push(trace.preNormRms)
      neurons.push(trace.visits.map(({ moe, ids, scores }) => ({ moe, ids, scores })))
    }
    onProgress?.(i + 1, total)
    if (i >= n && id === e.config.eos_token_id) break
    if (i >= n - 1) ids.push(nextToken)
  }
  const summary = { states, choices, prob }
  if (summaryOnly) return { summary }
  if (baseline) steps.at(-1).baseline_choices = baseline.choices.at(-1)
  const metrics = {
    kl_vs_baseline: baseline ? kl(prob, baseline.prob) : 0,
    top1_flipped: !!baseline && baseline.choices.at(-1)[0][0] !== choices.at(-1)[0][0],
    loop_jaccard: jaccard(neurons.at(-1), loop_passes),
    visit_divergence: steps.at(-1).visit_meta.map(m => m.divergence),
    peak_metal_gb: e.getMemoryReport().active_webgpu_buffer_gib,
  }
  recording.metrics = metrics
  recording.values = writer.finish()
  return {
    recording,
    metrics,
    summary,
    neuronTrace: { indices, neurons, preNormRms, choices, hooks: preparedHooks },
  }
}

export async function inspectNeurons(
  e,
  trace,
  {
    visit,
    token_idx,
    expert_id,
    top_k = 24,
    sort_by = 'abs_hidden',
    query = null,
    target_id = null,
    foil_id = null,
    include_experts = false,
  },
  decode = id => e.tokenizer?.decode([id]) ?? String(id),
) {
  if (!trace) throw Error('Run a live trace before inspecting neurons')
  const { intermediate_size: width, hidden_size: D } = e.textCfg
  integer(visit, 0, trace.indices.length - 1, 'visit')
  integer(token_idx, 0, trace.neurons.length - 1, 'token')
  integer(top_k, 1, Math.max(128, width), 'top_k')
  if (query != null) integer(query, 0, width - 1, 'neuron')
  const { ids, scores, moe } = trace.neurons[token_idx][visit]
  const phys = trace.indices[visit],
    lab = e.weights
  integer(expert_id, 0, e.textCfg.n_routed_experts - 1, 'expert')
  if (typeof include_experts !== 'boolean') throw Error('Invalid expert scoring flag')
  target_id ??= trace.choices[token_idx][0][0]
  const head = lab.target('lm_head')
  const row = id => {
    integer(id, 0, (e.textCfg.unpadded_vocab_size || head.N) - 1, 'vocabulary ID')
    return lab.rows(head, id, id + 1)
  }
  const positive = await row(target_id),
    negative = foil_id == null ? null : await row(foil_id)
  const weights = await lab.rows(lab.target('norm'))
  const direction = Float64Array.from(
    positive,
    (x, i) => ((x - (negative?.[i] ?? 0)) * weights[i]) / trace.preNormRms[token_idx],
  )
  async function score(expert) {
    const rank = ids.indexOf(expert),
      share = rank < 0 ? 0 : scores[rank]
    const edits = trace.hooks[visit].h.neuron_edits?.[expert] ?? {}
    const target = name => lab.target('layers.' + phys + '.mlp.switch_mlp.' + name + '_proj', expert)
    const { norms, projection } = await lab.projectDown(target('down'), direction)
    const gateRows = await lab.rows(target('gate')),
      upRows = await lab.rows(target('up'))
    let total = 0
    const rows = Array.from({ length: width }, (_, index) => {
      const gate = dot(gateRows, moe, index * D),
        up = dot(upRows, moe, index * D)
      const hidden_raw = ((4 * Math.tanh(gate / 4)) / (1 + Math.exp(-gate))) * 25 * Math.tanh(up / 25)
      const edit = edits[index] ?? null
      const hidden = edit?.clamp ?? hidden_raw * (edit?.scale ?? 1) + (edit?.bias ?? 0)
      const down_norm = norms[index],
        dla_unit = hidden * projection[index]
      const dla = dla_unit * (rank < 0 ? 1 : share)
      total += dla
      return {
        index,
        gate,
        up,
        hidden_raw,
        hidden,
        edit,
        down_norm,
        contrib: Math.abs(hidden) * down_norm,
        dla,
        dla_unit,
      }
    })
    return { rows, edits, rank, summary: { expert_id: expert, routing_share: share, dla: total } }
  }
  const sort = {
    dla_abs: a => -Math.abs(a.dla),
    dla_pos: a => -a.dla,
    dla_neg: a => a.dla,
    abs_hidden: a => -Math.abs(a.hidden),
    hidden: a => -a.hidden,
    neg_hidden: a => a.hidden,
    index: a => a.index,
    contrib: a => -a.contrib,
  }
  if (!Object.hasOwn(sort, sort_by)) throw Error('Invalid neuron ordering')
  const { rank, rows, edits, summary } = await score(expert_id)
  const expert_dla_all = include_experts ? [] : null
  if (include_experts) {
    // Decode one expert at a time to bound peak memory on smaller adapters.
    for (const id of ids) expert_dla_all.push(id === expert_id ? summary : (await score(id)).summary)
  }
  const vals = rows.map(r => r.hidden),
    magnitudes = vals.map(Math.abs)
  const order = sort[sort_by]
  const neurons = rows
    .slice()
    .sort((a, b) => order(a) - order(b))
    .slice(0, top_k)
  if (query != null && !neurons.includes(rows[query])) neurons.push(rows[query])
  return {
    visit,
    phys,
    token_idx,
    expert_id,
    pass_idx: visit < 6 ? 0 : 1 + Math.floor((visit - 6) / 12),
    width,
    sort_by,
    target_id,
    target_text: decode(target_id),
    foil_id,
    foil_text: foil_id == null ? null : decode(foil_id),
    expert_dla: summary.dla,
    expert_dla_all,
    is_routed: rank >= 0,
    route_rank: rank < 0 ? null : rank,
    routing_share: rank < 0 ? 0 : scores[rank],
    stats: {
      l2_norm: norm(vals),
      max_abs: Math.max(...magnitudes),
      max_val: Math.max(...vals),
      min_val: Math.min(...vals),
      active_gt_01: magnitudes.filter(x => x > 0.1).length,
      active_edits: Object.keys(edits).length,
    },
    neurons,
    edited_neurons: rows.filter(r => r.edit),
  }
}
