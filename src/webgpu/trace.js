import { resolveHook } from '../hooks.js'
import { integer, finite } from './overlay.js'

export const channels = ['attn', 'k', 'v', 'mlp']
export function resolveSchedule(tc, schedule, hooks) {
  const indexKey = key => {
    if (!/^(0|[1-9]\d*)$/.test(key)) throw Error('Invalid hook index')
    return Number(key)
  }
  const limits = { visits: 120, layers: 24, passes: 11 }
  const E = tc.n_routed_experts,
    K = tc.num_experts_per_tok,
    H = tc.num_attention_heads,
    D = tc.hidden_size
  const limitsByMap = { expert_scales: E, head_scales: H, steering_coords: D, msg_channel_scales: 4 }
  const map = v => v && typeof v === 'object' && !Array.isArray(v)
  if (!map(hooks)) throw Error('Expected hooks')
  for (const [scope, group] of Object.entries(hooks)) {
    if (!Object.hasOwn(limits, scope) || !map(group)) throw Error('Invalid hook group')
    for (const [id, values] of Object.entries(group)) {
      integer(indexKey(id), 0, limits[scope] - 1, scope)
      if (!map(values)) throw Error('Expected visit hooks')
      for (const [key, value] of Object.entries(values)) {
        if (key === 'skip' && typeof value === 'boolean') continue
        if (key === 'route_temp' && finite(value) > 0) continue
        if (key === 'msg_bank_mid_weight' && (value == null || (finite(value) >= 0 && value <= 1))) continue
        if (['attn_scale', 'moe_scale', 'msg_scale', 'forget_scale', 'gain_scale', 'sink_bias'].includes(key))
          finite(value)
        else if (['pin_experts', 'ban_experts'].includes(key) && Array.isArray(value))
          value.forEach(i => integer(i, 0, E - 1, key))
        else if (Object.hasOwn(limitsByMap, key) && map(value)) {
          for (const [i, v] of Object.entries(value)) {
            integer(
              key === 'msg_channel_scales' ? channels.indexOf(i) : indexKey(i),
              0,
              limitsByMap[key] - 1,
              key,
            )
            finite(v)
          }
        } else if (key === 'neuron_edits' && map(value)) {
          for (const [expert, neurons] of Object.entries(value)) {
            integer(indexKey(expert), 0, E - 1, 'expert')
            if (!map(neurons) || !Object.keys(neurons).length) throw Error('Expected neuron map')
            for (const [n, spec] of Object.entries(neurons)) {
              integer(indexKey(n), 0, tc.intermediate_size - 1, 'neuron')
              if (!map(spec) || !Object.keys(spec).length) throw Error('Expected neuron edit')
              for (const [k, v] of Object.entries(spec)) {
                if (!['clamp', 'scale', 'bias'].includes(k)) throw Error('Invalid neuron edit')
                finite(v)
              }
            }
          }
        } else throw Error('Invalid hook ' + key)
      }
    }
  }
  // Store sparse edits once per forward sequence, including a distinct
  // routing table for each visit. Offset zero means no router overrides.
  const data = [0]
  const visits = schedule.map(({ li }, idx) => {
    const passIdx = idx < 6 ? 0 : 1 + Math.floor((idx - 6) / 12)
    const h = resolveHook(hooks, { idx, phys: li, passIdx })
    let routeOffset = 0
    if (h.pin_experts || h.ban_experts || h.expert_scales) {
      if (h.ban_experts?.length > E - K || h.pin_experts?.length > K)
        throw Error('Too many pins or bans for this router')
      routeOffset = data.length
      const bias = new Float32Array(E)
      h.pin_experts?.forEach(i => (bias[i] = 100))
      h.ban_experts?.forEach(i => (bias[i] = -1e9))
      data.push(...bias)
      for (let e = 0; e < E; e++) data.push(h.expert_scales?.[e] ?? 1)
    }
    const steerOffset = data.length
    for (const [dim, delta] of Object.entries(h.steering_coords ?? {})) data.push(+dim, delta)
    const steerCount = (data.length - steerOffset) / 2
    const neuronOffset = data.length
    for (const [id, neurons] of Object.entries(h.neuron_edits ?? {})) {
      for (const [n, edit] of Object.entries(neurons))
        data.push(+id, +n, edit.clamp != null ? 0 : (edit.scale ?? 1), edit.clamp ?? edit.bias ?? 0)
    }
    return {
      h,
      routeOffset,
      steerOffset,
      steerCount,
      neuronOffset,
      neuronCount: (data.length - neuronOffset) / 4,
    }
  })
  return { visits, data: new Float32Array(data) }
}

export function patchVisits(schedule, component, stride) {
  if (!['resid', 'attn', 'mlp', 'msg'].includes(component)) throw Error('Invalid patch component')
  integer(stride, 1, 2, 'stride')
  return schedule
    .map(({ li }, visit) => ({
      visit,
      phys: li,
      pass_idx: visit < 6 ? 0 : 1 + Math.floor((visit - 6) / 12),
    }))
    .filter(
      ({ visit, phys, pass_idx }) =>
        visit % stride === 0 && (component !== 'msg' || (pass_idx >= 2 && phys < 18)),
    )
}

export function recoveryMetrics(clean, corrupt, logit_diff) {
  const delta_logit_diff = logit_diff - corrupt,
    denom = clean - corrupt
  return { logit_diff, delta_logit_diff, recovery: Math.abs(denom) > 1e-6 ? delta_logit_diff / denom : 0 }
}

const prob = x => Math.min(1, Math.max(0, x))
const toArray = a => Array.from(a, prob)
// Pack all taps into a single reusable readback buffer, including the
// intermediate capped pass logits. Only one mapAsync per traced token.
export class TokenTaps {
  constructor(e, schedule, captureTrace, captureInputs) {
    this.e = e
    this.trace = captureTrace ? { visits: schedule.map(() => ({})), pass_lens: [] } : null
    this.inputs = captureInputs ? {} : null
    this.requested =
      captureInputs === true
        ? null
        : new Set(captureInputs?.[Symbol.iterator] ? captureInputs : Object.keys(captureInputs || {}))
    this.cursor = 0
    this.readers = []
    const tc = e.textCfg,
      D = tc.hidden_size,
      H = tc.num_attention_heads,
      K = tc.num_experts_per_tok
    const t = Math.min(e.kvCaches[0].offset + 1, Math.max(tc.sliding_window_size, e.maxGlobalSlots))
    const lens = schedule.filter(v => [5, 17, 23].includes(v.li)).length
    const traceCount = captureTrace
      ? 3 * D +
        tc.vocab_size * lens +
        schedule.length * (3 * D + K * 26 + tc.n_routed_experts + H * (t + 1) + 40)
      : 0
    const inputCount = captureInputs
      ? schedule.reduce(
          (sum, { li }) =>
            sum + this.inputKeys(li).reduce((n, k) => n + (k.endsWith('.o_proj') ? H * tc.head_dim : D), 0),
          0,
        )
      : 0
    const words = Math.max(1, traceCount + inputCount)
    if (!e.tapsBuffer || e.tapsBuffer.size < words * 4) {
      e.freeBuffer(e.tapsBuffer)
      e.freeBuffer(e.tapsStage)
      const size = Math.ceil(words / 65536) * 262144
      e.tapsBuffer = e._trackBuf(
        'scratch',
        size,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        'token trace',
      )
      e.tapsStage = e._trackBuf(
        'scratch',
        size,
        GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        'trace readback',
      )
    }
    this.buf = e.tapsBuffer
  }
  inputKeys(li) {
    const keys = ['q_proj', 'k_proj', 'v_proj', 'gate_proj', 'r_proj', 'o_proj', 'sink_proj'].map(
      k => 'self_attn.' + k,
    )
    return [...keys, 'mlp.gate_weight']
      .map(k => 'layers.' + li + '.' + k)
      .filter(k => !this.requested || this.requested.has(k))
  }
  reserve(n, read) {
    const offset = this.cursor
    this.cursor += n
    if (this.cursor * 4 > this.buf.size) throw Error('Trace exceeds readback allocation')
    this.readers.push(data => read(data.subarray(offset, offset + n)))
    return offset
  }
  copy(pass, src, off, n, read) {
    this.e._encCopyVec(pass, src, off, this.buf, this.reserve(n, read), n)
  }
  field(pass, src, key, n, off = 0, convert = a => a.slice()) {
    const dest = this.visit ?? this.trace
    this.copy(pass, src, off, n, a => (dest[key] = convert(a)))
  }
  inputsAt(pass, li, q, k, v, o, moe) {
    const { hidden_size: D, num_attention_heads: H, head_dim: dim } = this.e.textCfg
    for (const key of this.inputKeys(li)) {
      const src = key.endsWith('.o_proj')
        ? o
        : key.endsWith('.k_proj')
          ? k
          : key.endsWith('.v_proj')
            ? v
            : key.endsWith('gate_weight')
              ? moe
              : q
      this.copy(pass, src, 0, src === o ? H * dim : D, a => (this.inputs[key] ??= []).push(a.slice()))
    }
  }
  attention(pass, kv) {
    const { num_attention_heads: H, head_dim: d } = this.e.textCfg
    const t = kv.offset,
      S = kv.activeLen,
      dest = this.visit
    const s = this.e.scratch
    const slots = kv.positions.slice(0, S)
    this.copy(pass, kv.isSliding ? s.attnOut : s.attnOutRot, H * d, H * (S + 1), p => {
      dest.attn_weights = new Float32Array(H * t)
      dest.sinks = new Float32Array(H)
      for (let h = 0; h < H; h++) {
        const base = h * (S + 1)
        for (let i = 0; i < S; i++) dest.attn_weights[h * t + slots[i]] = prob(p[base + i])
        dest.sinks[h] = prob(p[base + S])
      }
    })
  }
  controller(pass, out) {
    const visit = this.visit
    const off = this.reserve(4, metrics => {
      ;['msg_forget', 'msg_gain', 'msg_overwrite', 'msg_norms'].forEach((name, i) =>
        (visit[name] ??= []).push(metrics[i]),
      )
    })
    this.e._dispatch(pass, 'surgery:control_main', [this.e.textCfg.hidden_size, off], [out, this.buf], 1)
  }
  routes(pass) {
    const { num_experts_per_tok: K, n_routed_experts: E } = this.e.textCfg
    const s = this.e.scratch
    this.field(pass, s.topIndices, 'ids', K, 0, a => new Uint32Array(a.buffer, a.byteOffset, K).slice())
    this.field(pass, s.topWeights, 'scores', K, K, toArray)
    this.field(pass, s.topWeights, 'router', E, 2 * K, toArray)
  }
  samples(pass) {
    const { num_experts_per_tok: K, hidden_size, intermediate_size } = this.e.textCfg
    const s = this.e.scratch,
      visit = this.visit
    const off = this.reserve(K * 24, a => (visit.samples = a.slice()))
    this.e._dispatch(
      pass,
      'surgery:samples_main',
      [intermediate_size, hidden_size, off],
      [s.moeGate, s.moeUp, s.moeDown, this.buf],
      1,
      K,
    )
  }
  lens(pass, visit) {
    const { e } = this
    this.copy(pass, e.scratch.logits, 0, e.textCfg.unpadded_vocab_size || e.textCfg.vocab_size, logits =>
      this.trace.pass_lens.push({ visit, logits: logits.slice() }),
    )
  }
  stage(encoder) {
    if (this.cursor) encoder.copyBufferToBuffer(this.buf, 0, this.e.tapsStage, 0, this.cursor * 4)
  }
  async finish() {
    const stage = this.e.tapsStage
    if (this.cursor) {
      await stage.mapAsync(GPUMapMode.READ, 0, this.cursor * 4)
      try {
        const data = new Float32Array(stage.getMappedRange(0, this.cursor * 4))
        for (const read of this.readers) read(data)
      } finally {
        stage.unmap()
      }
    }
    return { trace: this.trace, inputs: this.inputs }
  }
}
