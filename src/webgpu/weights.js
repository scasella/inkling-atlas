import { WeightOverlay, decodeQuantRows, rowBytes, bitsFor, integer, packRaw, unpackRaw } from './overlay.js'

const canonical = key =>
  key
    .replace(/^language_model\./, '')
    .replace(/^model\./, '')
    .replace(/\.weight$/, '')
    .replace(/_sconv\.conv$/, '_sconv')
const product = shape => shape.reduce((a, b) => a * b, 1)
const tick = () => new Promise(resolve => setTimeout(resolve, 0))

// A target describes either a raw buffer, a dense GT-VQ4D projection, or
// one logical expert. LRU slot numbers are never part of the identity.
export class WeightLab {
  constructor(engine) {
    this.e = engine
    this.catalog = new Map()
    this.targets = new Map()
    this.active = new Map()
    this.plans = []
    this.stats = new Map()
    this.downProjections = new Map()
    this.rawBase = new Map()
    this.byProjection = new Map()
    const add = (mp, info) => this.catalog.set(canonical(mp), { mp, key: canonical(mp), ...info })
    for (const [mp, m] of Object.entries(engine.manifest.modules)) {
      const shape = [m.output_dims, m.input_dims]
      if (m.category === 'moe') shape.unshift(m.num_experts)
      const mode = m.mode ?? m.hot_mode
      add(mp, {
        shape,
        quantized: true,
        mode,
        bits: bitsFor[mode],
        group_size: m.input_dims % 128 ? 64 : 128,
        dtype: 'U32',
      })
    }
    for (const [mp, { info }] of engine.denseMap) {
      if (
        mp.startsWith('language_model.') &&
        ['F32', 'F16', 'BF16'].includes(info.dtype) &&
        !mp.endsWith('.row_scale')
      ) {
        add(mp, {
          shape: info.shape,
          quantized: false,
          dtype: info.dtype,
          bits: null,
          mode: null,
          group_size: null,
        })
      }
    }
  }
  get inventory() {
    const edited = new Set([...this.active.keys()].map(t => t.key))
    return [...this.catalog.values()].map(({ mp, ...info }) => ({ ...info, is_edited: edited.has(info.key) }))
  }
  get edits() {
    return this.plans.map(p => p.entry)
  }
  target(key, expert_id) {
    const info = this.catalog.get(canonical(key))
    if (!info) throw Error('Unknown text tensor ' + key)
    const moe = info.key.includes('.switch_mlp.')
    if (!moe && expert_id != null) throw Error('Expert ID requires a switch projection')
    const expert = moe ? integer(expert_id ?? 0, 0, info.shape[0] - 1, 'expert') : null
    const id = info.key + '#' + expert
    if (!this.targets.has(id)) {
      const shape = info.shape.slice(Number(moe))
      const N = shape.length === 1 ? 1 : shape.at(-1) === 1 ? shape[0] : product(shape.slice(0, -1))
      const K = product(shape) / N
      const m = this.e.manifest.modules[info.mp]
      const layer = moe ? this.e.layers[m.layer_idx] : null
      const hot = moe && layer.hotSlotOfExpert[expert] >= 0
      const mode = moe ? (hot ? m.hot_mode : m.cold_mode) : info.mode
      this.targets.set(id, {
        ...info,
        expert_id: expert,
        N,
        K,
        mode,
        bits: bitsFor[mode] ?? null,
        layer,
        hot,
      })
    }
    return this.targets.get(id)
  }

  async packed(t, start, end) {
    const { e } = this,
      { mp, expert_id, layer, hot, K, N, mode, group_size } = t
    const strides = [rowBytes(mode, K), K / group_size, 2]
    const suffix = ['weight', 'scales_u8', 'row_scale']
    const range = (shards, prefix, row) =>
      Promise.all(
        shards.map((h, i) =>
          h.readSubRange(
            mp + '.' + prefix + suffix[i],
            (row + start) * strides[i],
            (end - start) * strides[i],
          ),
        ),
      )
    if (t.key === 'embed_tokens') return range(Array(3).fill(e.embedShard), '', 0)
    let buffers,
      slot = 0
    if (layer) {
      const p = layer.moe[e.manifest.modules[mp].proj_name]
      slot = hot ? layer.hotSlotOfExpert[expert_id] : layer.coldIdxOfExpert[expert_id]
      if (!hot && e.runtimeMode !== 'full_gpu') {
        if (p.coldWViews)
          return [p.coldWViews, p.coldU8Views, p.coldRsViews].map((views, i) =>
            views[slot].subarray(start * strides[i], end * strides[i]),
          )
        if (slot < layer.nDemotedHot)
          return range([p.hotHandleW, p.hotHandleU8, p.hotHandleRs], 'hot_', N * (layer.nHot + slot))
        return range([p.coldHandleW, p.coldHandleU8, p.coldHandleRs], 'cold_', N * (slot - layer.nDemotedHot))
      }
      buffers = hot ? [p.hotW, p.hotU8, p.hotRs] : [p.coldW, p.coldU8, p.coldRs]
    } else buffers = suffix.map(k => e.denseMap.get(mp + '.' + k).buffer)
    return e.readBuffers(
      buffers.map((buffer, i) => [buffer, (N * slot + start) * strides[i], (end - start) * strides[i]]),
    )
  }
  async base(t, start, end) {
    const { e } = this
    if (!t.quantized) {
      if (!this.rawBase.has(t)) {
        const { buffer, rawLen } = e.denseMap.get(t.mp)
        const [raw] = await e.readBuffers([[buffer, 0, rawLen]])
        this.rawBase.set(t, raw)
      }
      return unpackRaw(this.rawBase.get(t), t.dtype).subarray(start * t.K, end * t.K)
    }
    const [weight, scales_u8, row_scale] = await this.packed(t, start, end)
    return decodeQuantRows({
      mode: t.mode,
      K: t.K,
      N: end - start,
      weight,
      scales_u8,
      row_scale,
      codebooks: e.codebooksCPU,
      signs: t.group_size === 128 ? e.r128SignsCPU : e.r64SignsCPU,
    })
  }
  async rows(t, start = 0, end = t.N, edit = this.active.get(t)) {
    if (edit?.raw) return unpackRaw(edit.raw, t.dtype).subarray(start * t.K, end * t.K)
    const data = await this.base(t, start, end)
    return edit?.overlay ? edit.overlay.applyRows(data, start) : data
  }
  async projectDown(t, direction) {
    const cached = this.downProjections.get(t)
    if (cached && direction.every((x, i) => cached.direction[i] === x)) return cached
    const data = await this.rows(t)
    const norms = cached?.norms ?? new Float64Array(t.K)
    const projection = new Float64Array(t.K)
    for (let r = 0; r < t.N; r++) {
      for (let j = 0; j < t.K; j++) {
        const w = data[r * t.K + j]
        projection[j] += direction[r] * w
        if (!cached) norms[j] += w * w
      }
    }
    if (!cached) for (let j = 0; j < t.K; j++) norms[j] = Math.sqrt(norms[j])
    const result = { norms, projection, direction }
    this.downProjections.set(t, result)
    return result
  }
  async statistics(t, edit = this.active.get(t)) {
    if (edit === this.active.get(t) && this.stats.has(t)) return this.stats.get(t)
    const { N, K } = t
    const sampled = N * K > 32e6
    const windows = []
    if (sampled) {
      // Stratified sample across the vocabulary, including edited rows.
      const ranges = new Set(Array.from({ length: 32 }, (_, i) => Math.floor(((N - 32) * i) / 31)))
      for (const op of edit?.overlay.ops ?? []) ranges.add(Math.min(N - 32, op.r))
      for (const r of ranges) windows.push([r, r + 32])
    } else {
      const chunk = Math.max(1, Math.floor(1e6 / K))
      for (let r = 0; r < N; r += chunk) windows.push([r, Math.min(r + chunk, N)])
    }
    let min = Infinity,
      max = -Infinity,
      sum = 0,
      sq = 0,
      n = 0,
      then = performance.now()
    for (const [a, b] of windows) {
      const data = await this.rows(t, a, b, edit)
      for (let i = 0; i < data.length; i++) {
        const x = data[i]
        min = Math.min(min, x)
        max = Math.max(max, x)
        sum += x
        sq += x * x
      }
      n += data.length
      if (performance.now() - then > 24) {
        await tick()
        then = performance.now()
      }
    }
    if (!Number.isFinite(sq)) throw Error('Weight exceeds checkpoint precision')
    const mean = sum / n
    const result = {
      min,
      max,
      mean,
      std: Math.sqrt(Math.max(0, sq / n - mean * mean)),
      l2_norm: Math.sqrt((sq * N * K) / n),
    }
    if (edit === this.active.get(t)) this.stats.set(t, result)
    return result
  }
  async inspect({
    key,
    expert_id,
    row_start = 0,
    col_start = 0,
    rows = 16,
    cols = 16,
    include_row0 = false,
  }) {
    const t = this.target(key, expert_id)
    const { N, K, shape, bits, mode, dtype, quantized, group_size } = t
    integer(row_start, 0, N - 1, 'row')
    integer(col_start, 0, K - 1, 'column')
    rows = Math.min(integer(rows, 1, 512, 'rows'), N - row_start)
    cols = Math.min(integer(cols, 1, 512, 'cols'), K - col_start)
    const data = await this.rows(t, row_start, row_start + rows)
    const values = Array.from({ length: rows }, (_, i) =>
      Array.from(data.subarray(i * K + col_start, i * K + col_start + cols)),
    )
    return {
      key: t.key,
      expert_id: t.expert_id,
      shape,
      matrix_shape: [N, K],
      bits,
      mode,
      group_size,
      dtype,
      quantized,
      row_start,
      col_start,
      rows,
      cols,
      values: shape.length === 1 ? values[0] : values,
      stats: await this.statistics(t),
      sampled: N * K > 32e6,
      is_edited: this.active.has(t),
      ...(include_row0 ? { row0: Array.from(await this.rows(t, 0, 1)) } : {}),
    }
  }

  projectionTargets(spec) {
    const parts = new Set()
    let layer
    for (let k of spec.projections ?? [spec.key]) {
      k = canonical(k)
      if (!k.includes('.')) k = 'self_attn.' + k
      const match = /^(?:layers\.(\d+)\.)?(self_attn\.(?:[qkvro]|gate|sink)_proj|mlp\.gate_weight)$/.exec(k)
      if (!match) throw Error('LEACE needs an attention projection or mlp.gate_weight')
      if (match[1] != null) layer ??= Number(match[1])
      parts.add(match[2])
    }
    const ids = spec.layer_ids ?? [layer]
    if (!parts.size || !ids.length || new Set(ids).size !== ids.length)
      throw Error('Choose distinct layer IDs and projections')
    return ids.flatMap(i =>
      Array.from(parts, p => this.target('layers.' + integer(i, 0, 23, 'layer') + '.' + p, spec.expert_id)),
    )
  }
  async compile(t, plans) {
    const overlay = new WeightOverlay(t.N, t.K, this.e.textCfg.head_dim)
    let raw
    for (const plan of plans) {
      if (!plan.targets.includes(t)) continue
      const base = (r, end) =>
        raw ? unpackRaw(raw, t.dtype).subarray(r * t.K, end * t.K) : this.base(t, r, end)
      await overlay.append(plan.spec, base, plan.projectors?.get(t))
      if (!t.quantized) {
        raw = packRaw(overlay.applyRows(await base(0, t.N)), t.dtype)
        if (!unpackRaw(raw, t.dtype).every(Number.isFinite))
          throw Error('Weight exceeds checkpoint precision')
        overlay.ops = []
      }
    }
    return { overlay, raw, buffers: [] }
  }
  writeRaw(t, data) {
    const { e } = this
    e._writeAligned(e.denseMap.get(t.mp).buffer, 0, data)
    if (t.key === 'message_queries') {
      const len = 4 * e.textCfg.hidden_size * 4
      e.msgQueriesByCoreIdx.forEach((buffer, i) => e.device.queue.writeBuffer(buffer, 0, data, i * len, len))
    }
  }
  install(active) {
    for (const t of new Set([...this.active.keys(), ...active.keys()])) {
      if (!t.quantized) this.writeRaw(t, active.get(t)?.raw ?? this.rawBase.get(t))
    }
    this.active = active
    this.byProjection.clear()
    for (const [t, { overlay }] of active) {
      if (!t.quantized) continue
      if (!this.byProjection.has(t.mp)) this.byProjection.set(t.mp, [])
      this.byProjection.get(t.mp).push({ expert: t.expert_id, ops: overlay.ops })
    }
  }
  async clean(fn) {
    const saved = this.active
    this.install(new Map())
    try {
      return await fn()
    } finally {
      this.install(saved)
    }
  }
  release(edit) {
    for (const buf of edit?.buffers ?? []) this.e.freeBuffer(buf)
  }
  // Only publish after every affected target has compiled successfully.
  async commit(plans, targets, details) {
    const next = new Map(this.active),
      staged = []
    try {
      for (const t of targets) {
        if (!plans.some(p => p.targets.includes(t))) {
          next.delete(t)
          continue
        }
        const edit = await this.compile(t, plans)
        staged.push(edit)
        if (details)
          details.push({
            key: t.key,
            stats_before: await this.statistics(t),
            stats_after: await this.statistics(t, edit),
          })
        if (t.key !== 'embed_tokens') {
          for (const op of edit.overlay.ops) {
            for (const name of ['delta', 'A', 'B']) {
              if (!op[name]) continue
              const buf = this.e._trackBuf(
                'scratch',
                op[name].byteLength,
                GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                'overlay',
              )
              edit.buffers.push(buf)
              this.e.device.queue.writeBuffer(buf, 0, op[name])
              op[name + 'GPU'] = buf
            }
          }
        }
        next.set(t, edit)
      }
    } catch (err) {
      staged.forEach(edit => this.release(edit))
      throw err
    }
    const old = this.active
    this.install(next)
    this.plans = plans
    for (const t of targets) {
      this.release(old.get(t))
      this.stats.delete(t)
      this.downProjections.delete(t)
    }
  }
  async edit(input, calibrate) {
    const spec = structuredClone(input)
    const leace = spec.op === 'leace_clamp'
    const targets = leace ? this.projectionTargets(spec) : [this.target(spec.key, spec.expert_id)]
    spec.key = targets[0].key
    const projectors = leace ? await calibrate(spec, targets) : null
    const entry = {
      ...spec,
      edit_id: crypto.randomUUID().replaceAll('-', ''),
      timestamp: Date.now() / 1000,
      summary: spec.op + ' on ' + targets.map(t => t.key).join(', '),
    }
    const details = []
    await this.commit([...this.plans, { spec, targets, projectors, entry }], targets, details)
    Object.assign(entry, details[0])
    if (leace)
      Object.assign(entry, {
        targets: details,
        max_cov_residual: Math.max(...Array.from(projectors.values(), p => p.max_cov_residual)),
      })
    return { edit: entry, active_weight_edits: this.edits }
  }
  async revert({ edit_id, key, all = false }) {
    if (typeof all !== 'boolean' || Number(all) + Number(key != null) + Number(edit_id != null) !== 1)
      throw Error('Specify edit_id, key or all')
    const removed = this.plans.filter(
      p =>
        all || p.entry.edit_id === edit_id || (key != null && p.targets.some(t => t.key === canonical(key))),
    )
    if (!all && !removed.length) throw Error('No matching active edit')
    await this.commit(
      this.plans.filter(p => !removed.includes(p)),
      new Set(removed.flatMap(p => p.targets)),
    )
    return { reverted: removed.length, active_weight_edits: this.edits }
  }
  async replace(specs, calibrate) {
    const saved = this.plans
    await this.revert({ all: true })
    try {
      for (const spec of specs) await this.edit(spec, calibrate)
    } catch (err) {
      await this.commit(saved, new Set([...this.active.keys(), ...saved.flatMap(p => p.targets)]))
      throw err
    }
  }
  encode(pass, mp, x, y, N, xStride = 0, slots) {
    const edits = this.byProjection.get(mp)
    if (!edits) return
    const e = this.e,
      s = e.scratch
    for (const { expert, ops } of edits) {
      for (const op of ops) {
        if (op.kind === 'rank') e._encMatvec(pass, { buffer: op.BGPU, dtype: 0 }, x, s.rankDot, op.cols, 1)
        const params = [
          N,
          xStride,
          expert ?? 0xffffffff,
          op.r,
          op.rows,
          op.c,
          op.cols,
          { f: op.scale ?? 1 },
          op.kind === 'scale' ? 0 : op.kind === 'rank' ? 2 : 1,
          slots ? 1 : 0,
        ]
        e._dispatch(
          pass,
          'surgery:overlay_main',
          params,
          [x, y, s.topIndices, op.deltaGPU ?? op.AGPU ?? e.r128SignsGPU, s.rankDot, slots ?? s.hotSlots],
          Math.ceil(op.rows / 128),
          expert == null ? 1 : e.textCfg.num_experts_per_tok,
        )
      }
    }
  }
}
