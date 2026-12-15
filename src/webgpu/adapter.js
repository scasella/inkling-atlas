import { collect, FORMAT, inspectNeurons, distribution } from './recording.js'
import { computeHgtLeaceProjector, integer } from './overlay.js'
import { resolveSchedule, patchVisits, recoveryMetrics } from './trace.js'
import { makeAuthHeaders } from './safetensors_opfs.js'

export const HUB_ID = 'scasella91/Inkling-2-Mini-GT-VQ4D-WebGPU'

// The parity checkpoint has no learned tokenizer. Use one ID per word
// (including leading whitespace), retaining the prompt pieces for display.
export function toyTokens(prompt) {
  const texts = prompt.match(/\s*\S+|\s+$/gu) ?? []
  const encoder = new TextEncoder()
  const ids = texts.map(text => {
    const data = encoder.encode(text)
    if (data.length === 1) return data[0]
    return data.reduce((h, b) => Math.imul(h ^ b, 16777619) >>> 0, 2166136261) % 255
  })
  return { ids, texts }
}

export class WebGPUAtlasBackend {
  _queue = Promise.resolve()
  baselines = new Map()
  hooks = {}
  loops = 3
  chatMode = false
  _serialize(fn) {
    const task = this._queue.then(fn)
    this._queue = task.catch(() => {})
    return task
  }
  connect(options = {}, onProgress, signal) {
    return this._serialize(async () => {
      signal?.throwIfAborted()
      if (this.engine) throw Error('WebGPU model already loaded')
      const { Inkling2WebGPUEngine } = await import('./engine.js')
      const base = options.modelBaseUrl ?? options.url ?? Inkling2WebGPUEngine.resolveModelUrl(options)
      this.baseUrl = new URL(base, location.href).href.replace(/\/+$/, '')
      this.authToken = options.authToken
      const e = (this.engine = new Inkling2WebGPUEngine())
      try {
        await e.loadModel(this.baseUrl, {
          ...options,
          cacheInOpfs: options.cacheInOpfs ?? !!options.useOpfs,
          onProgress,
          signal,
        })
        signal?.throwIfAborted()
        this.toy = e.textCfg.hidden_size < 2304
        if (!this.toy && !e.tokenizer) throw Error(e.tokenizerError ?? 'Missing tokenizer.json')
        this.modelId =
          options.modelId ??
          (this.toy ? 'Inkling-2-Mini-Toy-48-pass' : (e.manifest.tag ?? options.repoId ?? HUB_ID))
        if (e.shaderErrors.length) throw Error(e.shaderErrors.join('\n'))
        return this.status()
      } catch (err) {
        await e.dispose()
        this.engine = null
        this.authToken = null
        throw err
      }
    })
  }
  status() {
    const e = this.engine,
      memory = e.getMemoryReport()
    return {
      model_id: this.modelId,
      backend: 'webgpu',
      mock: false,
      toy: this.toy,
      format: FORMAT,
      runtime_mode: e.runtimeModeRaw,
      kv_mode: e.kvMode,
      memory,
      config: e.config,
      peak_metal_gb: memory.active_webgpu_buffer_gib,
      active_weight_edits: e.weights.edits,
      editable_tensors: e.weights.inventory,
      loop_passes: this.loops,
      chat_mode: this.chatMode,
      hooks: this.hooks,
    }
  }
  tokenize(prompt, chatMode = false) {
    if (typeof chatMode !== 'boolean') throw Error('Invalid chat mode')
    if (typeof prompt !== 'string' || !prompt.trim()) throw Error('Enter a text prompt')
    const tokenizer = this.engine.tokenizer
    const result = tokenizer
      ? { ids: tokenizer.encode(chatMode ? tokenizer.formatInkling2Chat(prompt) : prompt) }
      : toyTokens(prompt)
    if (!result.ids.length) throw Error('Empty token sequence')
    return result
  }
  decode(id) {
    return (
      this.engine.tokenizer?.decode([id]) ?? (id >= 33 && id < 127 ? String.fromCharCode(id) : '⟨' + id + '⟩')
    )
  }
  recipe() {
    return {
      model_id: this.modelId,
      hooks: this.hooks,
      loop_passes: this.loops,
      chat_mode: this.chatMode,
      weight_edits: this.engine.weights.plans.map(p => p.spec),
    }
  }
  request(path, body, onProgress, signal) {
    const params = structuredClone(body)
    return this._serialize(async () => {
      const e = this.engine
      if (!e) throw Error('Load a WebGPU model first')
      const lab = e.weights
      const calibrate = (spec, targets) => this._calibrate(spec, targets)
      switch (path) {
        case 'status':
          return this.status()
        case 'run':
          return this._run(params)
        case 'patch/sweep':
          return lab.clean(() => this._patchSweep(params, onProgress, signal))
        case 'neurons/inspect':
          return inspectNeurons(e, this.lastTrace, params, id => this.decode(id))
        case 'tensor/inspect':
          return lab.inspect(params)
        case 'weight/edit':
          return lab.edit(params, calibrate)
        case 'weight/revert':
          return lab.revert(params)
        case 'recipe': {
          if (!params) return structuredClone(this.recipe())
          const {
            model_id = this.modelId,
            weight_edits = [],
            loop_passes = 3,
            hooks = {},
            chat_mode = false,
          } = params.recipe
          if (model_id !== this.modelId || !Array.isArray(weight_edits))
            throw Error('Choose a recipe for this checkpoint')
          if (typeof chat_mode !== 'boolean') throw Error('Invalid chat mode')
          integer(loop_passes, 1, 9, 'loop passes')
          resolveSchedule(e.textCfg, e._getScheduleForPasses(loop_passes), hooks)
          await lab.replace(weight_edits, calibrate)
          this.hooks = hooks
          this.chatMode = chat_mode
          this.loops = loop_passes
          return structuredClone({ recipe: this.recipe(), active_weight_edits: lab.edits })
        }
        default:
          throw Error('Unknown Atlas operation ' + path)
      }
    })
  }
  async _patchSweep(
    {
      clean_prompt,
      corrupt_prompt,
      component = 'resid',
      loop_passes = 3,
      target_id = null,
      foil_id = null,
      stride = 1,
      chat_mode = false,
    },
    onProgress,
    signal,
  ) {
    signal?.throwIfAborted()
    const e = this.engine
    const schedule = e._getScheduleForPasses(integer(loop_passes, 1, 9, 'loop passes'))
    const eligible = patchVisits(schedule, component, stride)
    const clean = this.tokenize(clean_prompt, chat_mode).ids
    const corrupt = this.tokenize(corrupt_prompt, chat_mode).ids
    const vocab = e.textCfg.unpadded_vocab_size || e.textCfg.vocab_size
    for (const id of [target_id, foil_id]) if (id != null) integer(id, 0, vocab - 1, 'vocabulary ID')
    const opts = {
      numPasses: loop_passes,
      preparedHooks: e.prepareHooks(loop_passes),
      returnFullLogits: true,
    }
    const prefix = async ids => {
      e.resetCaches()
      for (const id of ids.slice(0, -1)) {
        signal?.throwIfAborted()
        await e.forwardToken(id, { ...opts, computeLogits: false })
      }
      signal?.throwIfAborted()
    }
    const decode = id => this.decode(id)
    const predict = async (id, patch) => {
      signal?.throwIfAborted()
      const { fullLogits } = await e.forwardToken(id, { ...opts, patch })
      signal?.throwIfAborted()
      return { logits: fullLogits, ...distribution(fullLogits, decode, 2) }
    }
    onProgress?.(0, eligible.length)
    const size = schedule.length * e.textCfg.hidden_size * (component === 'msg' ? 16 : 4)
    const buffer = e._trackBuf('scratch', size, GPUBufferUsage.STORAGE, 'Clean patch activations')
    let snapshot
    try {
      await prefix(clean)
      const a = await predict(clean.at(-1), { component, buffer })
      await prefix(corrupt)
      snapshot = e.snapshotPrefix(schedule)
      const b = await predict(corrupt.at(-1))
      target_id ??= a.choices[0][0]
      if (foil_id == null) foil_id = b.choices[0][0] === target_id ? a.choices[1][0] : b.choices[0][0]
      const diff = x => x.logits[target_id] - x.logits[foil_id]
      const visits = []
      for (const item of eligible) {
        signal?.throwIfAborted()
        snapshot.restore()
        const pred = await predict(corrupt.at(-1), { component, buffer, visit: item.visit })
        const [top1_id, top1_text, top1_prob] = pred.choices[0]
        visits.push({
          ...item,
          ...recoveryMetrics(diff(a), diff(b), diff(pred)),
          prob_target: pred.prob[target_id],
          top1_id,
          top1_text,
          top1_prob,
        })
        onProgress?.(visits.length, eligible.length)
      }
      signal?.throwIfAborted()
      return {
        component,
        loop_passes,
        stride,
        chat_mode,
        target_id,
        foil_id,
        target_text: decode(target_id),
        foil_text: decode(foil_id),
        clean_logit_diff: diff(a),
        corrupt_logit_diff: diff(b),
        clean_prob: a.prob[target_id],
        corrupt_prob: b.prob[target_id],
        visits,
      }
    } finally {
      snapshot?.dispose()
      e.freeBuffer(buffer)
    }
  }

  async _calibrate(spec, targets) {
    const keys = targets.map(t => t.key)
    const e = this.engine
    const collectGroup = async prompts => {
      if (!Array.isArray(prompts) || !prompts.length) throw Error('Provide positive and negative prompts')
      const group = new Map(targets.map(t => [t, []]))
      for (const prompt of prompts) {
        const { ids } = this.tokenize(prompt)
        e.resetCaches()
        // The Python tap takes the last prompt token at every physical reuse.
        for (const [idx, id] of ids.entries()) {
          const { inputs } = await e.forwardToken(id, {
            computeLogits: false,
            numPasses: 3,
            captureInputs: idx === ids.length - 1 ? keys : false,
          })
          if (inputs) for (const t of targets) group.get(t).push(...inputs[t.key])
        }
      }
      return group
    }
    const pos = await collectGroup(spec.positive_prompts),
      neg = await collectGroup(spec.negative_prompts)
    return new Map(
      targets.map(t => [t, computeHgtLeaceProjector(pos.get(t), neg.get(t), spec.ridge_frac, spec.max_rank)]),
    )
  }
  async _run(
    { prompt, tokens = 0, loop_passes = 3, hooks = {}, chat_mode = false, compare_baseline = true },
    progress,
    signal,
  ) {
    const start = performance.now()
    integer(tokens, 0, 16, 'tokens')
    integer(loop_passes, 1, 9, 'loop passes')
    if (typeof compare_baseline !== 'boolean') throw Error('Invalid comparison flag')
    const e = this.engine
    resolveSchedule(e.textCfg, e._getScheduleForPasses(loop_passes), hooks)
    const key = JSON.stringify([prompt, tokens, chat_mode])
    const edited =
      loop_passes !== 3 || e.weights.plans.length || Object.values(hooks).some(g => Object.keys(g).length)
    let baseline
    if (edited && compare_baseline) {
      baseline = this.baselines.get(key)
      if (!baseline) {
        const clean = await e.weights.clean(() =>
          collect(this, { prompt, tokens, chat_mode }, null, null, signal, true),
        )
        baseline = clean.summary
      }
    }
    const { recording, metrics, neuronTrace, summary } = await collect(
      this,
      { prompt, tokens, hooks, loop_passes, chat_mode },
      baseline,
      progress,
      signal,
    )
    if (!edited || baseline) {
      this.baselines.delete(key)
      this.baselines.set(key, baseline ?? summary)
      if (this.baselines.size > 4) this.baselines.delete(this.baselines.keys().next().value)
    }
    this.chatMode = chat_mode
    this.lastTrace = neuronTrace
    this.loops = loop_passes
    this.hooks = hooks
    metrics.elapsed_ms = performance.now() - start
    return { recording, metrics }
  }
  recordStream(body, onProgress, signal) {
    const params = structuredClone(body)
    return this._serialize(() => this._run(params, onProgress, signal))
  }
  runToyParityTest(onProgress, { captureTrace = false } = {}) {
    return this._serialize(async () => {
      if (!this.toy) throw Error('Load the toy checkpoint first')
      const e = this.engine,
        start = performance.now()
      const resp = await fetch(this.baseUrl + '/golden_parity.json', {
        headers: makeAuthHeaders(this.authToken),
      })
      if (!resp.ok) throw Error('Missing golden_parity.json')
      const ref = await resp.json()
      const ids = ref.prompt_ids.slice(),
        total = ref.n_decode_steps
      const tokens = [],
        logits = []
      await e.weights.clean(async () => {
        e.resetCaches()
        for (let i = 0; i < ids.length; i++) {
          const predicting = i >= ref.prompt_ids.length - 1
          const result = await e.forwardToken(ids[i], {
            numPasses: 3,
            computeLogits: predicting,
            returnFullLogits: predicting,
            captureTrace,
            hooks: {},
          })
          if (predicting) {
            tokens.push(result.nextToken)
            logits.push(result.fullLogits)
            onProgress?.(tokens.length, total)
            if (tokens.length === total) break
            ids.push(result.nextToken)
          }
        }
      })
      // Only the FP32 runs have paired golden tokens and logits in the fixture.
      const exactKv = e.kvMode === 'fp32_exact'
      const reference = !exactKv
        ? 'mlx_gtkv_so4_4bit_greedy_tokens'
        : e.runtimeMode === 'hot_lru'
          ? 'mlx_hot_lru_greedy_tokens'
          : 'mlx_full128_greedy_tokens'
      const matched = tokens.filter((t, i) => t === ref[reference][i]).length
      const diff = (actual, gold) => Math.max(...gold.map((x, j) => Math.abs(x - actual[j])))
      const maxLogitDiff = !exactKv
        ? null
        : Math.max(
            diff(logits[0], ref.mlx_prefill_last_logits),
            ...(ref.mlx_step_logits_first16 ?? []).map((row, i) => diff(logits[i], row)),
          )
      const memory = e.getMemoryReport()
      return {
        passed: matched === total && (!exactKv || maxLogitDiff < 0.015) && !memory.shader_errors,
        matched,
        total,
        maxLogitDiff,
        runtimeMode: e.runtimeMode,
        kvMode: e.kvMode,
        elapsedMs: performance.now() - start,
        vramGiB: memory.active_webgpu_buffer_gib,
        reference,
      }
    })
  }
  dispose() {
    return this._serialize(async () => {
      await this.engine?.dispose()
      this.engine = null
      this.authToken = null
      this.lastTrace = null
      this.hooks = {}
      this.loops = 3
      this.chatMode = false
      this.baselines.clear()
    })
  }
}
