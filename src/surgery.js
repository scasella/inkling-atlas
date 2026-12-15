import { resolveHook } from './hooks.js'
import { examples, installRecording, visitCount, visitInfo, clamp } from './model.js'
export { resolveHook }

export function liveKey() {
  if (globalThis.location?.protocol !== 'http:' || location.hostname !== '127.0.0.1') return null
  return document.querySelector('meta[name=local-recorder]')?.content
}

const empty = () => ({ visits: {}, layers: {}, passes: {} })
export const targets = edit => edit.targets?.map(t => t.key) ?? [edit.key]
export function surgeryVisuals(ex, hooks, weights) {
  const editedVisits = new Set(),
    blockedMsgPasses = new Set()
  const keys = weights.flatMap(targets)
  for (let i = 1; i <= visitCount(ex); i++) {
    const v = visitInfo(i, ex),
      h = resolveHook(hooks, v)
    if (
      Object.keys(h).length ||
      keys.some(k => k?.startsWith('layers.' + v.phys + '.') || (k === 'message_queries' && v.hasMessages))
    )
      editedVisits.add(i)
    if (v.hasMessages && (h.msg_scale === 0 || h.skip)) blockedMsgPasses.add(v.passIdx)
  }
  return { editedVisits, blockedMsgPasses }
}

export class Surgery {
  prompt = examples.fox.prompt
  tokens = 0
  chatMode = false
  loading = false
  sharedRecipe = null
  loopPasses = 3
  hooks = empty()
  weightEdits = []
  undoStack = []
  diffMode = false
  autoApply = false
  backend = null
  get webgpu() {
    return !!this.backend && this.backend !== 'local'
  }
  get native() {
    return this.status?.toy ? this.status.config.text_config : null
  }
  get label() {
    if (!this.status) return 'Offline replay'
    if (this.webgpu) return this.status.toy ? 'WebGPU · Toy 48-pass' : 'WebGPU · GT-VQ4D'
    return this.status.mock ? 'Mock engine' : 'Metal GPU · 3-bit'
  }
  status = null
  liveRecording = null
  pending = false
  busy = false
  revision = 0
  queue = Promise.resolve()
  onChange = () => {}
  onResult = () => {}
  onError = () => {}
  onBusy = () => {}
  get live() {
    return !!this.status
  }
  get entries() {
    return Object.entries(this.hooks).flatMap(([scope, group]) =>
      Object.entries(group).flatMap(([id, h]) =>
        Object.keys(h).map(key => ({ scope, id, key, value: h[key] })),
      ),
    )
  }
  get count() {
    return this.entries.length + this.weightEdits.length
  }
  get active() {
    return this.count > 0 || this.loopPasses !== 3
  }
  get editedVisits() {
    return this.visuals().editedVisits
  }
  get blockedMsgPasses() {
    return this.visuals().blockedMsgPasses
  }
  visuals(ex = { loop_passes: this.loopPasses }) {
    return surgeryVisuals(ex, this.hooks, this.weightEdits)
  }
  async request(path, body) {
    if (this.webgpu) return this.backend.request(path, body)
    const key = liveKey()
    if (!key) throw new Error('Connect WebGPU or run npm run live to edit.')
    const res = await fetch('/api/' + path, {
      method: body ? 'POST' : 'GET',
      headers: { 'X-Atlas-Session': key, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    const data = await res.json()
    if (!res.ok) throw new Error(data.error ?? 'Local engine unavailable')
    return data
  }
  async recordLive(prompt, tokens, onProgress, signal) {
    const body = {
      prompt,
      tokens,
      hooks: structuredClone(this.hooks),
      loop_passes: this.loopPasses,
      chat_mode: this.chatMode,
      compare_baseline: this.active,
    }
    if (this.webgpu) return (await this.backend.recordStream(body, onProgress, signal)).recording
    if (!liveKey()) throw Error('Connect a live engine before recording.')
    return this.stream('/record', body, 'recording', onProgress, signal)
  }
  async patchSweep(params, onProgress, signal) {
    signal?.throwIfAborted()
    const body = { loop_passes: this.loopPasses, chat_mode: this.chatMode, ...params }
    if (this.webgpu) return this.backend.request('patch/sweep', body, onProgress, signal)
    if (!liveKey()) throw Error('Connect a live engine before patching.')
    return this.stream('/api/patch/sweep', body, 'sweep', onProgress, signal)
  }
  async stream(path, body, field, onProgress, signal) {
    const response = await fetch(path, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Atlas-Session': liveKey(),
        Accept: 'application/x-ndjson',
      },
      body: JSON.stringify(body),
      signal,
    })
    if (!response.ok) throw new Error('The local recorder is unavailable. Reload the page and try again.')
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer = ''
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += value
      const records = buffer.split('\n')
      buffer = records.pop()
      for (const line of records) {
        const event = JSON.parse(line)
        if (event.error) throw new Error(event.error)
        if (event[field]) return event[field]
        onProgress?.(event.done, event.total)
      }
    }
    throw new Error('The connection closed before recording finished.')
  }

  async connectWebGPU(options, onProgress, signal) {
    if (this.loading || this.webgpu) throw Error('Disconnect the current WebGPU model first')
    this.loading = true
    try {
      signal?.throwIfAborted()
      const { WebGPUAtlasBackend } = await import('./webgpu/adapter.js')
      const backend = new WebGPUAtlasBackend()
      const status = await backend.connect(options, onProgress, signal)
      this.cancel()
      this.backend = backend
      this.status = status
      this.restore(status)
      this.liveRecording = null
      this.pending = this.diffMode = false
      this.autoApply = true
      this.onChange()
      return status
    } finally {
      this.loading = false
    }
  }
  async disconnectWebGPU() {
    if (!this.webgpu) return
    this.cancel()
    const backend = this.backend
    this.backend = null
    this.status = null
    this.chatMode = false
    this.restore({ loop_passes: 3, active_weight_edits: [], hooks: {} })
    this.pending = this.autoApply = this.diffMode = false
    this.liveRecording = null
    this.onChange()
    await backend.dispose()
    await this.connect()
  }
  async connect() {
    if (!liveKey() || this.webgpu) return
    const status = await this.request('status')
    if (this.webgpu) return
    this.backend = 'local'
    this.status = status
    this.autoApply = true
    this.restore(status)
    if (this.active) this.changed()
    else this.onChange()
  }
  restore(data) {
    this.hooks = { ...empty(), ...data.hooks }
    this.loopPasses = data.loop_passes
    this.chatMode = data.chat_mode ?? this.chatMode
    this.weightEdits = data.active_weight_edits
    this.undoStack = []
  }
  cancel() {
    clearTimeout(this.timer)
    this.revision++
  }
  changed(edit) {
    this.cancel()
    this.pending = this.live
    if (!this.active) this.diffMode = false
    this.onChange(edit)
    if (this.live && this.autoApply) this.timer = setTimeout(() => this.runLive().catch(this.onError), 160)
  }
  setLoops(n) {
    const next = clamp(Math.round(n), 1, 9)
    if (this.loopPasses === next) return
    this.undoStack.push({ loops: this.loopPasses })
    this.loopPasses = next
    this.changed()
  }
  setVisitHook(scope, id, patch) {
    const group = this.hooks[scope],
      before = group[id],
      next = { ...before, ...patch }
    for (const [key, value] of Object.entries(next)) {
      if (value == null || (typeof value === 'object' && !Object.keys(value).length)) delete next[key]
    }
    if (!patch || !Object.keys(next).length) delete group[id]
    else group[id] = next
    if (JSON.stringify(before) === JSON.stringify(group[id])) return
    this.undoStack.push({ scope, id, before })
    this.changed()
  }
  setNeuronEdit(scope, id, expertId, neuronIdx, spec) {
    const edits = { ...this.hooks[scope][id]?.neuron_edits }
    const neurons = { ...edits[expertId] }
    if (spec == null) delete neurons[neuronIdx]
    else neurons[neuronIdx] = { ...spec }
    if (Object.keys(neurons).length) edits[expertId] = neurons
    else delete edits[expertId]
    this.setVisitHook(scope, id, { neuron_edits: edits })
  }
  clearExpertNeuronEdits(scope, id, expertId) {
    const edits = { ...this.hooks[scope][id]?.neuron_edits }
    delete edits[expertId]
    this.setVisitHook(scope, id, { neuron_edits: edits })
  }
  toggleExpert(scope, id, expert, key) {
    const h = this.hooks[scope][id] ?? {},
      other = key === 'pin_experts' ? 'ban_experts' : 'pin_experts'
    const list = h[key] ?? []
    this.setVisitHook(scope, id, {
      [key]: list.includes(expert) ? list.filter(x => x !== expert) : [...list, expert],
      [other]: h[other]?.filter(x => x !== expert),
    })
  }
  toggleExpertBan(...args) {
    this.toggleExpert(...args, 'ban_experts')
  }
  toggleExpertPin(...args) {
    this.toggleExpert(...args, 'pin_experts')
  }
  toggleHeadMute(scope, id, head) {
    const inherited =
      scope === 'visits'
        ? (resolveHook({ ...this.hooks, visits: {} }, visitInfo(+id + 1, { loop_passes: this.loopPasses }))
            .head_scales?.[head] ?? 1)
        : 1
    const map = { ...this.hooks[scope][id]?.head_scales }
    const value = (map[head] ?? inherited) === 0 ? 1 : 0
    if (value === inherited) delete map[head]
    else map[head] = value
    this.setVisitHook(scope, id, { head_scales: map })
  }
  async undo() {
    const entry = this.undoStack.at(-1)
    if (!entry) return
    if (entry.edit_id) return this.revertWeightEdit({ edit_id: entry.edit_id })
    this.undoStack.pop()
    if (entry.loops) this.loopPasses = entry.loops
    else if (entry.before) this.hooks[entry.scope][entry.id] = entry.before
    else delete this.hooks[entry.scope][entry.id]
    this.changed()
  }
  // At most one forward pass in flight. Superseded jobs never replace a newer trace.
  runLive() {
    this.cancel()
    const revision = this.revision
    const body = {
      prompt: this.prompt,
      tokens: this.tokens,
      loop_passes: this.loopPasses,
      hooks: this.entries.length ? structuredClone(this.hooks) : {},
      chat_mode: this.chatMode,
      compare_baseline: this.active,
    }
    this.busy = true
    this.onBusy()
    const job = async () => {
      if (revision !== this.revision) return
      try {
        const { recording } = await this.request('run', body)
        if (revision !== this.revision) return
        const ex = installRecording(recording)
        this.liveRecording = ex
        this.lastTokens = body.tokens
        this.pending = false
        this.onResult(ex)
        return ex
      } catch (e) {
        if (revision === this.revision) throw e
      }
    }
    const task = this.queue.then(job)
    this.queue = task.catch(() => {})
    this.latest = task
    return task.finally(() => {
      if (this.latest === task) {
        this.busy = false
        this.onBusy()
      }
    })
  }
  inspectNeurons(params) {
    return this.request('neurons/inspect', params)
  }
  inspectTensor(params) {
    return this.request('tensor/inspect', params)
  }
  async applyWeightEdit(spec) {
    const data = await this.request('weight/edit', spec)
    this.weightEdits = data.active_weight_edits
    this.undoStack.push({ edit_id: data.edit.edit_id })
    this.changed(data.edit)
    return data.edit
  }
  async revertWeightEdit(spec) {
    const data = await this.request('weight/revert', spec)
    this.weightEdits = data.active_weight_edits
    this.undoStack = this.undoStack.filter(
      x => !x.edit_id || this.weightEdits.some(w => w.edit_id === x.edit_id),
    )
    this.changed()
  }
  async clearAllEdits() {
    if (this.weightEdits.length) await this.request('weight/revert', { all: true })
    this.restore({ loop_passes: 3, hooks: {}, active_weight_edits: [] })
    this.changed()
  }
  async exportRecipe() {
    const recipe = this.live || this.weightEdits.length ? await this.request('recipe') : { weight_edits: [] }
    return {
      ...recipe,
      prompt: this.prompt,
      tokens: this.tokens,
      chat_mode: this.chatMode,
      hooks: this.hooks,
      loop_passes: this.loopPasses,
    }
  }
  async compactRecipe() {
    const { prompt, tokens, chat_mode, hooks, loop_passes, weight_edits } = await this.exportRecipe()
    const active = Object.fromEntries(Object.entries(hooks).filter(([, group]) => Object.keys(group).length))
    return { v: 1, prompt, tokens, chat_mode, loop_passes, hooks: active, weight_edits }
  }
  async exportDelta() {
    const recipe = await this.compactRecipe()
    const ex = this.liveRecording
    const step = ex?.steps.at(-1)
    const current =
      step &&
      !this.pending &&
      ex.prompt === this.prompt &&
      !!ex.chat_mode === this.chatMode &&
      this.lastTokens === this.tokens
    return {
      ...recipe,
      model_id: this.status?.model_id ?? null,
      baseline: current ? { choices: step.baseline_choices } : null,
      edited: current ? { choices: step.choices, metrics: ex.metrics } : null,
    }
  }
  async applySharedRecipe() {
    if (!this.live || !this.sharedRecipe) return
    await this.importRecipe(this.sharedRecipe)
    const result = await this.runLive()
    if (result) this.sharedRecipe = null
    return result
  }
  async importRecipe(json) {
    const recipe = typeof json === 'string' ? JSON.parse(json) : json
    if (
      !recipe ||
      !Array.isArray(recipe.weight_edits) ||
      !recipe.hooks ||
      !Number.isInteger(recipe.loop_passes)
    )
      throw new Error('Choose an Inkling Atlas recipe.')
    const data = await this.request('recipe', { recipe })
    this.restore({ ...data.recipe, active_weight_edits: data.active_weight_edits })
    if (typeof recipe.prompt === 'string') this.prompt = recipe.prompt
    if (Number.isInteger(recipe.tokens) && recipe.tokens >= 0 && recipe.tokens <= 16)
      this.tokens = recipe.tokens
    this.chatMode = !!recipe.chat_mode
    this.changed()
  }
}
export const surgery = new Surgery()
