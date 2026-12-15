import surgery from './shaders/surgery.wgsl'
import { WeightLab } from './weights.js'
import { rowBytes } from './overlay.js'
import { channels, TokenTaps, resolveSchedule } from './trace.js'
import attn_residual_rmsnorm from './shaders/attn_residual_rmsnorm.wgsl'
import r128_rotor from './shaders/r128_rotor.wgsl'
import router_top8_softcap from './shaders/router_top8_softcap.wgsl'
import sconv4_head_prep from './shaders/sconv4_head_prep.wgsl'
import sdpa_global_gtkv_so4_sink from './shaders/sdpa_global_gtkv_so4_sink.wgsl'
import sdpa_local1024_sink from './shaders/sdpa_local1024_sink.wgsl'
import vq4d_qmv_dense from './shaders/vq4d_qmv_dense.wgsl'
import vq4d_qmv_moe_lru from './shaders/vq4d_qmv_moe_lru.wgsl'
const SHADERS = {
  surgery,
  attn_residual_rmsnorm,
  r128_rotor,
  router_top8_softcap,
  sconv4_head_prep,
  sdpa_global_gtkv_so4_sink,
  sdpa_local1024_sink,
  vq4d_qmv_dense,
  vq4d_qmv_moe_lru,
}
// Inkling-2 WebGPU decoder. Physical layers share weights, each visit owns its own KV and convolution history.
import {
  SafetensorsShardHandle,
  buildHuggingFaceModelUrl,
  clearOpfsCache,
  closeOpfsWorkerHandles,
  releaseOpfsWorker,
  dtypeCode,
  f16BitsToF32,
  getNetStats,
  getOpfsCacheSummary,
  getOpfsWorkerClient,
  getStorageQuotaSummary,
  makeAuthHeaders,
  resetNetStats,
  sanitizeCacheNamespace,
} from './safetensors_opfs.js'
import { PureJSBPETokenizer } from './bpe_tokenizer.js'

const MODE_TO_ID = { vq5: 0, vq6: 1, vq8: 2, sc3: 3, sc4: 4 }
const UNIFORM_ALIGN = 256
const SLAB_SLOTS = 16384

export const DEVICE_PRESETS = {
  iphone_8gb: {
    runtimeMode: 'hot_lru',
    maxHotExperts: 4,
    lruSlots: 8,
    localWindowCap: 1024,
    maxGlobalSlots: 1024,
    coldBacking: 'opfs',
  },
  hot_lru: {
    runtimeMode: 'hot_lru',
    maxHotExperts: null,
    lruSlots: 8,
    localWindowCap: 1024,
    maxGlobalSlots: 1024,
    coldBacking: 'auto',
  },
  full_gpu: {
    runtimeMode: 'full_gpu',
    maxHotExperts: null,
    lruSlots: null,
    localWindowCap: 1024,
    maxGlobalSlots: 1024,
    coldBacking: 'auto',
  },
}

function align4(n) {
  return Math.max(4, (n + 3) & ~3)
}

// Compute the bounded global KV write slot for Zero-IPC Sink+Ring FIFO fallback.
// Preserves the first kSink=4 tokens when maxSlots > kSink and guarantees 0 <= writeSlot < maxSlots
// even for tiny caches (maxSlots <= 4), preventing out-of-bounds writes into adjacent heads/sinks.
export function computeGlobalKvWriteSlot(activeLen, offset, maxSlots, kSink = 4) {
  const cap = Math.max(1, maxSlots | 0)
  if (activeLen < cap) return activeLen
  const sinkKeep = cap > kSink ? kSink : Math.floor(cap / 4)
  const ringSpan = cap - sinkKeep
  return sinkKeep + ((((offset - sinkKeep) % ringSpan) + ringSpan) % ringSpan)
}

function normalizeRuntimeMode(mode) {
  if (mode === 'full128' || mode === 'full_gpu') return 'full_gpu'
  return 'hot_lru'
}

function resolveModePreset(runtimeMode) {
  if (Object.prototype.hasOwnProperty.call(DEVICE_PRESETS, runtimeMode)) {
    return DEVICE_PRESETS[runtimeMode]
  }
  return runtimeMode === 'full128' ? DEVICE_PRESETS.full_gpu : DEVICE_PRESETS.hot_lru
}

// CPU-side Top-K / Top-P / Temperature / Repetition-Penalty sampler (used when temperature > 0)
function sampleFromLogitsCPU(
  logitsF32,
  {
    temperature = 0.7,
    topP = 0.9,
    topK = 50,
    repetitionPenalty = 1.08,
    recentIds = [],
    random = Math.random,
  } = {},
) {
  const V = logitsF32.length
  if (!(temperature > 1e-5) || topK === 1) {
    let bestIdx = 0
    let bestVal = -Infinity
    for (let i = 0; i < V; i++) {
      if (logitsF32[i] > bestVal) {
        bestVal = logitsF32[i]
        bestIdx = i
      }
    }
    return bestIdx
  }
  const repSet = repetitionPenalty > 1.0001 && recentIds.length > 0 ? new Set(recentIds.slice(-128)) : null
  const invT = 1.0 / temperature
  // Find top-K candidates in a single linear pass (V = 200K -> < 0.4 ms!)
  const K = Math.max(1, Math.min(topK > 0 ? topK : 64, 256, V))
  const candIdx = new Int32Array(K)
  const candVal = new Float32Array(K).fill(-Infinity)
  let minPos = 0
  let minVal = -Infinity
  for (let i = 0; i < V; i++) {
    let v = logitsF32[i]
    if (repSet && repSet.has(i)) {
      v = v > 0 ? v / repetitionPenalty : v * repetitionPenalty
    }
    if (v > minVal) {
      candIdx[minPos] = i
      candVal[minPos] = v
      minVal = candVal[0]
      minPos = 0
      for (let j = 1; j < K; j++) {
        if (candVal[j] < minVal) {
          minVal = candVal[j]
          minPos = j
        }
      }
    }
  }
  // Sort top-K descending
  const order = Array.from({ length: K }, (_, i) => i).sort((a, b) => candVal[b] - candVal[a])
  const maxLogit = candVal[order[0]]
  const probs = new Float32Array(K)
  let sumP = 0
  for (let i = 0; i < K; i++) {
    const p = Math.exp((candVal[order[i]] - maxLogit) * invT)
    probs[i] = p
    sumP += p
  }
  let cut = K
  if (topP > 0 && topP < 1.0) {
    let cdf = 0
    for (let i = 0; i < K; i++) {
      cdf += probs[i] / sumP
      if (cdf >= topP) {
        cut = i + 1
        break
      }
    }
  }
  let cutSum = 0
  for (let i = 0; i < cut; i++) cutSum += probs[i]
  let r = random() * cutSum
  for (let i = 0; i < cut; i++) {
    r -= probs[i]
    if (r <= 0) return candIdx[order[i]]
  }
  return candIdx[order[0]]
}

// Compute packed weight bytes per single expert for any GT-VQ4D or rotated-scalar mode
function moeWeightBytesPerExpert(mode, K, N, blkSize) {
  return N * rowBytes(mode, K, blkSize)
}

// Transform WGSL 1.0 shader source into optional `enable subgroups;` fast-path (eliminating 20 barriers/WG!)
function makeSubgroupShaderSource(wgslCode) {
  let s = 'enable subgroups;\n' + wgslCode
  s = s.replace(/var<workgroup>\s+red_smem\s*:\s*array<f32,\s*\d+>\s*;/, '')
  s = s.replace(
    /fn\s+reduce32\s*\(\s*val\s*:\s*f32\s*,\s*sg\s*:\s*u32\s*,\s*lane\s*:\s*u32\s*\)\s*->\s*f32\s*\{[\s\S]*?\n\}/,
    'fn reduce32(val: f32, sg: u32, lane: u32) -> f32 {\n    let _unused = sg + lane;\n    return subgroupAdd(val);\n}',
  )
  return s
}

class UniformSlab {
  constructor(device, maxSlots = SLAB_SLOTS) {
    this.device = device
    this.maxSlots = maxSlots
    this.buf = device.createBuffer({
      label: 'uniform_slab',
      size: maxSlots * UNIFORM_ALIGN,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.cpu = new ArrayBuffer(maxSlots * UNIFORM_ALIGN)
    this.u32 = new Uint32Array(this.cpu)
    this.f32 = new Float32Array(this.cpu)
    this.cursor = 0
  }

  reset() {
    this.cursor = 0
  }

  allocOffset(spec) {
    if (this.cursor >= this.maxSlots) {
      throw new Error(`UniformSlab overflow (maxSlots=${this.maxSlots})`)
    }
    const slot = this.cursor++
    const off = slot * UNIFORM_ALIGN
    const w0 = off >> 2
    for (let i = 0; i < spec.length; i++) {
      const item = spec[i]
      if (typeof item === 'number') {
        this.u32[w0 + i] = item >>> 0
      } else if (item && item.f !== undefined) {
        this.f32[w0 + i] = item.f
      } else {
        this.u32[w0 + i] = 0
      }
    }
    return off
  }

  flush() {
    if (this.cursor > 0) {
      this.device.queue.writeBuffer(this.buf, 0, this.cpu, 0, this.cursor * UNIFORM_ALIGN)
    }
  }
}

// Explicit storage binding specs ("r" = read-only-storage, "w" = storage) per entry point
// Enables hasDynamicOffset: true on binding 0 -> 100% GPUBindGroup reuse (0 createBindGroup/token)!
const ENTRY_BINDINGS = {
  'surgery:steer_main': ['r', 'w'],
  'surgery:affine_main': ['w'],
  'surgery:neurons_main': ['r', 'r', 'w'],
  'surgery:overlay_main': ['r', 'w', 'r', 'r', 'r', 'r'],
  'surgery:samples_main': ['r', 'r', 'r', 'w'],
  'surgery:control_main': ['r', 'w'],
  'r128_rotor:main': ['r', 'r', 'w'],
  'vq4d_qmv_dense:main': ['r', 'r', 'r', 'r', 'r', 'w'],
  'vq4d_qmv_dense_sg:main': ['r', 'r', 'r', 'r', 'r', 'w'],
  'vq4d_qmv_moe_lru:main': ['r', 'r', 'r', 'r', 'r', 'r', 'w'],
  'vq4d_qmv_moe_lru_sg:main': ['r', 'r', 'r', 'r', 'r', 'r', 'w'],
  'router_top8_softcap:matvec_main': ['r', 'r', 'w'],
  'router_top8_softcap:router_topk_main': ['r', 'r', 'w', 'w', 'r'],
  'router_top8_softcap:softcap_swiglu_main': ['r', 'r', 'w'],
  'router_top8_softcap:combine_routes_main': ['r', 'r', 'w'],
  'router_top8_softcap:combine_routes_masked_add_main': ['r', 'r', 'r', 'w'],
  'router_top8_softcap:resolve_moe_slots_gpu_main': ['r', 'r', 'w', 'w'],
  'sconv4_head_prep:short_conv4_main': ['r', 'r', 'r', 'w', 'w'],
  'sconv4_head_prep:dyn_short_conv4_main': ['r', 'r', 'r', 'w', 'w'],
  'sconv4_head_prep:head_prep_main': ['w', 'r'],
  'sdpa_local1024_sink:local_kv_write_main': ['r', 'r', 'w', 'w', 'w'],
  'sdpa_local1024_sink:local_sdpa_main': ['r', 'r', 'r', 'r', 'r', 'r', 'r', 'w'],
  'sdpa_global_gtkv_so4_sink:so4_r64_main': ['r', 'w'],
  'sdpa_global_gtkv_so4_sink:gtkv_write_main': ['r', 'r', 'w', 'w', 'w'],
  'sdpa_global_gtkv_so4_sink:global_sdpa_main': ['r', 'r', 'r', 'r', 'r', 'r', 'w'],
  'sdpa_global_gtkv_so4_sink:apply_attn_gate_main': ['w', 'r'],
  'attn_residual_rmsnorm:rmsnorm_main': ['r', 'r', 'w'],
  'attn_residual_rmsnorm:attn_residual_main': ['r', 'r', 'w'],
  'attn_residual_rmsnorm:msg_blend_main': ['r', 'r', 'r', 'r', 'w'],
  'attn_residual_rmsnorm:msg_blend_offset_main': ['r', 'r', 'r', 'r', 'w'],
  'attn_residual_rmsnorm:softcap_argmax_main': ['w', 'w'],
  'attn_residual_rmsnorm:copy_vec_offset_main': ['r', 'w'],
  'attn_residual_rmsnorm:ctrl_norm_pair_main': ['r', 'r', 'w'],
  'attn_residual_rmsnorm:ctrl_forget_gain_blend_main': ['r', 'r', 'r', 'r', 'r', 'w'],
}

export class Inkling2WebGPUEngine {
  constructor() {
    this.adapter = null
    this.device = null
    this.features = []
    this.limits = {}
    this.shaderErrors = []
    this.pipelines = {}
    this.bgls = {}
    this._bglPool = new Map()
    this._bgCache = new Map()
    this._bufIds = new WeakMap()
    this._nextBufId = 1

    this.useSubgroups = true // Auto-disabled if GPU lacks subgroups or subgroupSize != 32
    this.config = null
    this.textCfg = null
    this.manifest = null
    this.tokenizer = null
    this.runtimeMode = 'hot_lru' // "hot_lru" or "full_gpu"
    this.runtimeModeRaw = 'hot_lru'
    this.kvMode = 'gtkv_4bit_so4' // "gtkv_4bit_so4" or "fp32_exact"
    this.coldBacking = 'auto' // "auto" | "ram" | "opfs" | "range"
    this.maxGlobalSlots = 512
    this.localWindowCap = null
    this.requestedHotExperts = null
    this.activeHotExpertsPerLayer = 0
    this.activeLruSlotsPerLayer = 0
    this.opfsWorkerActive = false
    this.isBaseModel = false

    // Exact WebGPU GPUBuffer byte ledger (STRICT GPU VRAM ONLY!)
    this.gpuBytes = {
      dense: 0,
      hotMoe: 0,
      coldOrLruMoe: 0,
      kvCache: 0,
      scratch: 0,
      total: 0,
    }
    this.coldRamBytes = 0 // Passive host-RAM Uint8Array bytes (0.00 MiB on iPhone!)
    this.embedRamBytes = 0

    // Loaded GPU resources
    this.codebooksGPU = {}
    this.codebooksCPU = {}
    this.r128SignsCPU = null
    this.r64SignsCPU = null
    this.r128SignsGPU = null
    this.r64SignsGPU = null
    this.embedShard = null
    this.hotShards = new Map()
    this.coldShards = new Map()
    this._stageFullLogits = null
    this.layers = []
    this.globalFixed = {}
    this.lmHead = null
    this.scratch = {}
    this.kvCaches = []
    this.convStates = []
    this.slab = null
    this._allocatedBuffers = []
    this._loadedOpfsHits = 0
    this._loadedOpfsPersisted = 0
    this._loadedOpfsFallbacks = 0
    this._loadedFallbackReason = null
    this._loadedTotalShards = 0
    this.tokenizerError = null
    this.loadedManifestTag = null

    // Telemetry
    this.lruStats = {
      hotHits: 0,
      lruHits: 0,
      lruMisses: 0,
      coldBytesUploaded: 0,
      coldMultiBatches: 0,
    }
    this.lastTokenStats = {
      computePasses: 0,
      submits: 0,
      mapAsyncCalls: 0,
    }
  }

  static resolveModelUrl({
    source = 'local',
    repoId = 'scasella91/Inkling-2-Mini-GT-VQ4D-WebGPU',
    revision = 'main',
    localUrl = '/model',
  } = {}) {
    if (source === 'hf') return buildHuggingFaceModelUrl(repoId, revision)
    if (source === 'toy') return '/toy_parity_model'
    return localUrl
  }

  static async clearOpfsCache(namespace = null) {
    return clearOpfsCache(namespace)
  }

  static async getOpfsCacheSummary(namespace = null) {
    return getOpfsCacheSummary(namespace)
  }

  static async getStorageQuotaSummary() {
    return getStorageQuotaSummary()
  }

  static getNetStats() {
    return getNetStats()
  }

  static resetNetStats() {
    resetNetStats()
  }

  _bufId(buf) {
    let id = this._bufIds.get(buf)
    if (!id) {
      id = this._nextBufId++
      this._bufIds.set(buf, id)
    }
    return id
  }

  _registerOwnedBuffer(buf) {
    if (buf) this._allocatedBuffers.push(buf)
    return buf
  }

  _trackBuf(category, size, usage, label = '') {
    const aligned = align4(size)
    const buf = this.device.createBuffer({ label: label || category, size: aligned, usage })
    this._allocatedBuffers.push(buf)
    this.gpuBytes[category] += aligned
    this.gpuBytes.total += aligned
    return buf
  }

  _getBGLForSpec(spec) {
    const key = spec.join('')
    let bgl = this._bglPool.get(key)
    if (!bgl) {
      const entries = [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
      ]
      for (let i = 0; i < spec.length; i++) {
        entries.push({
          binding: i + 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: spec[i] === 'w' ? 'storage' : 'read-only-storage' },
        })
      }
      bgl = this.device.createBindGroupLayout({ label: `bgl_${key}`, entries })
      this._bglPool.set(key, bgl)
    }
    return bgl
  }

  async initWebGPU() {
    if (!navigator.gpu) {
      throw new Error('WebGPU navigator.gpu unavailable (requires Chrome/Safari WebGPU in secure context).')
    }
    this.adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!this.adapter) {
      throw new Error('WebGPU requestAdapter() returned null.')
    }
    this.features = Array.from(this.adapter.features)
    const maxBuf = Math.min(this.adapter.limits.maxBufferSize, 256 * 1024 * 1024) // Strict <= 256 MiB Safari cap!
    const maxBind = Math.min(this.adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024)

    // Probe optional features safely (never require them so Safari without subgroups/f16 works cleanly!)
    const optFeatures = []
    if (this.adapter.features.has('shader-f16')) optFeatures.push('shader-f16')
    if (this.adapter.features.has('subgroups')) optFeatures.push('subgroups')

    this.device = await this.adapter.requestDevice({
      requiredFeatures: optFeatures,
      requiredLimits: {
        maxBufferSize: maxBuf,
        maxStorageBufferBindingSize: maxBind,
      },
    })
    this.device.lost.then(({ reason, message }) => {
      if (reason !== 'destroyed') this.shaderErrors.push('WebGPU device lost. Reload the model. ' + message)
    })
    this.device.addEventListener('uncapturederror', ev => {
      this.shaderErrors.push(`WebGPU error: ${ev.error.message}`)
    })
    const info = this.adapter.info || {}
    const sgMin = Number(info.subgroupMinSize || 0)
    const sgMax = Number(info.subgroupMaxSize || 0)
    const hasSubgroups = this.device.features.has('subgroups')
    const subgroupSize32 = hasSubgroups && sgMin === 32 && sgMax === 32

    this.limits = {
      maxBufferSize: this.device.limits.maxBufferSize,
      maxStorageBufferBindingSize: this.device.limits.maxStorageBufferBindingSize,
      maxStorageBuffersPerShaderStage: this.device.limits.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupStorageSize: this.device.limits.maxComputeWorkgroupStorageSize,
      hasShaderF16: this.device.features.has('shader-f16'),
      hasSubgroups,
      subgroupMinSize: sgMin || null,
      subgroupMaxSize: sgMax || null,
      subgroupSize32,
      subgroupsCompiled: false,
    }

    await this._compileAllShaders()
    this.useSubgroups = Boolean(this.limits.subgroupsCompiled)
    return this.limits
  }

  async _compileShaderFromCode(name, code, entryPoints, { optional = false } = {}) {
    const mod = this.device.createShaderModule({ label: name, code })
    const localErrors = []
    if (mod.getCompilationInfo) {
      const info = await mod.getCompilationInfo()
      for (const msg of info.messages) {
        if (msg.type === 'error') {
          localErrors.push(`${name}:${msg.lineNum}: ${msg.message}`)
        }
      }
    }
    if (localErrors.length > 0) {
      if (optional) return false
      this.shaderErrors.push(...localErrors)
      return false
    }
    for (const ep of entryPoints) {
      const pipeKey = `${name}:${ep}`
      const spec = ENTRY_BINDINGS[pipeKey]
      if (!spec) throw new Error(`Missing ENTRY_BINDINGS spec for ${pipeKey}`)
      const bgl = this._getBGLForSpec(spec)
      const layout = this.device.createPipelineLayout({ label: `pl_${pipeKey}`, bindGroupLayouts: [bgl] })
      this.bgls[pipeKey] = bgl
      this.pipelines[pipeKey] = await this.device.createComputePipelineAsync({
        label: pipeKey,
        layout,
        compute: { module: mod, entryPoint: ep },
      })
    }
    return true
  }

  async _compileShader(name, entryPoints) {
    const code = SHADERS[name]
    await this._compileShaderFromCode(name, code, entryPoints, { optional: false })
    return code
  }

  async _compileAllShaders() {
    this.shaderErrors = []
    this._bglPool.clear()
    this._bgCache.clear()

    const [, denseCode, moeCode] = await Promise.all([
      this._compileShader('r128_rotor', ['main']),
      this._compileShader('vq4d_qmv_dense', ['main']),
      this._compileShader('vq4d_qmv_moe_lru', ['main']),
      this._compileShader('surgery', [
        'steer_main',
        'overlay_main',
        'affine_main',
        'neurons_main',
        'samples_main',
        'control_main',
      ]),
      this._compileShader('router_top8_softcap', [
        'matvec_main',
        'router_topk_main',
        'softcap_swiglu_main',
        'combine_routes_main',
        'combine_routes_masked_add_main',
        'resolve_moe_slots_gpu_main',
      ]),
      this._compileShader('sconv4_head_prep', ['short_conv4_main', 'dyn_short_conv4_main', 'head_prep_main']),
      this._compileShader('sdpa_local1024_sink', ['local_kv_write_main', 'local_sdpa_main']),
      this._compileShader('sdpa_global_gtkv_so4_sink', [
        'so4_r64_main',
        'gtkv_write_main',
        'global_sdpa_main',
        'apply_attn_gate_main',
      ]),
      this._compileShader('attn_residual_rmsnorm', [
        'rmsnorm_main',
        'attn_residual_main',
        'msg_blend_main',
        'msg_blend_offset_main',
        'softcap_argmax_main',
        'copy_vec_offset_main',
        'ctrl_norm_pair_main',
        'ctrl_forget_gain_blend_main',
      ]),
    ])

    // Optional WGSL subgroups fast-path (compiled ONLY when subgroupSize === 32!)
    if (this.limits.subgroupSize32) {
      try {
        const ok1 = await this._compileShaderFromCode(
          'vq4d_qmv_dense_sg',
          makeSubgroupShaderSource(denseCode),
          ['main'],
          { optional: true },
        )
        const ok2 = await this._compileShaderFromCode(
          'vq4d_qmv_moe_lru_sg',
          makeSubgroupShaderSource(moeCode),
          ['main'],
          { optional: true },
        )
        this.limits.subgroupsCompiled = Boolean(ok1 && ok2)
      } catch (_sgErr) {
        this.limits.subgroupsCompiled = false
      }
    }

    if (this.shaderErrors.length > 0) {
      throw new Error(`WGSL compilation errors:\n${this.shaderErrors.join('\n')}`)
    }
  }

  _computeManifestTag(manifest) {
    const shards = Object.entries(manifest.shard_bytes || {}).sort(([a], [b]) => a.localeCompare(b))
    const sig = JSON.stringify([
      manifest.format || '',
      manifest.seed || 0,
      manifest.total_safetensors_bytes || 0,
      shards,
      (manifest.r128_signs || []).slice(0, 16),
    ])
    let h = 2166136261 >>> 0
    for (let i = 0; i < sig.length; i++) {
      h ^= sig.charCodeAt(i)
      h = Math.imul(h, 16777619) >>> 0
    }
    return `m${h.toString(16).padStart(8, '0')}`
  }

  _resetMemoryLedgers() {
    for (const buf of this._allocatedBuffers) {
      if (buf && typeof buf.destroy === 'function') {
        try {
          buf.destroy()
        } catch (_e) {}
      }
    }
    this._allocatedBuffers = []
    this.slab = null
    this._bufIds = new WeakMap()
    this._nextBufId = 1
    this.gpuBytes = { dense: 0, hotMoe: 0, coldOrLruMoe: 0, kvCache: 0, scratch: 0, total: 0 }
    this.coldRamBytes = 0
    this.embedRamBytes = 0
    this.hotShards.clear()
    this.coldShards.clear()
    this._stageFullLogits = null
    this._bgCache.clear()
    this._loadedOpfsHits = 0
    this._loadedOpfsPersisted = 0
    this._loadedOpfsFallbacks = 0
    this._loadedFallbackReason = null
    this._loadedTotalShards = 0
    this.tokenizerError = null
    this.loadedManifestTag = null
    this.layers = []
    this.kvCaches = []
    this.convStates = []
    this.scratch = {}
    this.tapsBuffer = null
    this.tapsStage = null
    this.hookBuffer = null
    this.weights = null
    this.embedShard = null
  }

  async loadModel(
    modelBaseUrl = '/model',
    {
      runtimeMode = 'hot_lru',
      kvMode = 'gtkv_4bit_so4',
      maxHotExperts = null,
      maxGlobalSlots = null,
      localWindowCap = null,
      lruSlots = null,
      useOpfs = true,
      cacheInOpfs = false,
      cacheNamespace = null,
      coldBacking = null, // null -> preset default ("opfs" on iPhone, "auto" on Desktop)
      authToken = null,
      useSubgroups = null,
      onProgress = null,
      signal,
    } = {},
  ) {
    signal?.throwIfAborted()
    if (!this.device) await this.initWebGPU()
    await closeOpfsWorkerHandles()
    this._resetMemoryLedgers()
    resetNetStats()

    if (!['gtkv_4bit_so4', 'fp32_exact'].includes(kvMode)) throw Error('Unknown KV cache format')
    const preset = resolveModePreset(runtimeMode)
    this.runtimeModeRaw = runtimeMode
    this.runtimeMode = normalizeRuntimeMode(preset.runtimeMode || runtimeMode)
    this.kvMode = kvMode
    const effColdBacking = coldBacking !== null ? coldBacking : preset.coldBacking
    this.coldBacking = effColdBacking
    this.requestedHotExperts = maxHotExperts !== null ? maxHotExperts : preset.maxHotExperts
    this.localWindowCap = localWindowCap !== null ? localWindowCap : preset.localWindowCap
    const effLruOverride = lruSlots !== null ? lruSlots : preset.lruSlots
    const effGlobalOverride = maxGlobalSlots !== null ? maxGlobalSlots : preset.maxGlobalSlots

    if (useSubgroups !== null) {
      this.useSubgroups = Boolean(useSubgroups && this.limits.subgroupsCompiled)
    } else {
      this.useSubgroups = Boolean(this.limits.subgroupsCompiled)
    }

    const cleanBase = new URL(modelBaseUrl, location.href).href.replace(/\/+$/, '')
    const isFullGpu = this.runtimeMode === 'full_gpu'
    // On iPhone / mobile ("opfs" coldBacking), NEVER cache Cold or Embed shards in JS Host RAM (0.00 MiB RAM!)
    const wantColdRam = !isFullGpu && (effColdBacking === 'auto' || effColdBacking === 'ram')
    const wantEmbedRam = effColdBacking === 'auto' || effColdBacking === 'ram'
    const progress = (msg, frac, extra = null) => {
      signal?.throwIfAborted()
      if (onProgress) onProgress(msg, frac, extra)
    }
    const authHdrs = makeAuthHeaders(authToken)

    progress('Fetching config.json & gt_vq4d_manifest.json...', 0.02)
    const [cfgResp, manResp] = await Promise.all([
      fetch(`${cleanBase}/config.json`, { signal, headers: authHdrs, cache: 'no-store' }),
      fetch(`${cleanBase}/gt_vq4d_manifest.json`, { signal, headers: authHdrs, cache: 'no-store' }),
    ])
    if (!cfgResp.ok) {
      const hint = cfgResp.status === 401 ? ' (Private HF repo — enter your HF Read Token)' : ''
      throw new Error(`Failed to fetch config.json (HTTP ${cfgResp.status})${hint}`)
    }
    if (!manResp.ok) {
      const hint = manResp.status === 401 ? ' (Private HF repo — enter your HF Read Token)' : ''
      throw new Error(`Failed to fetch gt_vq4d_manifest.json (HTTP ${manResp.status})${hint}`)
    }
    this.config = await cfgResp.json()
    this.manifest = await manResp.json()
    this.textCfg = this.config.text_config || this.config
    this.isBaseModel =
      this.config.model_variant === 'base' ||
      this.manifest.model_variant === 'base' ||
      Number(this.config.eos_token_id) === 199999
    this.loadedManifestTag = this._computeManifestTag(this.manifest)
    const ns = sanitizeCacheNamespace(cacheNamespace || `${this.loadedManifestTag}_${cleanBase}`)
    const workerCli = useOpfs && cacheInOpfs ? await getOpfsWorkerClient() : null
    this.opfsWorkerActive = Boolean(workerCli)

    const tc = this.textCfg
    const nLayers = tc.num_hidden_layers
    const hidden = tc.hidden_size
    const headDim = tc.head_dim
    const nExp = tc.n_routed_experts

    if (
      nLayers !== 24 ||
      tc.loop_config?.core_start !== 6 ||
      tc.loop_config.core_end !== 18 ||
      ![64, 128].includes(headDim) ||
      hidden % 64 ||
      hidden > 2304 ||
      tc.num_attention_heads > 24 ||
      nExp > 128 ||
      tc.num_experts_per_tok > 8 ||
      tc.d_rel > 32 ||
      !this.manifest.modules
    )
      throw Error('Expected an Inkling-2 GT-VQ4D text checkpoint')
    // Layer execution schedule (24 -> 48 visits)
    const loop = tc.loop_config
    this.layerIndices = []
    if (loop) {
      for (let i = 0; i < loop.core_start; i++) this.layerIndices.push(i)
      for (let p = 0; p < loop.num_passes; p++) {
        for (let i = loop.core_start; i < loop.core_end; i++) this.layerIndices.push(i)
      }
      for (let i = loop.core_end; i < nLayers; i++) this.layerIndices.push(i)
    } else {
      for (let i = 0; i < nLayers; i++) this.layerIndices.push(i)
    }
    this.localSet = new Set(tc.local_layer_ids || [])
    this.isSlidingLayer = li => (this.localSet.size > 0 ? this.localSet.has(li) : (li + 1) % 6 !== 0)

    if (effGlobalOverride !== null) {
      this.maxGlobalSlots = hidden >= 1024 ? effGlobalOverride : Math.min(64, effGlobalOverride)
    } else {
      this.maxGlobalSlots = hidden >= 1024 ? 1024 : 64
    }

    // Load optional BPE tokenizer (skip 404 probe on tiny toy parity models without tokenizer)
    this.tokenizerError = null
    if (hidden >= 1024 || this.manifest.has_tokenizer) {
      try {
        this.tokenizer = await PureJSBPETokenizer.loadFromUrl(`${cleanBase}/tokenizer.json`, {
          authToken,
          signal,
          useOpfs: Boolean(useOpfs && cacheInOpfs && hidden >= 1024),
          cacheNamespace: ns,
        })
      } catch (tokErr) {
        signal?.throwIfAborted()
        this.tokenizer = null
        if (hidden >= 1024) {
          this.tokenizerError = String((tokErr && tokErr.message) || tokErr)
        }
      }
    } else {
      this.tokenizer = null
    }

    // Upload R_128 & R_64 sign vectors
    this.r128SignsCPU = new Float32Array(this.manifest.r128_signs)
    this.r128SignsGPU = this._trackBuf(
      'dense',
      128 * 4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      'r128_signs',
    )
    this.device.queue.writeBuffer(this.r128SignsGPU, 0, this.r128SignsCPU)
    if (this.manifest.r64_signs) {
      this.r64SignsCPU = new Float32Array(this.manifest.r64_signs)
      this.r64SignsGPU = this._trackBuf(
        'dense',
        64 * 4,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        'r64_signs',
      )
      this.device.queue.writeBuffer(this.r64SignsGPU, 0, this.r64SignsCPU)
    }

    const shardBytesMap = this.manifest.shard_bytes || {}
    const totalBytes = Object.values(shardBytesMap).reduce((n, x) => n + x, 0)
    let complete = 0
    const handles = []
    const download = shard => (done, total, cached) => {
      if (cached || signal?.aborted) return
      const fraction = totalBytes ? (complete + done) / totalBytes : done / total
      onProgress?.('Downloading ' + shard, 0.05 + 0.91 * Math.min(1, fraction || 0), {
        shard,
        done,
        total,
        remaining: Math.max(0, (totalBytes ? totalBytes - complete : total) - done),
      })
    }
    const trackShard = h => {
      handles.push(h)
      this._loadedTotalShards += 1
      if (h.opfsCacheHit) this._loadedOpfsHits += 1
      if (h.opfsPersisted) this._loadedOpfsPersisted += 1
      if (h.opfsFallbackReason) {
        this._loadedOpfsFallbacks += 1
        if (!this._loadedFallbackReason) this._loadedFallbackReason = h.opfsFallbackReason
      }
    }

    // 1. Mount CPU/OPFS-offloaded embed_cpu.safetensors (0.00 MiB GPU VRAM; 0.00 MiB JS RAM on iPhone!)
    const embShardName = this.manifest.shards.embed_cpu
    progress(`Mounting ${wantEmbedRam ? 'CPU' : 'OPFS'}-offloaded ${embShardName} (0 MiB GPU)...`, 0.05)
    this.embedShard = await SafetensorsShardHandle.open(cleanBase, embShardName, {
      useOpfs,
      cacheInOpfs,
      cacheInRam: wantEmbedRam,
      cacheNamespace: ns,
      expectedBytes: shardBytesMap[embShardName] || 0,
      signal,
      onChunkProgress: download(embShardName),
      authToken,
    })
    trackShard(this.embedShard)
    if (this.embedShard.ramCache) {
      this.embedRamBytes = this.embedShard.ramCache.byteLength
    }

    complete += this.embedShard.totalBytes
    // 2. Stream Dense shards into GPU buffers (strictly <= 124 MiB per buffer on iPhone!)
    const denseTracker = {
      add: b => {
        this.gpuBytes.dense += b
        this.gpuBytes.total += b
      },
    }
    const denseShards = this.manifest.shards.dense
    const denseMap = new Map()
    for (let si = 0; si < denseShards.length; si++) {
      const shName = denseShards[si]
      progress(
        `Streaming dense shard ${si + 1}/${denseShards.length} (${shName})...`,
        0.07 + 0.14 * (si / Math.max(1, denseShards.length)),
        { shard: shName, group: 'dense' },
      )
      const handle = await SafetensorsShardHandle.open(cleanBase, shName, {
        useOpfs,
        cacheInOpfs,
        cacheInRam: false,
        cacheNamespace: ns,
        expectedBytes: shardBytesMap[shName] || 0,
        signal,
        onChunkProgress: download(shName),
        authToken,
      })
      trackShard(handle)
      for (const k of Object.keys(handle.header)) {
        if (k === '__metadata__') continue
        if (k.startsWith('codebooks_4d.')) {
          const rawBytes = await handle.readTensorBytes(k)
          const u16 = new Uint16Array(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength >> 1)
          this.codebooksCPU[k.split('.')[1].replace(/^c/, 'vq')] =
            typeof Float16Array === 'function'
              ? new Float16Array(u16.slice().buffer)
              : Float32Array.from(u16, f16BitsToF32)
        }
        const extraUsage = GPUBufferUsage.COPY_SRC
        const uploaded = await handle.uploadTensorToGPUBuffer(
          this.device,
          k,
          GPUBufferUsage.STORAGE | extraUsage,
          denseTracker,
        )
        this._registerOwnedBuffer(uploaded.buffer)
        denseMap.set(k, uploaded)
      }
      complete += handle.totalBytes
    }

    this.denseMap = denseMap
    this.codebooksGPU = {
      vq5: denseMap.get('codebooks_4d.c5').buffer,
      vq6: denseMap.get('codebooks_4d.c6').buffer,
      vq8: denseMap.get('codebooks_4d.c8').buffer,
      sc3: denseMap.get('codebooks_4d.sc3').buffer,
      sc4: denseMap.get('codebooks_4d.sc4').buffer,
    }

    const _getQuantDense = modPath => {
      const m = this.manifest.modules[modPath]
      return {
        mp: modPath,
        mode: m.mode,
        modeId: MODE_TO_ID[m.mode],
        K: m.input_dims,
        N: m.output_dims,
        blockSize: m.input_dims % 128 === 0 ? 128 : 64,
        w: denseMap.get(`${modPath}.weight`).buffer,
        u8: denseMap.get(`${modPath}.scales_u8`).buffer,
        rs: denseMap.get(`${modPath}.row_scale`).buffer,
        cb: this.codebooksGPU[m.mode],
      }
    }

    const _getRaw = key => {
      const obj = denseMap.get(key)
      if (!obj) return null
      return { buffer: obj.buffer, dtype: dtypeCode(obj.info.dtype), shape: obj.info.shape }
    }

    this.globalFixed = {
      embedNorm: _getRaw('language_model.model.embed_norm.weight'),
      finalNorm: _getRaw('language_model.model.norm.weight'),
      finalQuery: _getRaw('language_model.model.final_input.query'),
      messageQueries: _getRaw('language_model.model.message_queries'),
    }
    this.msgQueriesByCoreIdx = []
    if (loop && this.globalFixed.messageQueries) {
      const nCore = loop.core_end - loop.core_start
      const sliceBytes = 4 * hidden * 4
      const enc = this.device.createCommandEncoder()
      for (let c = 0; c < nCore; c++) {
        const b = this._trackBuf(
          'dense',
          sliceBytes,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          `msgQ_${c}`,
        )
        enc.copyBufferToBuffer(this.globalFixed.messageQueries.buffer, c * sliceBytes, b, 0, sliceBytes)
        this.msgQueriesByCoreIdx.push(b)
      }
      this.device.queue.submit([enc.finish()])
    }
    this.lmHead = _getQuantDense('language_model.lm_head')

    // 3. Stream Hot-K MoE shards into GPU buffers (supports dynamic Hot-36 -> Hot-4/8/16 slicing for 8 GB iPhone!)
    const hotTracker = {
      add: b => {
        this.gpuBytes.hotMoe += b
        this.gpuBytes.total += b
      },
    }
    const hotMap = new Map()
    const hotHandleByTensor = new Map()
    const gpuHotCountByLayer = new Int32Array(nLayers)
    for (let li = 0; li < nLayers; li++) {
      const hAll = this.manifest.hot_indices_by_layer[String(li)]
      const base = `language_model.model.layers.${li}.mlp.switch_mlp.`
      const sym = ['gate_proj', 'up_proj', 'down_proj'].every(pn => {
        const m = this.manifest.modules[base + pn]
        return m && m.hot_mode === m.cold_mode
      })
      if (!isFullGpu && this.requestedHotExperts !== null && this.requestedHotExperts < hAll.length && sym) {
        gpuHotCountByLayer[li] = Math.max(1, Math.min(this.requestedHotExperts, hAll.length))
      } else {
        gpuHotCountByLayer[li] = hAll.length
      }
    }
    this.activeHotExpertsPerLayer = nLayers > 0 ? gpuHotCountByLayer[0] : 0

    const hotShards = this.manifest.shards.hot_moe
    for (let si = 0; si < hotShards.length; si++) {
      const shName = hotShards[si]
      progress(
        `Streaming Hot GPU shard ${si + 1}/${hotShards.length} (${shName})...`,
        0.22 + 0.34 * (si / Math.max(1, hotShards.length)),
        { shard: shName, group: 'hot_moe' },
      )
      const handle = await SafetensorsShardHandle.open(cleanBase, shName, {
        useOpfs,
        cacheInOpfs,
        cacheInRam: wantColdRam && this.requestedHotExperts !== null,
        cacheNamespace: ns,
        expectedBytes: shardBytesMap[shName] || 0,
        signal,
        onChunkProgress: download(shName),
        authToken,
      })
      trackShard(handle)
      if (handle.ramCache) {
        this.coldRamBytes += handle.ramCache.byteLength
      }
      this.hotShards.set(shName, handle)
      for (const k of Object.keys(handle.header)) {
        if (k === '__metadata__') continue
        hotHandleByTensor.set(k, handle)
        const dotIdx = k.lastIndexOf('.')
        const mp = k.slice(0, dotIdx)
        const suf = k.slice(dotIdx + 1)
        const meta = this.manifest.modules[mp]
        let uploaded
        if (meta && meta.category === 'moe' && gpuHotCountByLayer[meta.layer_idx] < meta.n_hot) {
          const keepN = gpuHotCountByLayer[meta.layer_idx]
          const blkSize = meta.input_dims % 128 === 0 ? 128 : 64
          const nBlk = meta.input_dims / blkSize
          let expBytes = 0
          if (suf === 'hot_weight')
            expBytes = moeWeightBytesPerExpert(meta.hot_mode, meta.input_dims, meta.output_dims, blkSize)
          else if (suf === 'hot_scales_u8') expBytes = meta.output_dims * nBlk
          else if (suf === 'hot_row_scale') expBytes = meta.output_dims * 2
          uploaded = await handle.uploadTensorSubRangeToGPUBuffer(
            this.device,
            k,
            0,
            keepN * expBytes,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            hotTracker,
          )
        } else {
          uploaded = await handle.uploadTensorToGPUBuffer(
            this.device,
            k,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            hotTracker,
          )
        }
        this._registerOwnedBuffer(uploaded.buffer)
        hotMap.set(k, uploaded)
      }
      complete += handle.totalBytes
    }

    // 4. Mount Cold-(128-K) MoE shards:
    //    - full_gpu -> upload all Cold buffers into GPU for Zero-IPC 1-Submit Turbo!
    //    - iPhone OPFS -> keep Cold shards strictly in NVMe OPFS (0.00 MiB GPU, 0.00 MiB Host RAM!)
    const effLruSlots = effLruOverride !== null ? effLruOverride : this.manifest.lru_slots_per_layer || 8
    const coldTracker = {
      add: b => {
        this.gpuBytes.coldOrLruMoe += b
        this.gpuBytes.total += b
      },
    }
    const coldGPUFull = new Map()
    const coldHandleByTensor = new Map()
    const coldShards = this.manifest.shards.cold_moe
    for (let si = 0; si < coldShards.length; si++) {
      const shName = coldShards[si]
      progress(
        isFullGpu
          ? `Streaming Cold GPU Turbo shard ${si + 1}/${coldShards.length} (${shName})...`
          : `Caching Cold shard ${si + 1}/${coldShards.length} (${shName}, ${wantColdRam ? 'Host RAM' : 'OPFS NVMe 0 MiB RAM'})...`,
        0.58 + 0.38 * (si / Math.max(1, coldShards.length)),
        { shard: shName, group: 'cold_moe' },
      )
      const handle = await SafetensorsShardHandle.open(cleanBase, shName, {
        useOpfs,
        cacheInOpfs,
        cacheInRam: wantColdRam,
        cacheNamespace: ns,
        expectedBytes: shardBytesMap[shName] || 0,
        signal,
        onChunkProgress: download(shName),
        authToken,
      })
      trackShard(handle)
      if (handle.ramCache) {
        this.coldRamBytes += handle.ramCache.byteLength
      }
      this.coldShards.set(shName, handle)
      for (const k of Object.keys(handle.header)) {
        if (k === '__metadata__') continue
        if (isFullGpu) {
          const uploaded = await handle.uploadTensorToGPUBuffer(
            this.device,
            k,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            coldTracker,
          )
          this._registerOwnedBuffer(uploaded.buffer)
          coldGPUFull.set(k, uploaded)
        }
        coldHandleByTensor.set(k, handle)
      }
      complete += handle.totalBytes
    }

    // 5. Assemble 24 physical layer descriptors + per-layer LRU rings + dynamic demoted-hot cold routing!
    this.layers = []
    for (let li = 0; li < nLayers; li++) {
      const base = `language_model.model.layers.${li}.`
      const isSliding = this.isSlidingLayer(li)
      const hotIdsAll = this.manifest.hot_indices_by_layer[String(li)]
      const hotAllSet = new Set(hotIdsAll)
      const gpuHotN = gpuHotCountByLayer[li]
      const hotIds = hotIdsAll.slice(0, gpuHotN)
      const demotedHotIds = hotIdsAll.slice(gpuHotN)
      const coldIdsOrig = []
      for (let e = 0; e < nExp; e++) if (!hotAllSet.has(e)) coldIdsOrig.push(e)
      const coldIds = demotedHotIds.concat(coldIdsOrig)
      const nDemotedHot = demotedHotIds.length

      const hotSlotOfExpert = new Int32Array(nExp).fill(-1)
      const coldIdxOfExpert = new Int32Array(nExp).fill(-1)
      hotIds.forEach((e, pos) => {
        hotSlotOfExpert[e] = pos
      })
      coldIds.forEach((e, pos) => {
        coldIdxOfExpert[e] = pos
      })

      let expertSlotMapGPU = null
      if (isFullGpu) {
        const packedMap = new Int32Array(2 * nExp)
        packedMap.set(hotSlotOfExpert, 0)
        packedMap.set(coldIdxOfExpert, nExp)
        expertSlotMapGPU = this._trackBuf(
          'dense',
          packedMap.byteLength,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          `expMap_${li}`,
        )
        this.device.queue.writeBuffer(expertSlotMapGPU, 0, packedMap)
      }

      const isLoopedCore = Boolean(loop && li >= loop.core_start && li < loop.core_end)
      let layerLruSlots = !isFullGpu ? Math.min(effLruSlots, coldIds.length) : coldIds.length
      if (!isFullGpu && isLoopedCore && effLruSlots < 8 && coldIds.length >= 8 && hidden >= 1024) {
        layerLruSlots = Math.min(8, coldIds.length)
      }
      if (li === 0) this.activeLruSlotsPerLayer = layerLruSlots

      const layerObj = {
        idx: li,
        isSliding,
        isBlockBoundary: li % tc.n_layers_per_attn_res_block === 0,
        attnResQuery: _getRaw(`${base}attention_input.query`),
        mlpResQuery: _getRaw(`${base}mlp_input.query`),
        inNorm: isSliding ? _getRaw(`${base}input_layernorm.weight`) : null,
        qNorm: isSliding ? null : _getRaw(`${base}q_input_layernorm.weight`),
        kNorm: isSliding ? null : _getRaw(`${base}k_input_layernorm.weight`),
        vNorm: isSliding ? null : _getRaw(`${base}v_input_layernorm.weight`),
        postAttnNorm: _getRaw(`${base}post_attention_layernorm.weight`),
        attnSconvW: _getRaw(`${base}attn_sconv.conv.weight`),
        mlpSconvW: _getRaw(`${base}mlp_sconv.conv.weight`),
        controllers: null,
        attn: {
          qProj: _getQuantDense(`${base}self_attn.q_proj`),
          kProj: _getQuantDense(`${base}self_attn.k_proj`),
          vProj: _getQuantDense(`${base}self_attn.v_proj`),
          oProj: _getQuantDense(`${base}self_attn.o_proj`),
          gateProj: _getQuantDense(`${base}self_attn.gate_proj`),
          rProj: _getQuantDense(`${base}self_attn.r_proj`),
          sinkProj: _getRaw(`${base}self_attn.sink_proj.weight`),
          qScale: _getRaw(`${base}self_attn.q_scale`),
          relScale: _getRaw(`${base}self_attn.rel_scale`),
          relProj: _getRaw(`${base}self_attn.rel_proj`),
          kSconvW: isSliding ? _getRaw(`${base}self_attn.k_sconv.conv.weight`) : null,
          vSconvW: isSliding ? _getRaw(`${base}self_attn.v_sconv.conv.weight`) : null,
          kDynStatic: isSliding ? null : _getRaw(`${base}self_attn.k_sconv.static_weight`),
          kDynProj: isSliding ? null : _getRaw(`${base}self_attn.k_sconv.weight_proj.weight`),
          vDynStatic: isSliding ? null : _getRaw(`${base}self_attn.v_sconv.static_weight`),
          vDynProj: isSliding ? null : _getRaw(`${base}self_attn.v_sconv.weight_proj.weight`),
        },
        router: {
          gateWeight: _getRaw(`${base}mlp.gate_weight`),
          bias: _getRaw(`${base}mlp.e_score_correction_bias`),
        },
        hotSlotOfExpert,
        coldIdxOfExpert,
        expertSlotMapGPU,
        nHot: hotIds.length,
        nDemotedHot,
        nCold: coldIds.length,
        lruSlots: layerLruSlots,
        lruSlotOfCold: new Int32Array(coldIds.length).fill(-1),
        lruColdInSlot: new Int32Array(Math.max(1, layerLruSlots)).fill(-1),
        lruTick: new Float64Array(Math.max(1, layerLruSlots)),
        lruClock: 0,
        moe: {},
      }

      if (loop && li >= loop.core_start && li < loop.core_end) {
        layerObj.controllers = {}
        for (const cname of ['attn', 'k', 'v', 'mlp']) {
          layerObj.controllers[cname] = {
            down: _getRaw(`${base}controllers.${cname}.down_weight`),
            forget: _getRaw(`${base}controllers.${cname}.forget_weight`),
            gain: _getRaw(`${base}controllers.${cname}.gain_weight`),
          }
        }
      }

      for (const pname of ['gate_proj', 'up_proj', 'down_proj']) {
        const mp = `${base}mlp.switch_mlp.${pname}`
        const meta = this.manifest.modules[mp]
        const blkSize = meta.input_dims % 128 === 0 ? 128 : 64
        const nBlk = meta.input_dims / blkSize
        const coldWExpBytes = moeWeightBytesPerExpert(
          meta.cold_mode,
          meta.input_dims,
          meta.output_dims,
          blkSize,
        )
        const coldU8ExpBytes = meta.output_dims * nBlk
        const coldRsExpBytes = meta.output_dims * 2

        let coldBufW, coldBufU8, coldBufRs
        if (isFullGpu) {
          coldBufW = coldGPUFull.get(`${mp}.cold_weight`).buffer
          coldBufU8 = coldGPUFull.get(`${mp}.cold_scales_u8`).buffer
          coldBufRs = coldGPUFull.get(`${mp}.cold_row_scale`).buffer
        } else {
          const L = layerObj.lruSlots
          coldBufW = this._trackBuf(
            'coldOrLruMoe',
            L * coldWExpBytes,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          )
          coldBufU8 = this._trackBuf(
            'coldOrLruMoe',
            L * coldU8ExpBytes,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          )
          coldBufRs = this._trackBuf(
            'coldOrLruMoe',
            L * coldRsExpBytes,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          )
        }

        const hotHandleW = hotHandleByTensor.get(`${mp}.hot_weight`) || null
        const hotHandleU8 = hotHandleByTensor.get(`${mp}.hot_scales_u8`) || null
        const hotHandleRs = hotHandleByTensor.get(`${mp}.hot_row_scale`) || null
        const coldHandleW = coldHandleByTensor.get(`${mp}.cold_weight`) || null
        const coldHandleU8 = coldHandleByTensor.get(`${mp}.cold_scales_u8`) || null
        const coldHandleRs = coldHandleByTensor.get(`${mp}.cold_row_scale`) || null

        // Pre-split passive Host-RAM shards ONLY when desktop RAM backing is active (0 MiB on iPhone!)
        let coldWViews = null
        let coldU8Views = null
        let coldRsViews = null
        const hasHotRamIfNeeded =
          nDemotedHot === 0 ||
          Boolean(
            hotHandleW &&
            hotHandleW.ramCache &&
            hotHandleU8 &&
            hotHandleU8.ramCache &&
            hotHandleRs &&
            hotHandleRs.ramCache,
          )
        if (
          !isFullGpu &&
          hasHotRamIfNeeded &&
          coldHandleW &&
          coldHandleW.ramCache &&
          coldHandleU8 &&
          coldHandleU8.ramCache &&
          coldHandleRs &&
          coldHandleRs.ramCache
        ) {
          coldWViews = new Array(coldIds.length)
          coldU8Views = new Array(coldIds.length)
          coldRsViews = new Array(coldIds.length)
          for (let cid = 0; cid < coldIds.length; cid++) {
            const isDemoted = cid < nDemotedHot
            const srcIdx = isDemoted ? gpuHotN + cid : cid - nDemotedHot
            const hW = isDemoted ? hotHandleW : coldHandleW
            const hU = isDemoted ? hotHandleU8 : coldHandleU8
            const hR = isDemoted ? hotHandleRs : coldHandleRs
            const pfx = isDemoted ? 'hot' : 'cold'
            const wSrc = hW.readSubRangeSync(`${mp}.${pfx}_weight`, srcIdx * coldWExpBytes, coldWExpBytes)
            const uSrc = hU.readSubRangeSync(
              `${mp}.${pfx}_scales_u8`,
              srcIdx * coldU8ExpBytes,
              coldU8ExpBytes,
            )
            const rSrc = hR.readSubRangeSync(
              `${mp}.${pfx}_row_scale`,
              srcIdx * coldRsExpBytes,
              coldRsExpBytes,
            )
            // Hold the packed shard via subarray views, avoiding a second
            // multi-GiB copy during model load.
            coldWViews[cid] = wSrc
            coldU8Views[cid] = uSrc
            coldRsViews[cid] = rSrc
          }
        }

        layerObj.moe[pname] = {
          mp,
          K: meta.input_dims,
          N: meta.output_dims,
          blockSize: blkSize,
          hotMode: meta.hot_mode,
          coldMode: meta.cold_mode,
          hotModeId: MODE_TO_ID[meta.hot_mode],
          coldModeId: MODE_TO_ID[meta.cold_mode],
          cbHot: this.codebooksGPU[meta.hot_mode],
          cbCold: this.codebooksGPU[meta.cold_mode],
          hotW: hotMap.get(`${mp}.hot_weight`).buffer,
          hotU8: hotMap.get(`${mp}.hot_scales_u8`).buffer,
          hotRs: hotMap.get(`${mp}.hot_row_scale`).buffer,
          coldW: coldBufW,
          coldU8: coldBufU8,
          coldRs: coldBufRs,
          hotHandleW,
          hotHandleU8,
          hotHandleRs,
          coldHandleW,
          coldHandleU8,
          coldHandleRs,
          coldWViews,
          coldU8Views,
          coldRsViews,
          coldWExpBytes,
          coldU8ExpBytes,
          coldRsExpBytes,
        }
      }
      this.layers.push(layerObj)
    }

    // The active views own the backing stores after assembly.
    if (!isFullGpu) {
      for (const h of this.coldShards.values()) h.ramCache = null
      for (const h of this.hotShards.values()) h.ramCache = null
    }

    // 6. Allocate scratch activation buffers & 48-visit KV + ArraysCache(4) buffers
    this._allocateRuntimeBuffers()
    this.weights = new WeightLab(this)
    this.embedTarget = this.weights.target('embed_tokens')
    for (const h of handles) {
      h.signal = null
      h.onChunkProgress = null
    }
    progress('Model ready on WebGPU!', 1.0)
    return this.getMemoryReport()
  }

  _allocateRuntimeBuffers() {
    const tc = this.textCfg
    const hidden = tc.hidden_size
    const inter = tc.intermediate_size
    const nHeads = tc.num_attention_heads
    const nKv = tc.num_key_value_heads
    const headDim = tc.head_dim
    const dRel = tc.d_rel
    const topK = tc.num_experts_per_tok
    const nExp = tc.n_routed_experts
    const vocab = tc.vocab_size
    const gateRank = tc.loop_config ? tc.loop_config.gate_rank : 16

    const RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    const mk = (floats, lbl = 'scratch') => this._trackBuf('scratch', floats * 4, RW, lbl)

    this._bgCache.clear()
    // LRU submits at each router. Full residency encodes all 120 visits at once.
    const slots = this.runtimeMode === 'hot_lru' ? 1024 : SLAB_SLOTS
    this.slab = new UniformSlab(this.device, slots)
    this._registerOwnedBuffer(this.slab.buf)
    this.gpuBytes.scratch += slots * UNIFORM_ALIGN
    this.gpuBytes.total += slots * UNIFORM_ALIGN

    const probWords = nHeads * (Math.max(tc.sliding_window_size, this.maxGlobalSlots) + 1)
    this.scratch = {
      rankDot: mk(1, 'rankDot'),
      skipped: mk(hidden, 'skipped'),
      x: mk(hidden, 's.x'),
      xNorm: mk(hidden * 6, 's.xNorm'),
      xRot: mk(Math.max(hidden, nHeads * headDim), 's.xRot'),
      prelude: mk(hidden, 's.prelude'),
      blocks: mk(8 * hidden, 's.blocks'),
      preludeBlocks: mk(8 * hidden, 's.preludeBlocks'),
      statesTmp: mk(8 * hidden, 's.statesTmp'),
      mixed: mk(3 * hidden + 48, 's.mixed'),
      messages: mk(4 * hidden + 8, 's.messages'),
      qIn: mk(hidden, 's.qIn'),
      kIn: mk(hidden, 's.kIn'),
      vIn: mk(hidden, 's.vIn'),
      partTmp: mk(hidden + 16, 's.partTmp'),
      ctrlPair: mk(2 * hidden, 's.ctrlPair'),
      ctrlHidden: mk(gateRank, 's.ctrlHidden'),
      q: mk(nHeads * headDim, 's.q'),
      qRot: mk(nHeads * headDim, 's.qRot'),
      k: mk(nKv * headDim, 's.k'),
      kConv: mk(nKv * headDim, 's.kConv'),
      kRot: mk(nKv * headDim, 's.kRot'),
      v: mk(nKv * headDim, 's.v'),
      vConv: mk(nKv * headDim, 's.vConv'),
      vRot: mk(nKv * headDim, 's.vRot'),
      dynW: mk(nKv * 4, 's.dynW'),
      r: mk(nHeads * dRel, 's.r'),
      sinksAndGate: mk(nHeads + nHeads * headDim, 's.sinksAndGate'),
      sinksTmp: mk(nHeads, 's.sinksTmp'),
      gateTmp: mk(nHeads * headDim, 's.gateTmp'),
      attnOut: mk(nHeads * headDim + probWords, 's.attnOut'),
      attnOutRot: mk(nHeads * headDim + probWords, 's.attnOutRot'),
      attnProj: mk(hidden, 's.attnProj'),
      residual: mk(hidden, 's.residual'),
      mlpIn: mk(hidden, 's.mlpIn'),
      routerLogits: mk(nExp, 's.routerLogits'),
      topIndices: mk(topK, 's.topIndices'),
      topWeights: mk(2 * topK + nExp, 's.topWeights'),
      hotSlots: mk(topK, 's.hotSlots'),
      coldSlots: mk(topK, 's.coldSlots'),
      moeUp: mk(topK * inter, 's.moeUp'),
      moeGate: mk(topK * inter, 's.moeGate'),
      moeAct: mk(topK * inter, 's.moeAct'),
      moeActRot: mk(topK * inter, 's.moeActRot'),
      moeDown: mk(topK * hidden, 's.moeDown'),
      mlpCombined: mk(hidden, 's.mlpCombined'),
      finalH: mk(hidden, 's.finalH'),
      logits: mk(vocab, 's.logits'),
      argmax: mk(2, 's.argmax'),
      bankBuf: mk(4 * hidden, 's.bankBuf'),
      // Tiny readback staging buffers
      stageTopIdx: this._trackBuf(
        'scratch',
        align4(topK * 4),
        GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      ),
      stageArgmax: this._trackBuf('scratch', 8, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ),
      stageLogits: this._trackBuf(
        'scratch',
        align4(Math.min(vocab, 512) * 4),
        GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      ),
    }

    // Allocate 48-visit caches: 40 local sliding windows (optional mobile localWindowCap!) + 8 global GT-KV
    this.kvCaches = []
    this.convStates = []
    this.defaultNumPasses = tc.loop_config ? tc.loop_config.num_passes : 1

    for (let visit = 0; visit < this.layerIndices.length; visit++) {
      this._allocateVisitCache(this.layerIndices[visit], visit)
    }
  }

  _allocateVisitCache(li, slotIdx) {
    if (this.kvCaches[slotIdx]) return
    const tc = this.textCfg
    const hidden = tc.hidden_size
    const nHeads = tc.num_attention_heads
    const nKv = tc.num_key_value_heads
    const headDim = tc.head_dim
    const kvDim = nKv * headDim
    const win =
      this.localWindowCap !== null
        ? Math.min(tc.sliding_window_size, this.localWindowCap)
        : tc.sliding_window_size
    const gMax = this.maxGlobalSlots
    const quant4 = this.kvMode === 'gtkv_4bit_so4'
    const RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST

    const isSliding = this.isSlidingLayer(li)
    this.convStates[slotIdx] = [
      this._trackBuf('kvCache', 3 * kvDim * 4, RW),
      this._trackBuf('kvCache', 3 * kvDim * 4, RW),
      this._trackBuf('kvCache', 3 * hidden * 4, RW),
      this._trackBuf('kvCache', 3 * hidden * 4, RW),
    ]
    if (isSliding) {
      const useF16Local = quant4
      const elemBytes = useF16Local ? 2 : 4
      this.kvCaches[slotIdx] = {
        isSliding: true,
        f16Kv: useF16Local,
        windowSize: win,
        positions: new Uint32Array(win),
        offset: 0,
        activeLen: 0,
        kBuf: this._trackBuf('kvCache', nKv * win * headDim * elemBytes, RW, `localK_${slotIdx}`),
        vBuf: this._trackBuf('kvCache', nKv * win * headDim * elemBytes, RW, `localV_${slotIdx}`),
        posBuf: this._trackBuf('kvCache', win * 4, RW, `localPos_${slotIdx}`),
      }
    } else {
      const totalSlots = nKv * gMax
      const nGrp = headDim / 64
      const dataBytes = quant4 ? 2 * totalSlots * nGrp * 8 * 4 : 2 * totalSlots * headDim * 4
      const sbBytes = quant4 ? 2 * totalSlots * nGrp * 4 : 16
      const posSinksBytes = (totalSlots + nHeads) * 4
      this.kvCaches[slotIdx] = {
        isSliding: false,
        quant4,
        maxSlots: gMax,
        positions: new Uint32Array(gMax),
        offset: 0,
        activeLen: 0,
        kvData: this._trackBuf('kvCache', dataBytes, RW),
        kvSb: this._trackBuf('kvCache', sbBytes, RW),
        posAndSinks: this._trackBuf('kvCache', posSinksBytes, RW),
      }
    }
  }

  _getScheduleForPasses(numPasses = null) {
    const tc = this.textCfg
    const nLayers = tc.num_hidden_layers
    const loop = tc.loop_config
    if (!loop) {
      return this.layerIndices.map((li, idx) => ({
        li,
        cacheSlot: idx,
        isCoreFirst: false,
        isCoreReentry: false,
      }))
    }
    const defP = loop.num_passes
    const P = Math.max(
      1,
      Math.min(9, numPasses !== null && numPasses !== undefined ? Math.round(numPasses) : defP),
    )
    const coreStart = loop.core_start
    const coreEnd = loop.core_end
    const coreLen = coreEnd - coreStart
    const baseTotal = this.layerIndices.length
    const sched = []

    for (let li = 0; li < coreStart; li++) {
      sched.push({ li, cacheSlot: li, isCoreFirst: false, isCoreReentry: false })
    }
    for (let p = 0; p < P; p++) {
      for (let li = coreStart; li < coreEnd; li++) {
        const slot =
          p < defP
            ? coreStart + p * coreLen + (li - coreStart)
            : baseTotal + (p - defP) * coreLen + (li - coreStart)
        if (!this.kvCaches[slot]) {
          this._allocateVisitCache(li, slot)
        }
        sched.push({
          li,
          cacheSlot: slot,
          isCoreFirst: li === coreStart && p === 0,
          isCoreReentry: li === coreStart && p > 0,
        })
      }
    }
    const codaBase = coreStart + defP * coreLen
    for (let li = coreEnd; li < nLayers; li++) {
      sched.push({
        li,
        cacheSlot: codaBase + (li - coreEnd),
        isCoreFirst: false,
        isCoreReentry: false,
      })
    }
    return sched
  }

  resetCaches({ resetLru = true } = {}) {
    const tc = this.textCfg
    const kvDim = tc.num_key_value_heads * tc.head_dim
    const hidden = tc.hidden_size
    const zeroKv = new Uint8Array(3 * kvDim * 4)
    const zeroHid = new Uint8Array(3 * hidden * 4)
    for (let v = 0; v < this.kvCaches.length; v++) {
      if (!this.kvCaches[v]) continue
      this.kvCaches[v].offset = 0
      this.kvCaches[v].activeLen = 0
      this.device.queue.writeBuffer(this.convStates[v][0], 0, zeroKv)
      this.device.queue.writeBuffer(this.convStates[v][1], 0, zeroKv)
      this.device.queue.writeBuffer(this.convStates[v][2], 0, zeroHid)
      this.device.queue.writeBuffer(this.convStates[v][3], 0, zeroHid)
    }
    if (resetLru) {
      this.lruStats = { hotHits: 0, lruHits: 0, lruMisses: 0, coldBytesUploaded: 0, coldMultiBatches: 0 }
    }
  }

  // Replaying the same position overwrites the same KV and position slots,
  // even at a sliding-window wrap. Only SConv4 history needs a device copy.
  snapshotPrefix(schedule) {
    const slots = schedule.map(({ cacheSlot }) => this.kvCaches[cacheSlot])
    const counts = slots.map(({ offset, activeLen }) => ({ offset, activeLen }))
    const rings = schedule.flatMap(({ cacheSlot }) => this.convStates[cacheSlot])
    const size = rings.reduce((n, b) => n + b.size, 0)
    const buffer = this._trackBuf(
      'scratch',
      size,
      GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      'SConv4 prefix',
    )
    const copy = restore => {
      const enc = this.device.createCommandEncoder()
      let offset = 0
      for (const ring of rings) {
        if (restore) enc.copyBufferToBuffer(buffer, offset, ring, 0, ring.size)
        else enc.copyBufferToBuffer(ring, 0, buffer, offset, ring.size)
        offset += ring.size
      }
      this.device.queue.submit([enc.finish()])
    }
    copy(false)
    return {
      restore() {
        slots.forEach((slot, i) => Object.assign(slot, counts[i]))
        copy(true)
      },
      dispose: () => this.freeBuffer(buffer),
    }
  }

  getMemoryReport() {
    const toGiB = b => +(b / 1024 ** 3).toFixed(4)
    const toMiB = b => +(b / 1024 ** 2).toFixed(2)
    const totRoutes = this.lruStats.hotHits + this.lruStats.lruHits + this.lruStats.lruMisses
    const jsHeapMiB =
      typeof performance !== 'undefined' && performance.memory
        ? +(performance.memory.usedJSHeapSize / 1024 ** 2).toFixed(2)
        : null
    const net = getNetStats()
    return {
      runtime_mode: this.runtimeMode,
      runtime_mode_requested: this.runtimeModeRaw,
      kv_mode: this.kvMode,
      active_webgpu_buffer_bytes: this.gpuBytes.total,
      active_webgpu_buffer_gib: toGiB(this.gpuBytes.total),
      dense_gpu_mib: toMiB(this.gpuBytes.dense),
      hot_moe_gpu_mib: toMiB(this.gpuBytes.hotMoe),
      cold_or_lru_moe_gpu_mib: toMiB(this.gpuBytes.coldOrLruMoe),
      kv_cache_gpu_mib: toMiB(this.gpuBytes.kvCache),
      scratch_gpu_mib: toMiB(this.gpuBytes.scratch),
      embed_cpu_gpu_mib: 0.0,
      cold_ram_mib: toMiB(this.coldRamBytes),
      embed_ram_mib: toMiB(this.embedRamBytes),
      total_unified_model_gib: toGiB(this.gpuBytes.total + this.coldRamBytes + this.embedRamBytes),
      active_hot_experts: this.activeHotExpertsPerLayer,
      active_lru_slots: this.activeLruSlotsPerLayer,
      opfs_worker_active: this.opfsWorkerActive,
      worker_batch_reads: net.workerBatchReads || 0,
      is_base_model: this.isBaseModel,
      js_heap_mib: jsHeapMiB,
      hot_hit_rate: totRoutes > 0 ? +(this.lruStats.hotHits / totRoutes).toFixed(4) : 0,
      cold_lru_hit_rate:
        totRoutes > 0 ? +((this.lruStats.hotHits + this.lruStats.lruHits) / totRoutes).toFixed(4) : 0,
      lru_misses: this.lruStats.lruMisses,
      cold_multi_batches: this.lruStats.coldMultiBatches,
      cold_uploaded_mib: toMiB(this.lruStats.coldBytesUploaded),
      subgroups_active: Boolean(this.useSubgroups && this.limits.subgroupsCompiled),
      opfs_shard_hits: this._loadedOpfsHits,
      opfs_persisted_shards: this._loadedOpfsPersisted,
      opfs_fallback_shards: this._loadedOpfsFallbacks,
      opfs_fallback_reason: this._loadedFallbackReason,
      total_shards_loaded: this._loadedTotalShards,
      max_global_slots: this.maxGlobalSlots,
      tokenizer_loaded: Boolean(this.tokenizer),
      tokenizer_error: this.tokenizerError,
      manifest_tag: this.loadedManifestTag,
      network_bytes_fetched: net.networkBytesFetched,
      range_requests: net.rangeRequests,
      full_200_fallbacks: net.full200Fallbacks || 0,
      last_token_compute_passes: this.lastTokenStats.computePasses,
      last_token_submits: this.lastTokenStats.submits,
      last_token_map_async: this.lastTokenStats.mapAsyncCalls,
      limits: this.limits,
      shader_errors: this.shaderErrors.length,
    }
  }

  async _lookupEmbedCPU(tokenId) {
    return this.weights.rows(this.embedTarget, tokenId, tokenId + 1)
  }

  freeBuffer(buf) {
    if (!buf) return
    const i = this._allocatedBuffers.indexOf(buf)
    if (i < 0) return
    this._allocatedBuffers.splice(i, 1)
    this.gpuBytes.scratch -= buf.size
    this.gpuBytes.total -= buf.size
    this._bgCache.clear()
    buf.destroy()
  }

  // Batch unaligned byte ranges (e.g. a single FP16 scale) into one map.
  async readBuffers(parts) {
    let bytes = 0
    const ranges = parts.map(([buf, start, length]) => {
      const pad = start % 4,
        size = align4(length + pad),
        offset = bytes
      bytes += size
      return { buf, start: start - pad, pad, length, size, offset }
    })
    const stage = this.device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    try {
      const enc = this.device.createCommandEncoder()
      for (const r of ranges) enc.copyBufferToBuffer(r.buf, r.start, stage, r.offset, r.size)
      this.device.queue.submit([enc.finish()])
      await stage.mapAsync(GPUMapMode.READ)
      const data = new Uint8Array(stage.getMappedRange())
      return ranges.map(({ offset, pad, length }) => data.slice(offset + pad, offset + pad + length))
    } finally {
      stage.destroy()
    }
  }
  _affine(pass, buf, off, n, scale = 1, bias = 0) {
    if (scale !== 1 || bias !== 0)
      this._dispatch(
        pass,
        'surgery:affine_main',
        [off, n, { f: scale }, { f: bias }],
        [buf],
        Math.ceil(n / 128),
      )
  }

  _getBindGroup(pipeKey, storageBufs) {
    let key = pipeKey
    for (let i = 0; i < storageBufs.length; i++) {
      key += '|' + this._bufId(storageBufs[i])
    }
    let bg = this._bgCache.get(key)
    if (!bg) {
      const entries = [{ binding: 0, resource: { buffer: this.slab.buf, offset: 0, size: UNIFORM_ALIGN } }]
      for (let i = 0; i < storageBufs.length; i++) {
        entries.push({ binding: i + 1, resource: { buffer: storageBufs[i] } })
      }
      bg = this.device.createBindGroup({ layout: this.bgls[pipeKey], entries })
      this._bgCache.set(key, bg)
    }
    return bg
  }

  _dispatch(pass, pipeKey, uniformSpec, storageBufs, gx, gy = 1, gz = 1) {
    const off = this.slab.allocOffset(uniformSpec)
    const bg = this._getBindGroup(pipeKey, storageBufs)
    pass.setPipeline(this.pipelines[pipeKey])
    pass.setBindGroup(0, bg, [off])
    pass.dispatchWorkgroups(gx, gy, gz)
  }

  _encCopyVec(pass, srcBuf, srcWordOff, dstBuf, dstWordOff, wordCount) {
    if (wordCount <= 0) return
    this._dispatch(
      pass,
      'attn_residual_rmsnorm:copy_vec_offset_main',
      [wordCount, srcWordOff, dstWordOff, 0],
      [srcBuf, dstBuf],
      Math.ceil(wordCount / 128),
    )
  }

  _encR128(pass, xIn, xOut, dim, nRows = 1) {
    const blkSize = dim % 128 === 0 ? 128 : 64
    const signsBuf = blkSize === 128 ? this.r128SignsGPU : this.r64SignsGPU
    this._dispatch(
      pass,
      'r128_rotor:main',
      [dim, blkSize, nRows, 0],
      [xIn, signsBuf, xOut],
      dim / blkSize,
      nRows,
    )
  }

  _encQuantDense(pass, qMod, xRotBuf, yOutBuf, input) {
    const pipeKey =
      this.useSubgroups && this.limits.subgroupsCompiled ? 'vq4d_qmv_dense_sg:main' : 'vq4d_qmv_dense:main'
    const gx = Math.ceil(qMod.N / 8)
    this._dispatch(
      pass,
      pipeKey,
      [qMod.K, qMod.N, qMod.modeId, qMod.blockSize],
      [xRotBuf, qMod.w, qMod.u8, qMod.rs, qMod.cb, yOutBuf],
      gx,
    )
    this.weights.encode(pass, qMod.mp, input, yOutBuf, qMod.N)
  }

  _encMatvec(pass, rawW, xBuf, yBuf, K, N, roundHalf = false) {
    this._dispatch(
      pass,
      'router_top8_softcap:matvec_main',
      [K, N, rawW.dtype, Number(roundHalf)],
      [xBuf, rawW.buffer, yBuf],
      N,
    )
  }

  _encRmsNorm(pass, xBuf, rawW, yBuf, dim) {
    const eps = this.textCfg.rms_norm_eps
    const hasW = rawW ? 1 : 0
    const wBuf = rawW ? rawW.buffer : this.r128SignsGPU
    const wDt = rawW ? rawW.dtype : 0
    this._dispatch(
      pass,
      'attn_residual_rmsnorm:rmsnorm_main',
      [dim, hasW, wDt, { f: eps }],
      [xBuf, wBuf, yBuf],
      1,
    )
  }

  // Pair normalization, down projection and fused controller blend.
  _encControllerInPass(pass, ctrl, xBuf, xWordOff, msgBuf, msgWordOff, outBuf, hook, taps) {
    const hidden = this.textCfg.hidden_size
    const rank = this.textCfg.loop_config.gate_rank
    const eps = this.textCfg.rms_norm_eps
    const s = this.scratch
    this._dispatch(
      pass,
      'attn_residual_rmsnorm:ctrl_norm_pair_main',
      [hidden, xWordOff, msgWordOff, { f: eps }],
      [xBuf, msgBuf, s.ctrlPair],
      1,
    )
    // MLX casts both the concatenated input and this product to down_weight.dtype.
    this._encMatvec(pass, ctrl.down, s.ctrlPair, s.ctrlHidden, 2 * hidden, rank, ctrl.down.dtype === 1)
    this._dispatch(
      pass,
      'attn_residual_rmsnorm:ctrl_forget_gain_blend_main',
      [
        hidden,
        rank,
        xWordOff,
        msgWordOff,
        ctrl.forget.dtype,
        ctrl.gain.dtype,
        { f: hook.forget_scale ?? 1 },
        { f: hook.gain_scale ?? 1 },
        Number(!!taps?.trace),
      ],
      [xBuf, msgBuf, s.ctrlHidden, ctrl.forget.buffer, ctrl.gain.buffer, outBuf],
      Math.ceil(hidden / 128),
    )
    if (taps?.trace) taps.controller(pass, outBuf)
  }

  _writeAligned(buf, byteOff, u8Arr) {
    const len = u8Arr.byteLength
    const pad = (len + 3) & ~3
    if (pad === len && (u8Arr.byteOffset & 3) === 0 && (byteOff & 3) === 0) {
      this.device.queue.writeBuffer(buf, byteOff, u8Arr.buffer, u8Arr.byteOffset, len)
    } else {
      const tmp = new Uint8Array(pad)
      tmp.set(u8Arr)
      this.device.queue.writeBuffer(buf, byteOff, tmp.buffer, 0, pad)
    }
  }

  // Stage a batch of <= layer.lruSlots unique cold experts into the layer's GPU LRU ring!
  // Synchronous (0 promises, 0 HTTP) when backed by Passive Host-RAM Uint8Array!
  async _stageColdBatchIntoLRU(layer, batchCids) {
    layer.lruClock += 1
    const pinned = new Set()
    const misses = []
    for (const cid of batchCids) {
      const sl = layer.lruSlotOfCold[cid]
      if (sl >= 0) {
        layer.lruTick[sl] = layer.lruClock
        pinned.add(sl)
      } else {
        misses.push(cid)
      }
    }

    if (misses.length === 0) return

    const avail = []
    for (let sl = 0; sl < layer.lruSlots; sl++) {
      if (!pinned.has(sl)) avail.push(sl)
    }
    avail.sort((a, b) => layer.lruTick[a] - layer.lruTick[b])
    const targets = avail.slice(0, misses.length)

    // Prefer the resident host views, then batched OPFS or Range reads.
    const projs = [layer.moe.gate_proj, layer.moe.up_proj, layer.moe.down_proj]
    const hasCompactViews = Boolean(projs[0].coldWViews && projs[1].coldWViews && projs[2].coldWViews)

    if (hasCompactViews) {
      const q = this.device.queue
      for (let m = 0; m < misses.length; m++) {
        const cid = misses[m]
        const sl = targets[m]
        const oldCid = layer.lruColdInSlot[sl]
        if (oldCid >= 0) layer.lruSlotOfCold[oldCid] = -1
        layer.lruColdInSlot[sl] = cid
        layer.lruSlotOfCold[cid] = sl
        layer.lruTick[sl] = layer.lruClock

        for (let pi = 0; pi < 3; pi++) {
          const p = projs[pi]
          const wV = p.coldWViews[cid]
          const uV = p.coldU8Views[cid]
          const rV = p.coldRsViews[cid]
          q.writeBuffer(p.coldW, sl * p.coldWExpBytes, wV, 0, wV.byteLength)
          q.writeBuffer(p.coldU8, sl * p.coldU8ExpBytes, uV, 0, uV.byteLength)
          q.writeBuffer(p.coldRs, sl * p.coldRsExpBytes, rV, 0, rV.byteLength)
          this.lruStats.coldBytesUploaded += wV.byteLength + uV.byteLength + rV.byteLength
        }
      }
      return
    }

    // Single-IPC OPFS SyncAccessHandle Worker batch path (iPhone 8 GB fast-path: 1 postMessage per layer!)
    const resolveSource = (p, cid) => {
      const isDemoted = cid < layer.nDemotedHot
      const srcIdx = isDemoted ? layer.nHot + cid : cid - layer.nDemotedHot
      const pfx = isDemoted ? 'hot' : 'cold'
      return {
        hW: isDemoted ? p.hotHandleW : p.coldHandleW,
        hU: isDemoted ? p.hotHandleU8 : p.coldHandleU8,
        hR: isDemoted ? p.hotHandleRs : p.coldHandleRs,
        tW: `${p.mp}.${pfx}_weight`,
        tU: `${p.mp}.${pfx}_scales_u8`,
        tR: `${p.mp}.${pfx}_row_scale`,
        srcIdx,
      }
    }

    const firstSrc = resolveSource(projs[0], misses[0])
    const wCli = firstSrc.hW && firstSrc.hW.workerClient ? firstSrc.hW.workerClient : null
    let canWorkerBatch = Boolean(wCli)
    if (canWorkerBatch) {
      for (let m = 0; m < misses.length && canWorkerBatch; m++) {
        for (let pi = 0; pi < 3; pi++) {
          const src = resolveSource(projs[pi], misses[m])
          if (
            !src.hW ||
            !src.hW.workerClient ||
            !src.hU ||
            !src.hU.workerClient ||
            !src.hR ||
            !src.hR.workerClient
          ) {
            canWorkerBatch = false
            break
          }
        }
      }
    }

    if (canWorkerBatch) {
      const batchItems = []
      const metaList = []
      const ns = firstSrc.hW.namespace
      for (let m = 0; m < misses.length; m++) {
        const cid = misses[m]
        const sl = targets[m]
        for (let pi = 0; pi < 3; pi++) {
          const p = projs[pi]
          const src = resolveSource(p, cid)
          batchItems.push({
            shardName: src.hW.shardName,
            offset: src.hW.absOffsetForSubRange(src.tW, src.srcIdx * p.coldWExpBytes, p.coldWExpBytes),
            length: p.coldWExpBytes,
          })
          batchItems.push({
            shardName: src.hU.shardName,
            offset: src.hU.absOffsetForSubRange(src.tU, src.srcIdx * p.coldU8ExpBytes, p.coldU8ExpBytes),
            length: p.coldU8ExpBytes,
          })
          batchItems.push({
            shardName: src.hR.shardName,
            offset: src.hR.absOffsetForSubRange(src.tR, src.srcIdx * p.coldRsExpBytes, p.coldRsExpBytes),
            length: p.coldRsExpBytes,
          })
          metaList.push({ p, sl })
        }
      }
      const views = await wCli.readBatch(ns, batchItems)
      for (let m = 0; m < misses.length; m++) {
        const sl = targets[m]
        const oldCid = layer.lruColdInSlot[sl]
        if (oldCid >= 0) layer.lruSlotOfCold[oldCid] = -1
        layer.lruColdInSlot[sl] = -1
      }
      for (let i = 0; i < metaList.length; i++) {
        const { p, sl } = metaList[i]
        const wB = views[i * 3]
        const u8B = views[i * 3 + 1]
        const rsB = views[i * 3 + 2]
        this._writeAligned(p.coldW, sl * p.coldWExpBytes, wB)
        this._writeAligned(p.coldU8, sl * p.coldU8ExpBytes, u8B)
        this._writeAligned(p.coldRs, sl * p.coldRsExpBytes, rsB)
        this.lruStats.coldBytesUploaded += wB.byteLength + u8B.byteLength + rsB.byteLength
      }
      for (let m = 0; m < misses.length; m++) {
        const cid = misses[m]
        const sl = targets[m]
        layer.lruColdInSlot[sl] = cid
        layer.lruSlotOfCold[cid] = sl
        layer.lruTick[sl] = layer.lruClock
      }
      return
    }

    // Legacy RAM fallback if ramCache wasn't split
    const allRam =
      projs[0].coldHandleW &&
      projs[0].coldHandleW.ramCache &&
      projs[1].coldHandleW &&
      projs[1].coldHandleW.ramCache &&
      projs[2].coldHandleW &&
      projs[2].coldHandleW.ramCache &&
      (layer.nDemotedHot === 0 || (projs[0].hotHandleW && projs[0].hotHandleW.ramCache))

    if (allRam) {
      for (let m = 0; m < misses.length; m++) {
        const cid = misses[m]
        const sl = targets[m]
        const oldCid = layer.lruColdInSlot[sl]
        if (oldCid >= 0) layer.lruSlotOfCold[oldCid] = -1
        layer.lruColdInSlot[sl] = cid
        layer.lruSlotOfCold[cid] = sl
        layer.lruTick[sl] = layer.lruClock

        for (let pi = 0; pi < 3; pi++) {
          const p = projs[pi]
          const src = resolveSource(p, cid)
          const wB = src.hW.readSubRangeSync(src.tW, src.srcIdx * p.coldWExpBytes, p.coldWExpBytes)
          const u8B = src.hU.readSubRangeSync(src.tU, src.srcIdx * p.coldU8ExpBytes, p.coldU8ExpBytes)
          const rsB = src.hR.readSubRangeSync(src.tR, src.srcIdx * p.coldRsExpBytes, p.coldRsExpBytes)
          this._writeAligned(p.coldW, sl * p.coldWExpBytes, wB)
          this._writeAligned(p.coldU8, sl * p.coldU8ExpBytes, u8B)
          this._writeAligned(p.coldRs, sl * p.coldRsExpBytes, rsB)
          this.lruStats.coldBytesUploaded += wB.byteLength + u8B.byteLength + rsB.byteLength
        }
      }
      return
    }

    // Async fallback: OPFS File.slice() or HTTP 206 Range streaming
    const pendingMoves = []
    const fetchJobs = []
    for (let m = 0; m < misses.length; m++) {
      const cid = misses[m]
      const sl = targets[m]
      pendingMoves.push({ cid, sl })

      for (let pi = 0; pi < 3; pi++) {
        const p = projs[pi]
        const src = resolveSource(p, cid)
        fetchJobs.push(
          Promise.all([
            src.hW.readSubRange(src.tW, src.srcIdx * p.coldWExpBytes, p.coldWExpBytes),
            src.hU.readSubRange(src.tU, src.srcIdx * p.coldU8ExpBytes, p.coldU8ExpBytes),
            src.hR.readSubRange(src.tR, src.srcIdx * p.coldRsExpBytes, p.coldRsExpBytes),
          ]).then(([wB, u8B, rsB]) => {
            if (
              wB.byteLength !== p.coldWExpBytes ||
              u8B.byteLength !== p.coldU8ExpBytes ||
              rsB.byteLength !== p.coldRsExpBytes
            ) {
              throw new Error(`Short cold-expert read for ${p.mp} cid=${cid}`)
            }
            return { p, sl, cid, wB, u8B, rsB }
          }),
        )
      }
    }
    const slices = await Promise.all(fetchJobs)

    // Invalidate target slots before overwriting so any mid-write failure never leaves stale/partial residency!
    for (const { sl } of pendingMoves) {
      const oldCid = layer.lruColdInSlot[sl]
      if (oldCid >= 0) layer.lruSlotOfCold[oldCid] = -1
      layer.lruColdInSlot[sl] = -1
    }
    for (const { p, sl, wB, u8B, rsB } of slices) {
      this._writeAligned(p.coldW, sl * p.coldWExpBytes, wB)
      this._writeAligned(p.coldU8, sl * p.coldU8ExpBytes, u8B)
      this._writeAligned(p.coldRs, sl * p.coldRsExpBytes, rsB)
      this.lruStats.coldBytesUploaded += wB.byteLength + u8B.byteLength + rsB.byteLength
    }
    for (const { cid, sl } of pendingMoves) {
      layer.lruColdInSlot[sl] = cid
      layer.lruSlotOfCold[cid] = sl
      layer.lruTick[sl] = layer.lruClock
    }
  }

  // Partition topIndices into hotSlots and 0, 1, or 2 cold batches (each <= layer.lruSlots!)
  _planHotAndColdBatches(layer, topIndices) {
    const topK = topIndices.length
    const hotSlots = new Int32Array(topK).fill(-1)
    const coldRoutes = []
    const uniqCold = []
    const seenCold = new Set()

    for (let k = 0; k < topK; k++) {
      const e = topIndices[k]
      const hs = layer.hotSlotOfExpert[e]
      if (hs >= 0) {
        hotSlots[k] = hs
        this.lruStats.hotHits += 1
      } else {
        const cid = layer.coldIdxOfExpert[e]
        coldRoutes.push({ k, cid })
        if (layer.lruSlotOfCold[cid] >= 0) {
          this.lruStats.lruHits += 1
        } else {
          this.lruStats.lruMisses += 1
        }
        if (!seenCold.has(cid)) {
          seenCold.add(cid)
          uniqCold.push(cid)
        }
      }
    }

    const batches = []
    const cap = Math.max(1, layer.lruSlots)
    for (let i = 0; i < uniqCold.length; i += cap) {
      const batchCids = uniqCold.slice(i, i + cap)
      const batchSet = new Set(batchCids)
      const routes = coldRoutes.filter(r => batchSet.has(r.cid))
      batches.push({ batchCids, routes })
    }
    if (batches.length > 1) {
      this.lruStats.coldMultiBatches += 1
    }
    return { hotSlots, batches }
  }

  prepareHooks(numPasses, hooks = {}) {
    const plan = resolveSchedule(this.textCfg, this._getScheduleForPasses(numPasses), hooks)
    if (!this.hookBuffer || this.hookBuffer.size < plan.data.byteLength) {
      this.freeBuffer(this.hookBuffer)
      this.hookBuffer = this._trackBuf(
        'scratch',
        plan.data.byteLength,
        GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
        'hooks',
      )
    }
    if (plan.data.length > 1) this.device.queue.writeBuffer(this.hookBuffer, 0, plan.data)
    return plan.visits
  }

  async forwardToken(
    tokenId,
    {
      patch = null,
      captureTrace = false,
      captureInputs = false,
      hooks = {},
      preparedHooks = null,
      computeLogits = true,
      readLogitsCount = 0,
      returnFullLogits = false,
      random = Math.random,
      numPasses = null,
      temperature = 0.0,
      topP = 0.9,
      sampleTopK = 50,
      repetitionPenalty = 1.0,
      recentIds = [],
    } = {},
  ) {
    const tc = this.textCfg
    const hidden = tc.hidden_size
    const inter = tc.intermediate_size
    const nHeads = tc.num_attention_heads
    const nKv = tc.num_key_value_heads
    const headDim = tc.head_dim
    const dRel = tc.d_rel
    const topK = tc.num_experts_per_tok
    const nExp = tc.n_routed_experts
    const loop = tc.loop_config
    const s = this.scratch
    const isFullGpu = this.runtimeMode === 'full_gpu'
    const schedule = this._getScheduleForPasses(numPasses)
    const resolved = preparedHooks ?? this.prepareHooks(numPasses, hooks)
    const capture = Number(captureTrace)
    const taps =
      captureTrace || captureInputs ? new TokenTaps(this, schedule, captureTrace, captureInputs) : null
    if (captureTrace) computeLogits = true
    const moePipeKey =
      this.useSubgroups && this.limits.subgroupsCompiled
        ? 'vq4d_qmv_moe_lru_sg:main'
        : 'vq4d_qmv_moe_lru:main'

    let passCount = 0
    let submitCount = 0
    let mapAsyncCount = 0

    // 1. CPU-offloaded embed lookup (0.00 MiB GPU VRAM!) -> upload 1 row (9.2 KiB)
    const embVec = await this._lookupEmbedCPU(tokenId)
    this.device.queue.writeBuffer(s.x, 0, embVec)

    if (this.shaderErrors.length) throw Error(this.shaderErrors.join('\n'))
    this.slab.reset()
    let enc = this.device.createCommandEncoder()
    let nBlocks = 0
    let nPreludeBlocks = 0
    let hasBank = false
    let bankStatesCount = 0

    const flushAndReset = () => {
      this.slab.flush()
      this.device.queue.submit([enc.finish()])
      submitCount += 1
      this.slab.reset()
      enc = this.device.createCommandEncoder()
    }

    const encMoeProj = (pass, p, xInBuf, yOutBuf, xStride, runHot, runCold, batched) => {
      const gx = Math.ceil(p.N / 8)
      if (runHot) {
        this._dispatch(
          pass,
          moePipeKey,
          [p.K, p.N, p.hotModeId, p.blockSize, xStride, topK, 0, 0],
          [xInBuf, p.hotW, p.hotU8, p.hotRs, p.cbHot, s.hotSlots, yOutBuf],
          gx,
          topK,
        )
      }
      if (runCold) {
        this._dispatch(
          pass,
          moePipeKey,
          [p.K, p.N, p.coldModeId, p.blockSize, xStride, topK, 0, 0],
          [xInBuf, p.coldW, p.coldU8, p.coldRs, p.cbCold, s.coldSlots, yOutBuf],
          gx,
          topK,
        )
      }
      const input = xStride ? s.moeAct : s.mlpIn
      if (batched) {
        if (runHot) this.weights.encode(pass, p.mp, input, yOutBuf, p.N, xStride, s.hotSlots)
        if (runCold) this.weights.encode(pass, p.mp, input, yOutBuf, p.N, xStride, s.coldSlots)
      } else this.weights.encode(pass, p.mp, input, yOutBuf, p.N, xStride)
    }

    const readout = readoutPass => {
      if (nBlocks > 0) {
        this._encCopyVec(readoutPass, s.blocks, 0, s.statesTmp, 0, nBlocks * hidden)
      }
      this._encCopyVec(readoutPass, s.x, 0, s.statesTmp, nBlocks * hidden, hidden)
      this._dispatch(
        readoutPass,
        'attn_residual_rmsnorm:attn_residual_main',
        [hidden, nBlocks + 1, 1, tc.attn_res_normalize_values ? 1 : 0, { f: 1e-6 }, 0, 0, 0],
        [s.statesTmp, this.globalFixed.finalQuery.buffer, s.finalH],
        1,
      )
      this._encRmsNorm(readoutPass, s.finalH, this.globalFixed.finalNorm, s.xNorm, hidden)
      this._encR128(readoutPass, s.xNorm, s.xRot, hidden)
      this._encQuantDense(readoutPass, this.lmHead, s.xRot, s.logits, s.xNorm)
      this._dispatch(
        readoutPass,
        'attn_residual_rmsnorm:softcap_argmax_main',
        [tc.unpadded_vocab_size || tc.vocab_size, { f: tc.final_logit_softcapping || 0.0 }, 0, 0],
        [s.logits, s.argmax],
        1,
      )
    }
    // The clean and corrupt last tokens share one device-resident activation bank.
    const transfer = (pass, visit, name, src) => {
      if (patch?.component !== name) return
      const n = name === 'msg' ? 4 * hidden : hidden
      if (patch.visit == null) this._encCopyVec(pass, src, 0, patch.buffer, visit * n, n)
      else if (patch.visit === visit) this._encCopyVec(pass, patch.buffer, visit * n, src, 0, n)
    }
    // Execute the scheduled visits.
    // Full residency keeps one compute pass across all visits and readouts.
    let fullPass = isFullGpu ? enc.beginComputePass() : null
    if (fullPass) passCount += 1

    for (let visit = 0; visit < schedule.length; visit++) {
      const { li, cacheSlot, isCoreFirst, isCoreReentry } = schedule[visit]
      const layer = this.layers[li]
      const { h, routeOffset, neuronOffset, neuronCount, steerOffset, steerCount } = resolved[visit]
      if (captureTrace) taps.visit = taps.trace.visits[visit]
      const kv = this.kvCaches[cacheSlot]
      const conv = this.convStates[cacheSlot]

      // Start visit compute pass (shared single pass in full_gpu, Pass 1 of 2 in hot_lru!)
      let pass = isFullGpu ? fullPass : enc.beginComputePass()
      if (!isFullGpu) passCount += 1

      // Fold embed_norm cleanly into visit 0's pass (0 extra passes!)
      if (visit === 0) {
        this._encRmsNorm(pass, s.x, this.globalFixed.embedNorm, s.xNorm, hidden)
        this._encCopyVec(pass, s.xNorm, 0, s.x, 0, hidden)
        if (captureTrace) taps.copy(pass, s.x, 0, hidden, a => (taps.trace.embed = a.slice()))
      }

      // Exact loop core boundary handling (in-pass vector copies — 0 pass splits!)
      if (isCoreFirst) {
        this._encCopyVec(pass, s.x, 0, s.prelude, 0, hidden)
        if (nBlocks > 0) {
          this._encCopyVec(pass, s.blocks, 0, s.preludeBlocks, 0, nBlocks * hidden)
        }
        nPreludeBlocks = nBlocks
      } else if (isCoreReentry) {
        const startBlk = nPreludeBlocks + 1
        let cnt = 0
        for (let b = startBlk; b < nBlocks; b++) {
          this._encCopyVec(pass, s.blocks, b * hidden, s.bankBuf, cnt * hidden, hidden)
          cnt++
        }
        this._encCopyVec(pass, s.x, 0, s.bankBuf, cnt * hidden, hidden)
        cnt++
        bankStatesCount = cnt
        hasBank = true
        this._encCopyVec(pass, s.prelude, 0, s.x, 0, hidden)
        if (nPreludeBlocks > 0) {
          this._encCopyVec(pass, s.preludeBlocks, 0, s.blocks, 0, nPreludeBlocks * hidden)
        }
        nBlocks = nPreludeBlocks
      }

      if (h.skip) this._encCopyVec(pass, s.x, 0, s.skipped, 0, hidden)
      // Cross-pass messages on recurrent visits
      const hasMessages = hasBank && loop && li < loop.core_end
      if (hasMessages) {
        this._dispatch(
          pass,
          'attn_residual_rmsnorm:attn_residual_main',
          [
            hidden,
            bankStatesCount,
            4,
            1,
            { f: 1e-6 },
            capture,
            Number(h.msg_bank_mid_weight != null),
            { f: h.msg_bank_mid_weight ?? 0 },
          ],
          [s.bankBuf, this.msgQueriesByCoreIdx[li - loop.core_start], s.messages],
          1,
        )
        channels.forEach((ch, i) =>
          this._affine(
            pass,
            s.messages,
            i * hidden,
            hidden,
            (h.msg_scale ?? 1) * (h.msg_channel_scales?.[ch] ?? 1),
          ),
        )
        transfer(pass, visit, 'msg', s.messages)
        if (captureTrace)
          taps.field(pass, s.messages, 'msg_bank_weights', 8, 4 * hidden, a =>
            channels.map((_, i) =>
              Array.from(a.subarray(2 * i, 2 * i + 2), x => Math.max(0, Math.min(1, x))),
            ),
          )
      }

      // (a) Attention Input AttentionResidual
      const nAttnQ = layer.isSliding ? 1 : 3
      if (layer.attnResQuery) {
        if (nBlocks > 0) {
          this._encCopyVec(pass, s.blocks, 0, s.statesTmp, 0, nBlocks * hidden)
        }
        this._encCopyVec(pass, s.x, 0, s.statesTmp, nBlocks * hidden, hidden)
        this._dispatch(
          pass,
          'attn_residual_rmsnorm:attn_residual_main',
          [hidden, nBlocks + 1, nAttnQ, tc.attn_res_normalize_values ? 1 : 0, { f: 1e-6 }, capture, 0, 0],
          [s.statesTmp, layer.attnResQuery.buffer, s.mixed],
          1,
        )
        if (captureTrace)
          taps.field(pass, s.mixed, 'attn_res_weights', nBlocks + 1, nAttnQ * hidden, a => Array.from(a))
      } else {
        if (captureTrace) taps.visit.attn_res_weights = [1]
        this._encCopyVec(pass, s.x, 0, s.mixed, 0, hidden)
      }

      // (b) Optional MessageControllers ("attn", "k", "v") + Pre-Attention RMSNorm (ALL IN-PASS!)
      if (layer.isSliding && !hasMessages) {
        this._encRmsNorm(pass, s.mixed, layer.inNorm, s.qIn, hidden)
      } else {
        const srcWordOffs = nAttnQ === 3 ? [0, hidden, 2 * hidden] : [0, 0, 0]
        const dsts = [s.qIn, s.kIn, s.vIn]
        const cnames = ['attn', 'k', 'v']
        const norms = layer.isSliding
          ? [layer.inNorm, layer.inNorm, layer.inNorm]
          : [layer.qNorm, layer.kNorm, layer.vNorm]
        for (let i = 0; i < 3; i++) {
          if (hasMessages) {
            this._encControllerInPass(
              pass,
              layer.controllers[cnames[i]],
              s.mixed,
              srcWordOffs[i],
              s.messages,
              i * hidden,
              s.xNorm,
              h,
              taps,
            )
            this._encRmsNorm(pass, s.xNorm, norms[i], dsts[i], hidden)
          } else {
            this._encCopyVec(pass, s.mixed, srcWordOffs[i], s.partTmp, 0, hidden)
            this._encRmsNorm(pass, s.partTmp, norms[i], dsts[i], hidden)
          }
        }
      }

      if (captureTrace) taps.field(pass, s.qIn, 'attention', hidden)
      const kInput = layer.isSliding && !hasMessages ? s.qIn : s.kIn
      const vInput = layer.isSliding && !hasMessages ? s.qIn : s.vIn
      // (c) Self-Attention Projections (R_128 + GT-VQ4D / rotated-scalar!)
      this._encR128(pass, s.qIn, s.xRot, hidden)
      this._encQuantDense(pass, layer.attn.qProj, s.xRot, s.q, s.qIn)
      this._encQuantDense(pass, layer.attn.rProj, s.xRot, s.r, s.qIn)
      this._encQuantDense(pass, layer.attn.gateProj, s.xRot, s.gateTmp, s.qIn)
      this._encMatvec(pass, layer.attn.sinkProj, s.qIn, s.sinksTmp, hidden, nHeads)

      if (!layer.isSliding || hasMessages) {
        this._encR128(pass, s.kIn, s.xRot, hidden)
      }
      this._encQuantDense(pass, layer.attn.kProj, s.xRot, s.k, kInput)
      if (!layer.isSliding || hasMessages) {
        this._encR128(pass, s.vIn, s.xRot, hidden)
      }
      this._encQuantDense(pass, layer.attn.vProj, s.xRot, s.v, vInput)

      // (d) ShortConvolution (sliding) or DynamicShortConvolution (global) on K & V
      const kvC = nKv * headDim
      if (layer.isSliding) {
        this._dispatch(
          pass,
          'sconv4_head_prep:short_conv4_main',
          [kvC, 0, layer.attn.kSconvW.dtype, 0],
          [s.k, layer.attn.kSconvW.buffer, s.k, conv[0], s.kConv],
          Math.ceil(kvC / 128),
        )
        this._dispatch(
          pass,
          'sconv4_head_prep:short_conv4_main',
          [kvC, 0, layer.attn.vSconvW.dtype, 0],
          [s.v, layer.attn.vSconvW.buffer, s.v, conv[1], s.vConv],
          Math.ceil(kvC / 128),
        )
      } else {
        this._encMatvec(pass, layer.attn.kDynProj, s.kIn, s.dynW, hidden, nKv * 4)
        this._dispatch(
          pass,
          'sconv4_head_prep:dyn_short_conv4_main',
          [kvC, nKv, headDim, layer.attn.kDynStatic.dtype],
          [s.k, layer.attn.kDynStatic.buffer, s.dynW, conv[0], s.kConv],
          Math.ceil(kvC / 128),
        )
        this._encMatvec(pass, layer.attn.vDynProj, s.vIn, s.dynW, hidden, nKv * 4)
        this._dispatch(
          pass,
          'sconv4_head_prep:dyn_short_conv4_main',
          [kvC, nKv, headDim, layer.attn.vDynStatic.dtype],
          [s.v, layer.attn.vDynStatic.buffer, s.dynW, conv[1], s.vConv],
          Math.ceil(kvC / 128),
        )
      }

      // (e) _prepare_heads (l2_clip q/k/r + rms_norm_no_gamma v + global log_scaling_n_floor tau)
      const qPos = kv.offset
      let tau = 1.0
      if (!layer.isSliding && tc.log_scaling_n_floor) {
        const ratio = Math.max((qPos + 1) / tc.log_scaling_n_floor, 1.0)
        tau = 1.0 + tc.log_scaling_alpha * Math.log(ratio)
      }
      this._dispatch(
        pass,
        'sconv4_head_prep:head_prep_main',
        [
          nHeads,
          headDim,
          0,
          layer.attn.qScale.dtype,
          { f: tc.qk_l2_clip_threshold },
          { f: tau },
          { f: tc.rms_norm_eps },
          0,
        ],
        [s.q, layer.attn.qScale.buffer],
        nHeads,
      )
      this._dispatch(
        pass,
        'sconv4_head_prep:head_prep_main',
        [nKv, headDim, 1, 0, { f: tc.qk_l2_clip_threshold }, { f: 1.0 }, { f: tc.rms_norm_eps }, 0],
        [s.kConv, layer.attn.qScale.buffer],
        nKv,
      )
      if (tc.use_value_norm_no_gamma) {
        this._dispatch(
          pass,
          'sconv4_head_prep:head_prep_main',
          [nKv, headDim, 2, 0, { f: 1.0 }, { f: 1.0 }, { f: tc.rms_norm_eps }, 0],
          [s.vConv, layer.attn.qScale.buffer],
          nKv,
        )
      }
      this._dispatch(
        pass,
        'sconv4_head_prep:head_prep_main',
        [
          nHeads,
          dRel,
          0,
          layer.attn.relScale.dtype,
          { f: tc.rel_l2_clip_threshold },
          { f: tau },
          { f: tc.rms_norm_eps },
          0,
        ],
        [s.r, layer.attn.relScale.buffer],
        nHeads,
      )

      this._affine(pass, s.sinksTmp, 0, nHeads, 1, h.sink_bias)
      // (f) KV Update + SDPA (IN-PASS!)
      const attnScale = 1.0 / Math.sqrt(headDim)
      if (layer.isSliding) {
        const writeSlot = kv.offset % kv.windowSize
        kv.positions[writeSlot] = qPos
        kv.offset += 1
        kv.activeLen = Math.min(kv.windowSize, kv.activeLen + 1)
        this._encCopyVec(pass, s.sinksTmp, 0, s.sinksAndGate, 0, nHeads)
        this._encCopyVec(pass, s.gateTmp, 0, s.sinksAndGate, nHeads, nHeads * headDim)
        const f16Flag = kv.f16Kv ? 1 : 0
        const writeThreads = kv.f16Kv ? kvC >> 1 : kvC
        this._dispatch(
          pass,
          'sdpa_local1024_sink:local_kv_write_main',
          [nKv, headDim, kv.windowSize, writeSlot, qPos, f16Flag, 0, 0],
          [s.kConv, s.vConv, kv.kBuf, kv.vBuf, kv.posBuf],
          Math.ceil(writeThreads / 128),
        )
        this._dispatch(
          pass,
          'sdpa_local1024_sink:local_sdpa_main',
          [
            nHeads,
            nKv,
            headDim,
            dRel,
            tc.sliding_window_size,
            kv.windowSize,
            kv.activeLen,
            qPos,
            { f: attnScale },
            layer.attn.relProj.dtype,
            f16Flag,
            capture,
          ],
          [s.q, s.r, layer.attn.relProj.buffer, kv.kBuf, kv.vBuf, kv.posBuf, s.sinksAndGate, s.attnOut],
          nHeads,
        )
      } else {
        const writeSlot = computeGlobalKvWriteSlot(kv.activeLen, kv.offset, kv.maxSlots)
        kv.positions[writeSlot] = qPos
        kv.offset += 1
        kv.activeLen = Math.min(kv.maxSlots, kv.activeLen + 1)
        this._encCopyVec(pass, s.sinksTmp, 0, kv.posAndSinks, nKv * kv.maxSlots, nHeads)

        const nGrp = headDim / 64
        this._dispatch(
          pass,
          'sdpa_global_gtkv_so4_sink:so4_r64_main',
          [nHeads, headDim, 0, 0],
          [s.q, s.qRot],
          nHeads * nGrp,
        )
        this._dispatch(
          pass,
          'sdpa_global_gtkv_so4_sink:so4_r64_main',
          [nKv, headDim, 0, 0],
          [s.kConv, s.kRot],
          nKv * nGrp,
        )
        this._dispatch(
          pass,
          'sdpa_global_gtkv_so4_sink:so4_r64_main',
          [nKv, headDim, 0, 0],
          [s.vConv, s.vRot],
          nKv * nGrp,
        )
        this._dispatch(
          pass,
          'sdpa_global_gtkv_so4_sink:gtkv_write_main',
          [nKv, headDim, kv.maxSlots, writeSlot, qPos, kv.quant4 ? 1 : 0, 0, 0],
          [s.kRot, s.vRot, kv.kvData, kv.kvSb, kv.posAndSinks],
          nKv * nGrp,
        )
        this._dispatch(
          pass,
          'sdpa_global_gtkv_so4_sink:global_sdpa_main',
          [
            nHeads,
            nKv,
            headDim,
            dRel,
            tc.rel_extent,
            kv.maxSlots,
            kv.activeLen,
            qPos,
            { f: attnScale },
            layer.attn.relProj.dtype,
            kv.quant4 ? 1 : 0,
            capture,
          ],
          [s.qRot, s.r, layer.attn.relProj.buffer, kv.kvData, kv.kvSb, kv.posAndSinks, s.attnOutRot],
          nHeads,
        )
        this._dispatch(
          pass,
          'sdpa_global_gtkv_so4_sink:so4_r64_main',
          [nHeads, headDim, 1, 0],
          [s.attnOutRot, s.attnOut],
          nHeads * nGrp,
        )
        this._dispatch(
          pass,
          'sdpa_global_gtkv_so4_sink:apply_attn_gate_main',
          [nHeads * headDim, 0, 0, 0],
          [s.attnOut, s.gateTmp],
          Math.ceil((nHeads * headDim) / 128),
        )
      }

      if (captureTrace) taps.attention(pass, kv)
      for (const [head, scale] of Object.entries(h.head_scales ?? {}))
        this._affine(pass, s.attnOut, +head * headDim, headDim, scale)
      // (g) o_proj + attn_sconv + block boundary + mlp AttentionResidual + mlp MessageController + post_attn_norm + Router + R_128!
      this._encR128(pass, s.attnOut, s.xRot, nHeads * headDim)
      this._encQuantDense(pass, layer.attn.oProj, s.xRot, s.attnProj, s.attnOut)
      this._affine(pass, s.attnProj, 0, hidden, h.attn_scale)
      this._dispatch(
        pass,
        'sconv4_head_prep:short_conv4_main',
        [hidden, layer.isBlockBoundary ? 0 : 1, layer.attnSconvW.dtype, 0],
        [s.attnProj, layer.attnSconvW.buffer, s.x, conv[2], s.residual],
        Math.ceil(hidden / 128),
      )

      transfer(pass, visit, 'attn', s.residual)
      if (layer.isBlockBoundary) {
        this._encCopyVec(pass, s.x, 0, s.blocks, nBlocks * hidden, hidden)
        nBlocks += 1
      }

      if (nBlocks > 0) {
        this._encCopyVec(pass, s.blocks, 0, s.statesTmp, 0, nBlocks * hidden)
      }
      this._encCopyVec(pass, s.residual, 0, s.statesTmp, nBlocks * hidden, hidden)
      this._dispatch(
        pass,
        'attn_residual_rmsnorm:attn_residual_main',
        [hidden, nBlocks + 1, 1, tc.attn_res_normalize_values ? 1 : 0, { f: 1e-6 }, capture, 0, 0],
        [s.statesTmp, layer.mlpResQuery.buffer, s.partTmp],
        1,
      )

      if (captureTrace)
        taps.field(pass, s.partTmp, 'mlp_res_weights', nBlocks + 1, hidden, a => Array.from(a))
      if (hasMessages) {
        this._encControllerInPass(
          pass,
          layer.controllers.mlp,
          s.partTmp,
          0,
          s.messages,
          3 * hidden,
          s.xNorm,
          h,
          taps,
        )
        this._encRmsNorm(pass, s.xNorm, layer.postAttnNorm, s.mlpIn, hidden)
      } else {
        this._encRmsNorm(pass, s.partTmp, layer.postAttnNorm, s.mlpIn, hidden)
      }

      if (captureTrace) taps.field(pass, s.mlpIn, 'moe', hidden)
      if (captureInputs) taps.inputsAt(pass, li, s.qIn, kInput, vInput, s.attnOut, s.mlpIn)
      this._encMatvec(pass, layer.router.gateWeight, s.mlpIn, s.routerLogits, hidden, nExp)
      this._dispatch(
        pass,
        'router_top8_softcap:router_topk_main',
        [nExp, topK, { f: tc.route_scale }, { f: h.route_temp ?? 1 }, routeOffset, capture],
        [s.routerLogits, layer.router.bias.buffer, s.topIndices, s.topWeights, this.hookBuffer],
        1,
      )
      if (captureTrace) taps.routes(pass)
      this._encR128(pass, s.mlpIn, s.xRot, hidden)

      // One MoE path for resident experts and streamed LRU batches. Preserve
      // inactive slots across sub-batches until every route has been written.
      let batches = [null],
        hasHot = true
      if (isFullGpu) {
        this._dispatch(
          pass,
          'router_top8_softcap:resolve_moe_slots_gpu_main',
          [nExp, topK, 0, 0],
          [s.topIndices, layer.expertSlotMapGPU, s.hotSlots, s.coldSlots],
          1,
        )
      } else {
        pass.end()
        enc.copyBufferToBuffer(s.topIndices, 0, s.stageTopIdx, 0, topK * 4)
        flushAndReset()
        await s.stageTopIdx.mapAsync(GPUMapMode.READ)
        mapAsyncCount++
        const ids = new Uint32Array(s.stageTopIdx.getMappedRange()).slice()
        s.stageTopIdx.unmap()
        const plan = this._planHotAndColdBatches(layer, ids)
        if (plan.batches.length) batches = plan.batches
        hasHot = plan.hotSlots.some(v => v >= 0)
        if (hasHot) this.device.queue.writeBuffer(s.hotSlots, 0, plan.hotSlots)
      }
      for (const [bi, batch] of batches.entries()) {
        if (!isFullGpu) {
          if (batch) {
            await this._stageColdBatchIntoLRU(layer, batch.batchCids)
            const coldSlots = new Int32Array(topK).fill(-1)
            for (const { k, cid } of batch.routes) coldSlots[k] = layer.lruSlotOfCold[cid]
            this.device.queue.writeBuffer(s.coldSlots, 0, coldSlots)
          }
          pass = enc.beginComputePass()
          passCount++
        }
        const runHot = hasHot && bi === 0,
          runCold = isFullGpu || !!batch,
          multi = batches.length > 1
        encMoeProj(pass, layer.moe.up_proj, s.xRot, s.moeUp, 0, runHot, runCold, multi)
        encMoeProj(pass, layer.moe.gate_proj, s.xRot, s.moeGate, 0, runHot, runCold, multi)
        this._dispatch(
          pass,
          'router_top8_softcap:softcap_swiglu_main',
          [topK * inter, { f: tc.mlp_gate_softcap }, { f: tc.mlp_up_softcap }, 0],
          [s.moeUp, s.moeGate, s.moeAct],
          Math.ceil((topK * inter) / 128),
        )
        if (neuronCount)
          this._dispatch(
            pass,
            'surgery:neurons_main',
            [neuronOffset, neuronCount, inter],
            [this.hookBuffer, s.topIndices, s.moeAct],
            Math.ceil(neuronCount / 64),
            topK,
          )
        this._encR128(pass, s.moeAct, s.moeActRot, inter, topK)
        encMoeProj(pass, layer.moe.down_proj, s.moeActRot, s.moeDown, inter, runHot, runCold, multi)
        if (bi < batches.length - 1) {
          pass.end()
          flushAndReset()
        }
      }
      if (captureTrace) taps.samples(pass)
      this._dispatch(
        pass,
        'router_top8_softcap:combine_routes_main',
        [hidden, topK, 0, 0],
        [s.moeDown, s.topWeights, s.mlpCombined],
        Math.ceil(hidden / 128),
      )
      this._affine(pass, s.mlpCombined, 0, hidden, h.moe_scale)
      transfer(pass, visit, 'mlp', s.mlpCombined)
      this._dispatch(
        pass,
        'sconv4_head_prep:short_conv4_main',
        [hidden, 1, layer.mlpSconvW.dtype, 0],
        [s.mlpCombined, layer.mlpSconvW.buffer, s.residual, conv[3], s.x],
        Math.ceil(hidden / 128),
      )
      if (h.skip) this._encCopyVec(pass, s.skipped, 0, s.x, 0, hidden)
      else if (steerCount)
        this._dispatch(
          pass,
          'surgery:steer_main',
          [steerOffset, steerCount],
          [this.hookBuffer, s.x],
          Math.ceil(steerCount / 64),
        )
      transfer(pass, visit, 'resid', s.x)
      if (captureTrace) {
        taps.field(pass, s.x, 'state', hidden)
        if (li === 5 || li === 17) {
          readout(pass)
          taps.lens(pass, visit)
        }
      }
      if (!isFullGpu) pass.end()
    }

    // 3. Prefill fast-skip: skip final_input, finalNorm, R_128, 201K lm_head, softcap_argmax, and stageArgmax.mapAsync!
    if (!computeLogits) {
      if (fullPass) fullPass.end()
      taps?.stage(enc)
      this.slab.flush()
      this.device.queue.submit([enc.finish()])
      submitCount += 1
      this.lastTokenStats = { computePasses: passCount, submits: submitCount, mapAsyncCalls: mapAsyncCount }
      this.lastTokenStats.mapAsyncCalls += Number(!!taps?.cursor)
      return { nextToken: -1, logitsSlice: null, ...(await taps?.finish()) }
    }

    // 4. Final AttentionResidual + RMSNorm + R_128 + lm_head + Softcap(30.0) + GPU Argmax!
    const readoutPass = fullPass || enc.beginComputePass()
    if (!fullPass) passCount += 1
    readout(readoutPass)
    if (captureTrace) {
      taps.lens(readoutPass, schedule.length - 1)
      taps.copy(readoutPass, s.finalH, 0, hidden, a => {
        taps.trace.preNormRms = Math.sqrt(a.reduce((sum, x) => sum + x * x, 0) / hidden + tc.rms_norm_eps)
      })
      taps.copy(readoutPass, s.xNorm, 0, hidden, a => (taps.trace.output = a.slice()))
    }
    readoutPass.end()
    taps?.stage(enc)

    const wantSampling = temperature > 1e-5
    const wantFullLogits = Boolean(returnFullLogits) || wantSampling
    const unpaddedVocab = tc.unpadded_vocab_size || tc.vocab_size
    if (wantFullLogits) {
      if (!this._stageFullLogits) {
        this._stageFullLogits = this._trackBuf(
          'scratch',
          align4(unpaddedVocab * 4),
          GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          'stageFullLogits',
        )
      }
      enc.copyBufferToBuffer(s.logits, 0, this._stageFullLogits, 0, unpaddedVocab * 4)
    } else {
      enc.copyBufferToBuffer(s.argmax, 0, s.stageArgmax, 0, 8)
    }
    const nRead = Math.min(readLogitsCount, 512, unpaddedVocab)
    if (nRead > 0 && !wantFullLogits) {
      enc.copyBufferToBuffer(s.logits, 0, s.stageLogits, 0, nRead * 4)
    }
    this.slab.flush()
    this.device.queue.submit([enc.finish()])
    submitCount += 1

    let nextToken
    let logitsSlice = null
    let fullLogitsOut = null
    if (wantFullLogits) {
      await this._stageFullLogits.mapAsync(GPUMapMode.READ)
      mapAsyncCount += 1
      const fullLogits = new Float32Array(this._stageFullLogits.getMappedRange(0, unpaddedVocab * 4).slice(0))
      this._stageFullLogits.unmap()
      if (wantSampling) {
        nextToken = sampleFromLogitsCPU(fullLogits, {
          temperature,
          topP,
          topK: sampleTopK,
          repetitionPenalty,
          recentIds,
          random,
        })
      } else {
        let bestIdx = 0
        let bestVal = -Infinity
        for (let i = 0; i < fullLogits.length; i++) {
          if (fullLogits[i] > bestVal) {
            bestVal = fullLogits[i]
            bestIdx = i
          }
        }
        nextToken = bestIdx
      }
      if (nRead > 0) logitsSlice = Array.from(fullLogits.subarray(0, nRead))
      if (returnFullLogits) fullLogitsOut = fullLogits
    } else {
      await s.stageArgmax.mapAsync(GPUMapMode.READ)
      mapAsyncCount += 1
      const am = new Uint32Array(s.stageArgmax.getMappedRange(0, 8).slice(0))
      s.stageArgmax.unmap()
      nextToken = am[0]
      if (nRead > 0) {
        await s.stageLogits.mapAsync(GPUMapMode.READ)
        mapAsyncCount += 1
        logitsSlice = Array.from(new Float32Array(s.stageLogits.getMappedRange(0, nRead * 4).slice(0)))
        s.stageLogits.unmap()
      }
    }
    this.lastTokenStats = { computePasses: passCount, submits: submitCount, mapAsyncCalls: mapAsyncCount }
    const captured = await taps?.finish()
    if (captureTrace) {
      const winner = wantSampling
        ? captured.trace.pass_lens.at(-1).logits.reduce((best, v, i, a) => (v > a[best] ? i : best), 0)
        : nextToken
      captured.trace.winningRow = await this.weights.rows(this.weights.target('lm_head'), winner, winner + 1)
    }
    this.lastTokenStats.mapAsyncCalls += Number(!!taps?.cursor) + Number(captureTrace)
    this.lastTokenStats.submits += Number(captureTrace)
    if (this.shaderErrors.length) throw Error(this.shaderErrors.join('\n'))
    return { nextToken, logitsSlice, fullLogits: fullLogitsOut, ...captured }
  }

  async dispose() {
    this._resetMemoryLedgers()
    this.denseMap?.clear()
    this.device?.destroy()
    this.pipelines = {}
    this.bgls = {}
    this._bglPool.clear()
    this.globalFixed = {}
    this.lmHead = null
    this.embedTarget = null
    this.msgQueriesByCoreIdx = []
    this.adapter = null
    this.device = null
    this.tokenizer = null
    await releaseOpfsWorker()
  }
}
