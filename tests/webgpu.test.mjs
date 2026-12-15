import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { once } from 'node:events'
import { byteRanges, webgpuServer } from '../scripts/webgpu-serve.mjs'
import {
  applyRInvCPU,
  bitsFor,
  computeHgtLeaceProjector,
  decodeQuantRows,
  dot,
  halfBits,
  packRaw,
  rowBytes,
  unpackRaw,
  WeightOverlay,
} from '../src/webgpu/overlay.js'
import { WebGPUAtlasBackend, toyTokens } from '../src/webgpu/adapter.js'
import { resolveSchedule } from '../src/webgpu/trace.js'
import { Surgery } from '../src/surgery.js'

const near = (x, y, tol = 1e-5) => assert.ok(Math.abs(x - y) < tol, `${x} vs ${y}`)

// Independent direct Kronecker product of the signed L4 transform and
// the Sylvester matrix. Avoid testing the decoder against its own inverse.
function rotate(x, signs) {
  const L = [
    [1, -1, -1, -1],
    [1, 1, -1, 1],
    [1, 1, 1, -1],
    [1, -1, 1, 1],
  ]
  const parity = n => (n === 0 ? 1 : -parity(n & (n - 1)))
  const block = signs.length
  return Float64Array.from(x, (_, i) => {
    const off = i - (i % block)
    let a = 0
    for (let k = 0; k < block; k++)
      a += x[off + k] * signs[k] * L[i % 4][k % 4] * parity(((i % block) & k) >> 2)
    return a / Math.sqrt(block)
  })
}
for (const [mode, bits] of Object.entries(bitsFor))
  for (const blockSize of [64, 128]) {
    test(mode + ' decodes row and column ranges, inverse R_' + blockSize + ' and GEMV', () => {
      const K = blockSize * 2,
        N = 3,
        c = mode.startsWith('vq') ? 4 : 1
      const signs = Float32Array.from({ length: blockSize }, (_, i) => (i % 3 ? 1 : -1))
      const x = Float32Array.from({ length: K }, (_, i) => Math.sin(i) * 0.25)
      const rotated = rotate(x, signs)
      applyRInvCPU(rotated, signs).forEach((v, i) => near(v, x[i], 1e-6))
      const weight = new Uint8Array(rowBytes(mode, K, blockSize) * N)
      const scales_u8 = Uint8Array.of(64, 17, 255, 33, 99, 100)
      const row_scale = Uint16Array.from([0.5, 0.25, 0.125], halfBits)
      const cb = Float32Array.from({ length: (1 << bits) * c }, (_, i) => Math.cos(i))
      const expected = new Float32Array(N * K)
      for (let b = 0; b < 6; b++) {
        for (let i = 0; i < blockSize / c; i++) {
          const idx = (i * 19 + 3 + b * 11) % (1 << bits)
          for (let bit = 0; bit < bits; bit++) {
            const k = i * bits + bit
            weight[(b * weight.length) / 6 + (k >> 3)] |= ((idx >> bit) & 1) << (k % 8)
          }
          for (let j = 0; j < c; j++)
            expected[b * blockSize + c * i + j] =
              ((cb[c * idx + j] * scales_u8[b]) / 255) * 2 ** (-1 - (b >> 1))
        }
      }
      const m = { K, N, weight, mode, row_scale, scales_u8, signs, blockSize, codebooks: { [mode]: cb } }
      const decoded = decodeQuantRows(m)
      for (let i = 0; i < N; i++) near(dot(decoded, x, i * K), dot(expected, rotated, i * K))
      assert.deepEqual(decodeQuantRows(m, 1, 2, 3, blockSize + 4), decoded.slice(K + 3, K + blockSize + 4))
    })
  }

test('binary LEACE removes the centered covariance and is idempotent in primal and dual spaces', () => {
  for (const d of [5, 128, 2304]) {
    const x = Array.from({ length: 8 }, (_, i) =>
      Float64Array.from(
        { length: d },
        (_, j) => Math.sin(i + j * 0.05) + Math.cos(i * j * 4) + (i < 4 ? 0.1 : 0),
      ),
    )
    const { rank, U, V, max_cov_residual, idempotence_err } = computeHgtLeaceProjector(
      x.slice(0, 4),
      x.slice(4),
    )
    assert.equal(rank, 1)
    assert.ok(max_cov_residual < 1e-12 && idempotence_err < 1e-12)
    const erased = x.map(row => row.map((v, j) => v - U[j] * dot(row, V)))
    for (const row of erased) near(dot(row, V), 0, 1e-12)
    for (let j = 0; j < d; j++)
      near(erased.reduce((s, row, i) => s + row[j] * (i < 4 ? 1 : -1), 0) / 8, 0, 1e-12)
  }
  assert.equal(computeHgtLeaceProjector([[1, 2]], [[1, 2]]).rank, 0)
  assert.throws(() => computeHgtLeaceProjector([], [[1]]))
})
test('composed projection overlays agree with direct multiplication and replay from pristine weights', async () => {
  const raw = Float32Array.from({ length: 16 }, (_, i) => i / 8 - 1)
  const read = (a, b) => raw.slice(4 * a, 4 * b)
  const x = Float32Array.of(1, -2, 3, 4)
  const y = data => Float32Array.from(x, (_, r) => dot(data, x, 4 * r))
  const steps = [
    { op: 'scale', scale: 2 },
    { op: 'scale_slice', scale: 0.25, row_start: 1, row_end: 3 },
    { op: 'zero_slice', col_start: 2, col_end: 3 },
    { op: 'scale_slice', key: 'layers.1.self_attn.o_proj', head_idx: 1, scale: 2 },
    { op: 'zero_slice', key: 'layers.1.self_attn.q_proj', head_idx: 0 },
    {
      op: 'set_cells',
      cells: [
        [0, 0, 5],
        [2, 1, -1],
      ],
    },
    { op: 'leace_clamp', alpha: 0.65 },
    { op: 'add_noise', seed: 123, std: 0.01 },
  ]
  const proj = computeHgtLeaceProjector([[1, 0, 2, 3]], [[0, 1, 0, 1]])
  const replay = async specs => {
    const lab = new WeightOverlay(4, 4, 2)
    for (const spec of specs) {
      await lab.append(spec, read, proj)
      const after = lab.applyRows(raw.slice())
      lab.applyOutput(y(raw), x).forEach((v, i) => near(v, y(after)[i]))
    }
    return lab.applyRows(raw.slice())
  }
  const final = await replay(steps)
  assert.deepEqual(await replay(steps), final)
  const cells = await replay(steps.slice(0, 6))
  assert.deepEqual(
    Array.from(cells.slice(0, 4), v => v || 0),
    [5, 0, 0, 0],
  )
  assert.equal(cells[9], -1)
  assert.equal(cells[14], 0)
  assert.deepEqual(await replay([]), raw)
  assert.deepEqual(
    await replay([steps[0]]),
    raw.map(v => 2 * v),
  )
})
test('raw dtype roundtrips and FP16 ties', () => {
  const data = Float32Array.of(0, -0, 1, -0.25, 100, 2 ** -14)
  for (const dtype of ['F32', 'F16', 'BF16']) assert.deepEqual(unpackRaw(packRaw(data, dtype), dtype), data)
  assert.equal(halfBits(1 + 2 ** -11), 0x3c00)
  assert.equal(halfBits(2 ** -24), 1)
})
test('router bias precedence, scopes and clamps', () => {
  const tc = {
    n_routed_experts: 16,
    num_experts_per_tok: 4,
    hidden_size: 128,
    intermediate_size: 64,
    num_attention_heads: 2,
  }
  const plan = resolveSchedule(tc, [{ li: 1 }], {
    passes: { 0: { msg_scale: 0 } },
    layers: { 1: { pin_experts: [1, 2] } },
    visits: { 0: { ban_experts: [2], neuron_edits: { 3: { 1: { clamp: 0.5, scale: 3 } } } } },
  })
  assert.deepEqual(Array.from(plan.data.slice(1, 4)), [0, 100, -1e9])
  assert.equal(plan.visits[0].h.msg_scale, 0)
  assert.deepEqual(Array.from(plan.data.slice(-4)), [3, 1, 0, 0.5])
  assert.throws(() => resolveSchedule(tc, [{ li: 1 }], { layers: { 1: { route_temp: 0 } } }))
})
test('Surgery serializes WebGPU requests, recording and disposal across a rejection', async () => {
  const s = new Surgery(),
    a = new WebGPUAtlasBackend(),
    log = []
  s.backend = a
  s.status = { backend: 'webgpu', toy: true }
  a.engine = {
    weights: {
      async inspect({ key }) {
        log.push('start ' + key)
        await new Promise(r => setTimeout(r, 5))
        log.push('end ' + key)
        if (key === 'bad') throw Error('bad')
        return key
      },
    },
    dispose: () => log.push('dispose'),
  }
  a._run = (body, progress) => {
    log.push(body.prompt)
    progress(1, 1)
    return { recording: 'ok' }
  }
  const bad = s.inspectTensor({ key: 'bad' })
  const good = s.inspectTensor({ key: 'good' })
  const recorded = s.recordLive('record', 0, (n, m) => log.push(n / m))
  const disconnected = s.disconnectWebGPU()
  await assert.rejects(bad)
  assert.equal(await good, 'good')
  assert.equal(await recorded, 'ok')
  await disconnected
  assert.deepEqual(log, ['start bad', 'end bad', 'start good', 'end good', 'record', 1, 'dispose'])
  assert.equal(s.label, 'Offline replay')
  assert.deepEqual(toyTokens('one two'), toyTokens('one two'))
})
test('Range server serves suffixes, bounded, open and multipart requests, HEAD, 416, OPTIONS and isolated roots', async t => {
  const server = await webgpuServer()
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  t.after(() => server.close())
  const url = 'http://127.0.0.1:' + server.address().port
  const head = await fetch(url, { method: 'HEAD' })
  assert.equal(head.headers.get('cross-origin-opener-policy'), 'same-origin')
  assert.equal(head.headers.get('cross-origin-embedder-policy'), 'require-corp')
  assert.equal(head.headers.get('accept-ranges'), 'bytes')
  const size = Number(head.headers.get('content-length'))
  assert.deepEqual(byteRanges('bytes=-5,2-,1-7', 10), [
    { start: 5, end: 9 },
    { start: 2, end: 9 },
    { start: 1, end: 7 },
  ])
  const range = value => fetch(url, { headers: { Range: 'bytes=' + value } })
  const start = await range('0-8')
  assert.equal(start.status, 206)
  assert.equal(await start.text(), '<!doctype')
  assert.equal((await range('-3')).headers.get('content-range'), `bytes ${size - 3}-${size - 1}/${size}`)
  assert.match(await (await range('0-8,10-15')).text(), /Content-Range: bytes 10-15/)
  assert.equal((await range(size + '-')).status, 416)
  assert.equal((await fetch(url, { method: 'OPTIONS' })).status, 204)
  assert.equal((await fetch(url + '/model/%2e%2e%2fpackage.json')).status, 404)
})
test('standalone build embeds shaders and worker without CDN or personal paths', () => {
  const html = readFileSync('index.html', 'utf8')
  assert.ok(
    !/(?:cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com|\/Users\/|<script[^>]+src=|<link[^>]+href="https?:)/i.test(
      html,
    ),
  )
  assert.ok(
    html.includes('fn local_sdpa_main') &&
      html.includes('fn overlay_main') &&
      html.includes('createSyncAccessHandle'),
  )
})

test('selective revert recompiles later edits and failed recipe import restores the previous stack', async () => {
  const { WeightLab } = await import('../src/webgpu/weights.js')
  const lab = new WeightLab({
    manifest: {
      modules: {
        'language_model.model.embed_tokens': {
          input_dims: 128,
          output_dims: 8,
          mode: 'vq8',
          category: 'embed',
        },
      },
    },
    denseMap: new Map(),
    textCfg: { head_dim: 64 },
  })
  const key = 'embed_tokens'
  const base = Float32Array.from({ length: 8 * 128 }, (_, i) => i * 0.125)
  lab.base = async (t, r, b) => base.slice(r * 128, b * 128)
  const window = () => lab.inspect({ key, rows: 2, cols: 4 })
  const initial = await window()
  const { edit } = await lab.edit({ key, op: 'scale', scale: 3 })
  await lab.edit({ key, op: 'zero_slice', col_start: 1, col_end: 2 })
  await lab.edit({ key, op: 'set_cells', cells: [[1, 2, 3]] })
  await lab.revert({ edit_id: edit.edit_id })
  const expected = await window()
  assert.deepEqual(expected.values[1], [16, 0, 3, 16.375])
  assert.ok(expected.is_edited && expected.stats.l2_norm < initial.stats.l2_norm)
  const ids = lab.edits.map(e => e.edit_id)
  await assert.rejects(
    lab.replace([
      { key, op: 'scale', scale: 0 },
      { op: 'scale', key: 'missing', scale: 3 },
    ]),
  )
  assert.deepEqual(
    lab.edits.map(e => e.edit_id),
    ids,
  )
  assert.deepEqual(await window(), expected)
  assert.equal((await lab.revert({ key })).reverted, 2)
  assert.deepEqual(await window(), initial)
})

test('toy FP16 export pads idle slots without losing probability mass', async () => {
  const { TraceWriter } = await import('../src/webgpu/recording.js')
  const { decodeHalf, readPass } = await import('../src/model.js')
  const x = new Float32Array(128).fill(2)
  const visits = [
    {
      attention: x,
      moe: x,
      ids: [0, 4, 2, 9],
      scores: [0.25321, 0.25171, 0.25003, 0.24505],
      router: new Float32Array(16),
      attn_weights: [0.5, 0.75],
      sinks: [0.5, 0.25],
      samples: new Float32Array(96),
    },
  ]
  const writer = new TraceWriter(1, 1)
  writer.append({ embed: x, visits, output: x, winningRow: x }, 1)
  const values = decodeHalf(Buffer.from(writer.finish(), 'base64'))
  const [v] = readPass('custom', 0, values, {
    layer_indices: [0],
    steps: [{ offset: 0, visit_meta: [{}] }],
  }).layers
  assert.equal(new Set(v.ids).size, 8)
  assert.equal(
    v.scores.reduce((a, b) => a + b, 0),
    1,
  )
  assert.ok(v.scores.slice(4).every(x => x === 0))
  assert.ok(v.sinks.slice(2).every(x => x === 1))
  assert.ok(v.attention.slice(128).every(x => x === 0))
})

test('seeded add_noise replays the Python float32 default_rng stream', async () => {
  const { createHash } = await import('node:crypto')
  const edit = new WeightOverlay(64, 128)
  const base = () => new Float32Array(8192)
  await edit.append({ op: 'add_noise', seed: 17, std: 1 }, base)
  // SHA-256 of np.random.default_rng(17).standard_normal(8192, dtype=np.float32).tobytes()
  assert.equal(
    createHash('sha256').update(edit.applyRows(base())).digest('hex'),
    'c796f20810102c0a56044e6705297d0efba6a7b004d6f1f2870ff911f94714fc',
  )
})

import { inspectNeurons } from '../src/webgpu/recording.js'
import { WeightLab } from '../src/webgpu/weights.js'
import { PureJSBPETokenizer } from '../src/webgpu/bpe_tokenizer.js'
import { patchVisits, recoveryMetrics } from '../src/webgpu/trace.js'
import { fetchRangeBytes, SafetensorsShardHandle } from '../src/webgpu/safetensors_opfs.js'
import { downloadMeter } from '../src/webgpu/panel.js'

test('DLA uses the pre-norm RMS, edited hidden, contrastive head rows and route shares exactly once', async () => {
  const lab = Object.create(WeightLab.prototype)
  lab.downProjections = new Map()
  lab.target = (key, id) => ({ key, id, N: 2, K: 3 })
  lab.rows = async ({ key }, start, end) => {
    if (key === 'lm_head') {
      assert.equal(end, start + 1)
      return [
        [3, 1],
        [1, 3],
      ][start]
    }
    if (key === 'norm') return [2, 1]
    if (key.endsWith('down_proj')) return [1, 0, 2, 0, 1, 2]
    return new Float32Array(6)
  }
  const e = { textCfg: { hidden_size: 2, intermediate_size: 3, n_routed_experts: 3 }, weights: lab }
  const edits = { 0: { clamp: 2 }, 1: { clamp: 3 }, 2: { clamp: 1 } }
  const trace = {
    indices: [0],
    preNormRms: [2],
    choices: [[[0, 'A']]],
    neurons: [[{ moe: [0, 0], ids: [0, 1], scores: [0.25, 0.75] }]],
    hooks: [{ h: { neuron_edits: { 0: edits, 1: edits, 2: edits } } }],
  }
  const inspect = opts =>
    inspectNeurons(
      e,
      trace,
      { visit: 0, token_idx: 0, expert_id: 0, foil_id: 1, sort_by: 'index', ...opts },
      i => 'AB'[i],
    )
  const r = await inspect({ include_experts: true })
  assert.equal(r.target_text, 'A')
  assert.equal(r.foil_text, 'B')
  assert.deepEqual(
    r.neurons.map(n => n.dla_unit),
    [4, -3, 2],
  )
  assert.deepEqual(
    r.neurons.map(n => n.dla),
    [1, -0.75, 0.5],
  )
  assert.equal(r.expert_dla, 0.75)
  assert.deepEqual(r.expert_dla_all, [
    { expert_id: 0, routing_share: 0.25, dla: 0.75 },
    { expert_id: 1, routing_share: 0.75, dla: 2.25 },
  ])
  const idle = await inspect({ expert_id: 2 })
  assert.equal(idle.expert_dla, 3)
  assert.equal(idle.expert_dla_all, null)
  for (const [sort_by, order] of Object.entries({
    dla_abs: [0, 1, 2],
    dla_pos: [0, 2, 1],
    dla_neg: [1, 2, 0],
  }))
    assert.deepEqual(
      (await inspect({ sort_by })).neurons.map(n => n.index),
      order,
    )
  assert.equal((await inspect({ target_id: 1, foil_id: 0 })).expert_dla, -r.expert_dla)
  assert.equal((await inspect({ target_id: 1 })).expert_dla, 0)
  assert.equal((await inspect({ foil_id: null })).expert_dla, 3.625)
  for (const args of [{ target_id: 2 }, { foil_id: -1 }, { include_experts: 1 }])
    await assert.rejects(inspect(args))
})

test('chat formatting is opt-in, tokenizes exactly once and preserves raw toy input', () => {
  const backend = new WebGPUAtlasBackend()
  const prompt = 'A → B?'
  const expected =
    '<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_system|><|content_text|>You are a helpful, concise assistant.<|end_message|><|message_user|><|content_text|>A → B?<|end_message|><|message_model|><|content_text|>'
  const tokenizer = new PureJSBPETokenizer({})
  tokenizer.encode = text => [text]
  backend.engine = { tokenizer }
  assert.deepEqual(backend.tokenize(prompt).ids, [prompt])
  assert.deepEqual(backend.tokenize(prompt, true).ids, [expected])
  assert.throws(() => backend.tokenize(prompt, 'true'))
  backend.engine.tokenizer = null
  assert.deepEqual(backend.tokenize(prompt, true), toyTokens(prompt))
})

test('sweep visit eligibility and recovery preserve signed overshoot and the zero-gap guard', () => {
  const schedule = [
    ...Array(6).keys(),
    ...Array.from({ length: 36 }, (_, i) => 6 + (i % 12)),
    18,
    19,
    20,
    21,
    22,
    23,
  ].map(li => ({ li }))
  assert.equal(patchVisits(schedule, 'resid', 1).length, 48)
  const msg = patchVisits(schedule, 'msg', 2)
  assert.deepEqual(
    msg.map(x => x.visit),
    Array.from({ length: 12 }, (_, i) => 18 + i * 2),
  )
  assert.deepEqual(msg[6], { visit: 30, phys: 6, pass_idx: 3 })
  assert.equal(patchVisits(schedule, 'attn', 2).length, 24)
  assert.throws(() => patchVisits(schedule, 'mlp', 0))
  assert.throws(() => patchVisits(schedule, 'total', 1))
  assert.deepEqual(recoveryMetrics(5, -1, 2), { logit_diff: 2, delta_logit_diff: 3, recovery: 0.5 })
  assert.equal(recoveryMetrics(5, -1, -4).recovery, -0.5)
  assert.equal(recoveryMetrics(-1, 1, -3).recovery, 2)
  assert.equal(recoveryMetrics(1, 1 + 1e-7, 9).recovery, 0)
})

test('abort cancels an in-flight Range request and never falls through to a second backing', async t => {
  let count = 0
  const ctrl = new AbortController()
  t.mock.method(globalThis, 'fetch', async (url, { signal }) => {
    count++
    assert.equal(signal, ctrl.signal)
    ctrl.abort()
    signal.throwIfAborted()
  })
  await assert.rejects(
    SafetensorsShardHandle.open('https://example.org', 'a.safetensors', {
      useOpfs: false,
      cacheInRam: true,
      expectedBytes: 4096,
      signal: ctrl.signal,
    }),
    { name: 'AbortError' },
  )
  assert.equal(count, 1)
  const s = new Surgery()
  await assert.rejects(s.connectWebGPU({}, null, ctrl.signal), { name: 'AbortError' })
  assert.equal(s.loading, false)
  assert.equal(s.live, false)
  await assert.rejects(fetchRangeBytes('unused', 2, 1))
})

test('download meter counts bytes across shard boundaries and reports an ETA', () => {
  const meter = downloadMeter(0)
  assert.equal(meter('Preparing', null, 10), 'Preparing')
  assert.equal(
    meter('A', { shard: 'a', done: 28.4e6, remaining: 28.4e6 * 165 }, 1000),
    'A · 28.4 MB/s · ~2m 45s left',
  )
  assert.match(meter('B', { shard: 'b', done: 28.4e6, remaining: 0 }, 2000), /28\.4 MB\/s/)
})
