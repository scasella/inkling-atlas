import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { Surgery, surgeryVisuals, resolveHook } from '../src/surgery.js'
import { examples, visitInfo, readPass, decodeHalf, position, A } from '../src/model.js'
import { expertPanel, attentionPanel, loopPanel, residualPanel, jaccard } from '../src/layers.js'
import { neuronRows } from '../src/neurons.js'
import { layerInspector } from '../src/inspect.js'
import { comparisonRows, comparison, badges } from '../src/charts.js'
import { matrixPanel, sliceSpec } from '../src/matrices.js'
import { probabilitiesPanel, vectorPanel } from '../src/probes.js'
import { applySurgery, makeNetwork } from '../src/network.js'

test('visit, physical and pass hooks match the engine precedence and scene indices', async () => {
  const s = new Surgery()
  assert.equal(s.tokens, 0)
  assert.equal(s.loopPasses, 3)
  assert.equal(s.diffMode, false)
  s.setVisitHook('passes', 2, { msg_scale: 0, ban_experts: [6], head_scales: { 2: 1.5 } })
  s.setVisitHook('layers', 11, { msg_scale: 1.2, ban_experts: [12] })
  s.toggleHeadMute('visits', 23, 4)
  s.toggleExpertPin('visits', 23, 127)
  const v = visitInfo(24)
  assert.deepEqual(resolveHook(s.hooks, v), {
    msg_scale: 1.2,
    ban_experts: [6, 12],
    pin_experts: [127],
    head_scales: { 2: 1.5, 4: 0 },
  })
  s.toggleExpertBan('visits', 23, 127)
  assert.equal(s.hooks.visits[23].pin_experts, undefined)
  await s.undo()
  assert.deepEqual(s.hooks.visits[23].pin_experts, [127])
  assert.equal(s.editedVisits.size, 14)
  assert.deepEqual(s.blockedMsgPasses, new Set([2]))
  await s.clearAllEdits()
  s.setVisitHook('visits', 23, { msg_scale: 0 })
  assert.deepEqual([...s.editedVisits], [24])
  assert.deepEqual([...s.blockedMsgPasses], [2])
  const graph = makeNetwork('model')
  applySurgery(graph, { ...s.visuals(), diffMode: true, visitDivergence: Array(48).fill(0.25) })
  assert.ok(graph.cables.some(c => c.loopArc && c.blocked && c.passIdx === 2))
  assert.ok(graph.plates.some(p => p.layer === 24 && p.edited && p.divergence === 0.25 && p.diffMode))
  await s.undo()
  assert.equal(s.count, 0)
  s.setLoops(9)
  assert.ok(s.active)
  await s.undo()
  assert.equal(s.loopPasses, 3)
})

test('multi-target weight patches highlight all physical uses and undo by server ID', async () => {
  const s = new Surgery(),
    calls = []
  const edit = {
    edit_id: 'a',
    key: 'layers.11.self_attn.q_proj',
    targets: [{ key: 'layers.11.self_attn.q_proj' }, { key: 'layers.17.self_attn.v_proj' }],
  }
  s.request = async (path, body) => {
    calls.push([path, body])
    return { edit, active_weight_edits: path === 'weight/edit' ? [edit] : [] }
  }
  await s.applyWeightEdit({ op: 'leace_clamp' })
  assert.deepEqual([...s.editedVisits], [12, 18, 24, 30, 36, 42])
  await s.undo()
  assert.deepEqual(calls.at(-1), ['weight/revert', { edit_id: 'a' }])
  assert.equal(s.count, 0)
  const all = surgeryVisuals({ loop_passes: 9 }, {}, [{ key: 'message_queries' }])
  assert.equal(all.editedVisits.size, 96)
  assert.equal(Math.min(...all.editedVisits), 19)
})

test('slice and head payloads use engine bounds, including expert zero', () => {
  const t = { key: 'layers.2.mlp.switch_mlp.gate_proj', expert_id: 0 }
  assert.deepEqual(sliceSpec(t, 'row', 3, 5, {}, 1.5, false), {
    ...t,
    op: 'scale_slice',
    scale: 1.5,
    row_start: 3,
    row_end: 4,
  })
  const window = { row_start: 12, col_start: 20, rows: 16, cols: 4 }
  assert.deepEqual(sliceSpec(t, 'window', 13, 21, window, 1, true), {
    ...t,
    op: 'zero_slice',
    row_start: 12,
    row_end: 28,
    col_start: 20,
    col_end: 24,
  })
  const q = { key: 'layers.11.self_attn.q_proj' }
  assert.deepEqual(sliceSpec(q, 'head', 0, 0, {}, 0, true, 23), { ...q, op: 'zero_slice', head_idx: 23 })
})

test('auto apply coalesces changes and suppresses stale traces', async () => {
  const s = new Surgery(),
    calls = [],
    results = []
  const ex = examples.fox
  const recording = { ...ex, values: readFileSync('data/fox.bin').toString('base64') }
  let release
  const first = new Promise(resolve => {
    release = resolve
  })
  s.status = { mock: true }
  s.request = async (path, body) => {
    assert.equal(path, 'run')
    calls.push(body)
    if (calls.length === 1) await first
    return { recording }
  }
  s.onResult = ex => results.push(ex)
  const job = s.runLive()
  await Promise.resolve()
  s.autoApply = true
  for (const scale of [0.1, 0.2, 0.7]) s.setVisitHook('visits', 23, { attn_scale: scale })
  release()
  await job
  assert.equal(results.length, 0)
  await new Promise(resolve => setTimeout(resolve, 210))
  assert.equal(calls.length, 2)
  assert.deepEqual(calls[1], {
    prompt: ex.prompt,
    tokens: 0,
    hooks: { visits: { 23: { attn_scale: 0.7 } }, layers: {}, passes: {} },
    loop_passes: 3,
    chat_mode: false,
    compare_baseline: true,
  })
  assert.equal(results.length, 1)
  assert.equal(s.busy, false)
})

test('recipe import restores server-normalized state, failed imports preserve existing edits', async () => {
  const s = new Surgery(),
    recipe = {
      model_id: 'test',
      loop_passes: 5,
      hooks: { layers: { 11: { sink_bias: 1 } } },
      weight_edits: [{ key: 'lm_head', op: 'scale', scale: 0.9 }],
    }
  s.request = async (path, body) => {
    assert.equal(path, 'recipe')
    if (!body) return recipe
    assert.deepEqual(body, { recipe })
    return { recipe, active_weight_edits: [{ ...recipe.weight_edits[0], edit_id: 'test' }] }
  }
  await s.importRecipe(JSON.stringify(recipe))
  assert.equal(s.count, 2)
  assert.equal(s.loopPasses, 5)
  assert.equal((await s.exportRecipe()).weight_edits[0].scale, 0.9)
  await assert.rejects(s.importRecipe('{}'))
  assert.equal(s.count, 2)
})

test('interactive panels use real routing slots, pass boundaries, banks and signed values', () => {
  const ex = examples.fox,
    pass = readPass('fox', 4, decodeHalf(readFileSync('data/fox.bin')))
  const ctx = { pass, frame: position(A(24), ex), layer: 24, ex }
  for (const panel of [
    expertPanel,
    attentionPanel,
    loopPanel,
    residualPanel,
    matrixPanel,
    probabilitiesPanel,
    vectorPanel,
  ]) {
    const { body } = panel(ctx, {})
    assert.doesNotMatch(body, /undefined|NaN|Qwen|shared expert/)
  }
  assert.match(expertPanel(ctx, {}).body, /Connect a live engine to inspect all 1,152 ranked neurons/)
  assert.equal(expertPanel(ctx, {}).body.match(/<tr><td>/g).length, 8)
  assert.match(matrixPanel(ctx, {}).body, /value="col">Column/)
  assert.equal(expertPanel(ctx, {}).body.match(/data-expert=/g).length, 136)
  assert.equal(attentionPanel(ctx, {}).body.match(/data-head=/g).length, 24)
  assert.match(layerInspector(pass, ctx.frame, 24), /data-hook="msg_scale"/)
  assert.doesNotMatch(layerInspector(pass, ctx.frame, 12), /data-hook="msg_scale"/)
  assert.match(loopPanel(ctx, {}).body, /−0.306/)
  assert.match(matrixPanel(ctx, {}).body, /layers.11.controllers.attn.gain_weight/)
  const last = readPass('fox', ex.steps.length - 1, decodeHalf(readFileSync('data/fox.bin')))
  jaccard(last).forEach((row, i) =>
    row.forEach((x, j) => assert.ok(Math.abs(x - ex.metrics.loop_jaccard[i][j]) < 1e-12)),
  )
  assert.equal(comparison(last), false)
  last.edits_applied = { hooks: { visits: { 23: { msg_scale: 0 } } } }
  last.baseline_choices = last.choices.toReversed()
  assert.ok(comparison(last))
  assert.match(badges(last, ex), /Top-1 Flipped/)
  assert.match(comparisonRows(last), /dual/)
})

test('neuron overrides replace one specification and undo preserves other experts and scopes', async () => {
  const s = new Surgery()
  s.setNeuronEdit('passes', 2, 95, 412, { clamp: -1 })
  s.setNeuronEdit('layers', 11, 95, 17, { scale: 2, bias: 1 })
  s.setNeuronEdit('visits', 23, 95, 412, { scale: 0 })
  s.setNeuronEdit('visits', 23, 0, 0, { bias: 0.5 })
  const edits = () => resolveHook(s.hooks, visitInfo(24)).neuron_edits
  assert.deepEqual(edits(), { 95: { 17: { scale: 2, bias: 1 }, 412: { scale: 0 } }, 0: { 0: { bias: 0.5 } } })
  assert.deepEqual(s.hooks.passes[2].neuron_edits, { 95: { 412: { clamp: -1 } } })
  s.clearExpertNeuronEdits('visits', 23, 95)
  assert.deepEqual(edits()[95][412], { clamp: -1 })
  assert.deepEqual(s.hooks.visits[23].neuron_edits, { 0: { 0: { bias: 0.5 } } })
  await s.undo()
  assert.deepEqual(edits()[95][412], { scale: 0 })
  s.setNeuronEdit('visits', 23, 95, 412, null)
  s.setNeuronEdit('visits', 23, 0, 0, null)
  assert.equal(s.hooks.visits[23], undefined)
  await s.undo()
  assert.deepEqual(edits()[0][0], { bias: 0.5 })
})

test('mock inspection ranks, pins ablations and includes an out-of-range jump only once', async () => {
  const s = new Surgery()
  const params = { visit: 23, token_idx: 2, expert_id: 95, sort_by: 'contrib', top_k: 1, query: 1151 }
  const ablated = { index: 412, hidden: 0, edit: { scale: 0 } }
  s.request = async (path, body) => {
    assert.equal(path, 'neurons/inspect')
    assert.deepEqual(body, params)
    return {
      neurons: [
        { index: 17, hidden: 1 },
        { index: 1151, hidden: 0.05 },
      ],
      edited_neurons: [ablated],
    }
  }
  const data = await s.inspectNeurons(params)
  assert.deepEqual(
    neuronRows(data, params.query).map(r => r.index),
    [1151, 412, 17],
  )
  data.neurons.push(ablated)
  assert.deepEqual(
    neuronRows(data).map(r => r.index),
    [412, 17, 1151],
  )
})

import { deflateSync } from 'fflate'
import { encodeRecipe, decodeRecipe } from '../src/share.js'
import { recoveryGrid } from '../src/patching.js'

const shared = {
  v: 1,
  prompt: 'π * 2?\n🔬 #& <user>',
  tokens: 4,
  chat_mode: true,
  loop_passes: 6,
  hooks: {
    visits: { 23: { msg_scale: 0, neuron_edits: { 95: { 412: { clamp: 0 } } } } },
    passes: { 2: { msg_channel_scales: { k: 0.2 } } },
  },
  weight_edits: [
    { key: 'norm', op: 'scale', scale: 0.95 },
    {
      key: 'layers.11.mlp.switch_mlp.down_proj',
      expert_id: 0,
      op: 'zero_slice',
      col_start: 412,
      col_end: 413,
    },
    { key: 'layers.11.self_attn.q_proj', op: 'scale_slice', scale: 0.25, head_idx: 23 },
    { key: 'lm_head', op: 'set_cells', cells: [[100, 4, -0.8]] },
    {
      key: 'layers.11.self_attn.q_proj',
      op: 'leace_clamp',
      layer_ids: [11],
      projections: ['q_proj', 'k_proj'],
      positive_prompts: ['authority'],
      negative_prompts: ['evidence'],
      alpha: 0.5,
    },
  ],
}
const pack = bytes => '#recipe=' + Buffer.from(deflateSync(bytes)).toString('base64url')
test('shared recipe has a portable URL-safe hash and a bounded UTF-8 round trip', () => {
  const hash = encodeRecipe(shared)
  assert.match(hash, /^#recipe=[\w-]+$/)
  assert.deepEqual(decodeRecipe(new URL(hash, 'file:///atlas.html').hash), shared)
  const tiny = { ...shared, prompt: '', hooks: {}, weight_edits: [] }
  const exact = { ...tiny, prompt: 'a'.repeat(65536 - Buffer.byteLength(JSON.stringify(tiny))) }
  assert.deepEqual(decodeRecipe(encodeRecipe(exact)), exact)
  assert.throws(() => encodeRecipe({ ...exact, prompt: exact.prompt + 'b' }))
  assert.equal(decodeRecipe(pack(Buffer.from(JSON.stringify(exact) + ' '))), null)
  assert.equal(decodeRecipe(pack(Buffer.alloc(4 * 1024 * 1024, 65))), null)
  assert.equal(decodeRecipe('#recipe=' + 'A'.repeat(32769)), null)
})

test('share decoder rejects malformed structures, addresses, credentials, invalid UTF-8 and random bytes', () => {
  for (const change of [
    { v: 2 },
    { prompt: '  ' },
    { prompt: null },
    { tokens: -1 },
    { tokens: 17 },
    { tokens: 1.5 },
    { loop_passes: 10 },
    { chat_mode: 1 },
    { authToken: 'never' },
    { hooks: null },
    { hooks: [] },
    { hooks: { layers: { 24: { skip: true } } } },
    { hooks: { visits: { '1e1': { msg_scale: 0 } } } },
    { hooks: { passes: { 1: { head_scales: { 24: 2 } } } } },
    { hooks: { visits: { 0: { neuron_edits: { 1: { 0: { __unknown: true } } } } } } },
    { hooks: JSON.parse('{"__proto__":{"polluted":true}}') },
    { weight_edits: {} },
    ...[
      null,
      {},
      { key: 'x', op: 'scale', scale: 2 },
      { op: 'scale', key: 'norm', scale: '3' },
      { op: 'scale', key: 'norm', scale: 1, foo: 2 },
      { op: 'scale_slice', key: 'lm_head', head_idx: 1, scale: 1 },
      { op: 'zero_slice', key: 'norm', row_start: 3 },
      { op: 'set_cells', key: 'norm', cells: [[0, 3]] },
      { op: 'set_cells', key: 'norm', cells: [[0, 4096, 0]] },
      {
        op: 'leace_clamp',
        layer_ids: [0],
        projections: ['q_proj'],
        positive_prompts: [],
        negative_prompts: ['no'],
      },
    ].map(edit => ({ weight_edits: [edit] })),
  ]) {
    const invalid = { ...shared, ...change }
    assert.throws(() => encodeRecipe(invalid))
    assert.equal(decodeRecipe(pack(Buffer.from(JSON.stringify(invalid)))), null)
  }
  assert.equal({}.polluted, undefined)
  const invalidUTF8 = Buffer.from(JSON.stringify(shared))
  invalidUTF8[invalidUTF8.indexOf('π')] = 255
  for (const hash of [
    null,
    '#recipe=',
    pack(invalidUTF8),
    '#recipe=Hello+',
    'bad',
    encodeRecipe(shared) + '=',
  ])
    assert.equal(decodeRecipe(hash), null)
  for (let i = 0; i < 256; i++) {
    const bytes = Buffer.from(Array.from({ length: i }, (_, j) => (i * 41 + j * 131) % 256))
    assert.equal(decodeRecipe('#recipe=' + bytes.toString('base64url')), null)
  }
})

test('chat and prompt restore from a shared link only on explicit application, without model credentials', async () => {
  const s = new Surgery()
  s.sharedRecipe = decodeRecipe(encodeRecipe(shared))
  assert.equal(await s.applySharedRecipe(), undefined)
  assert.equal(s.chatMode, false)
  s.status = { mock: true }
  s.request = async (path, body) => {
    assert.equal(path, 'recipe')
    if (body) return { recipe: body.recipe, active_weight_edits: [] }
    return { ...shared, model_id: 'local', authToken: 'never' }
  }
  let runs = 0
  s.runLive = async () => ++runs
  await s.applySharedRecipe()
  assert.equal(runs, 1)
  assert.equal(s.sharedRecipe, null)
  assert.equal(s.chatMode, true)
  assert.deepEqual(await s.compactRecipe(), shared)
})

test('patch sweep forwards the signal, reports visit progress and aligns physical layers', async () => {
  const s = new Surgery(),
    ctrl = new AbortController()
  s.chatMode = true
  s.loopPasses = 2
  const progress = []
  s.backend = {
    request(path, params, notify, signal) {
      assert.equal(path, 'patch/sweep')
      assert.equal(params.chat_mode, true)
      assert.equal(params.loop_passes, 2)
      assert.equal(signal, ctrl.signal)
      notify(1, 1)
      return { loop_passes: 2, visits: [{ visit: 23, recovery: -0.2 }] }
    },
  }
  const result = await s.patchSweep({ component: 'msg' }, (...p) => progress.push(p), ctrl.signal)
  assert.deepEqual(progress, [[1, 1]])
  const grid = recoveryGrid(result)
  assert.equal(grid.match(/class="patch-row"/g).length, 4)
  assert.match(grid, /Pass 2.*data-patch-visit="23".*L12/)
  ctrl.abort()
  await assert.rejects(s.patchSweep({}, null, ctrl.signal), { name: 'AbortError' })
})
