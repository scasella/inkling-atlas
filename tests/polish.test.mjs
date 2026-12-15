import assert from 'node:assert/strict'
import test from 'node:test'
import { diffColor, normalizeDiff } from '../src/divergence.js'
import { comparisonRows, divergenceStrip } from '../src/charts.js'
import { matrixPanel, weightScope, sliceSpec } from '../src/matrices.js'
import { visitCount } from '../src/model.js'
import { editRack } from '../src/controls.js'
import { surgery } from '../src/surgery.js'

test('logarithmic divergence preserves color anchors and saturates at 35%', () => {
  const values = [0, 0.005, 0.02, 0.08, 0.2, 0.35]
  assert.deepEqual(values.map(diffColor), ['#172936', '#20557a', '#397fd0', '#8b7cf6', '#ed8ec9', '#ffd4dc'])
  assert.equal(diffColor(1.5), diffColor(0.35))
  assert.equal(normalizeDiff(-1), 0)
  assert.ok(Math.abs(normalizeDiff(0.005) - Math.log(2) / Math.log(71)) < 1e-12)
})

test('divergence follows visits, separates phases and distinguishes edits from downstream changes', () => {
  for (const loop_passes of [1, 3, 9]) {
    const n = visitCount({ loop_passes })
    const pass = {
      loop_passes,
      visit_meta: Array.from({ length: n }, (_, i) => ({
        divergence: i === 11 ? 0.2 : i === n - 1 ? 0.02 : 0,
      })),
    }
    const strip = divergenceStrip(pass, new Set([12]))
    assert.equal(strip.match(/data-visit=/g).length, n)
    assert.equal(strip.match(/class="diff-group"/g).length, 3)
    assert.match(strip, /data-visit="12" class="incision"/)
    assert.equal(strip.match(/class="incision"/g).length, 1)
    assert.match(strip, /Peak Δh <b>20.0%/)
    assert.match(strip, /Final Δh <b>2.0%/)
  }
})
test('row and head scope match Q rows, O columns and clipped windows', () => {
  const q = { key: 'layers.11.self_attn.q_proj' },
    o = { key: 'layers.11.self_attn.o_proj' }
  const d = { matrix_shape: [3072, 2304], rows: 5, cols: 4 }
  const scope = mode => weightScope(q, d, mode, 7, 6, 1, 3)
  assert.equal(scope('matrix').count, 7077888)
  assert.equal(scope('row').count, 2304)
  assert.equal(scope('window').count, 20)
  assert.equal(scope('cell').count, 1)
  assert.equal(scope('head').count, 294912)
  assert.equal(scope('head').range, 'Head 01 · rows 0–127')
  assert.equal(scope('head').impact, 'affects all 3 visits of L12')
  assert.equal(
    weightScope(o, { ...d, matrix_shape: [2304, 3072] }, 'head', 0, 0, 24, 1).range,
    'Head 24 · cols 2944–3071',
  )
  assert.deepEqual(sliceSpec(q, 'cell', 7, 6, d, 0, true), {
    ...q,
    op: 'zero_slice',
    row_start: 7,
    row_end: 8,
    col_start: 6,
    col_end: 7,
  })
})
test('chips retain multiplier and scope, shifts use percentage points', () => {
  try {
    surgery.setVisitHook('passes', 2, { msg_scale: 0 })
    surgery.setVisitHook('visits', 23, { attn_scale: 1.25 })
    const chips = editRack()
    assert.match(chips, /P2 · msg ×0/)
    assert.match(chips, /V24 · attn ×1.25/)
    assert.match(
      comparisonRows({ choices: [[1, 'word', 0.3]], baseline_choices: [[1, 'word', 0.293]] }),
      /\+0.7 pp/,
    )
  } finally {
    surgery.restore({ hooks: {}, active_weight_edits: [], loop_passes: 3 })
  }
})

test('neuron chips identify the expert and intervention or summarize the local group', () => {
  try {
    surgery.setNeuronEdit('visits', 23, 95, 412, { scale: 0 })
    assert.match(editRack(), /V24 · E95 N412 ×0/)
    surgery.setNeuronEdit('visits', 23, 95, 412, { clamp: 2.5, bias: 5 })
    assert.match(editRack(), /V24 · E95 N412 =2.5/)
    surgery.setNeuronEdit('visits', 23, 95, 17, { bias: -1 })
    surgery.setNeuronEdit('visits', 23, 127, 412, { scale: 1 })
    assert.match(editRack(), /V24 · 3 neurons/)
  } finally {
    surgery.restore({ hooks: {}, active_weight_edits: [], loop_passes: 3 })
  }
})

test('column slices and preview cover all output weights in one expert, including edge neurons', () => {
  const target = { key: 'layers.11.mlp.switch_mlp.down_proj', expert_id: 95 }
  const d = { matrix_shape: [2304, 1152], rows: 16, cols: 16 }
  const scope = weightScope(target, d, 'col', 23, 412, 1, 3)
  assert.equal(scope.count, 2304)
  assert.equal(scope.name, 'col 412')
  assert.match(scope.impact, /Neuron #412 output vector · affects all 3 visits of L12/)
  assert.deepEqual(sliceSpec(target, 'col', 23, 412, d, 0.5, false), {
    ...target,
    op: 'scale_slice',
    col_start: 412,
    col_end: 413,
    scale: 0.5,
  })
  assert.deepEqual(sliceSpec(target, 'col', 0, 1151, d, 0, true), {
    ...target,
    op: 'zero_slice',
    col_start: 1151,
    col_end: 1152,
  })
  for (const projection of ['gate', 'up']) {
    const row = weightScope(
      { ...target, key: target.key.replace('down', projection) },
      { matrix_shape: [1152, 2304] },
      'row',
      17,
      0,
      1,
      3,
    )
    assert.equal(row.count, 2304)
    assert.match(row.impact, /Neuron #17 input row/)
  }
})

test('neuron deep links keep a full window centered or bounded by the last row or column', () => {
  const keys = ['gate', 'down'].map(name => 'layers.11.mlp.switch_mlp.' + name + '_proj')
  surgery.status = { mock: true, editable_tensors: keys.map(key => ({ key })) }
  try {
    for (const index of [0, 412, 1151]) {
      for (const [i, region] of ['row', 'col'].entries()) {
        const opt = { phys: 11, key: keys[i], expert: 95, region, [region]: index }
        const { body } = matrixPanel({ pass: { choices: [[0, 'test', 1]] } }, opt)
        assert.match(body, /value="95" selected/)
        assert.equal(opt.row + Math.floor(opt.cell / 16), region === 'row' ? index : 0)
        assert.equal(opt.col + (opt.cell % 16), region === 'col' ? index : 0)
        assert.ok(opt[region] >= 0 && opt[region] <= 1152 - 16)
        if (index === 412) assert.equal(opt[region], 404)
      }
    }
  } finally {
    surgery.status = null
  }
})
