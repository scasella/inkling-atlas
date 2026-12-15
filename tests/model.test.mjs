import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  examples,
  readPass,
  model,
  visitInfo,
  visitCount,
  stagesCount,
  finalStage,
  stats,
  count,
  decodeHalf,
  unpack,
  position,
  advance,
  A,
  M,
  STAGES,
  FINAL,
  maxTick,
  sparse,
  vectorFor,
  N,
  D,
  K,
  E,
  sum,
  expertSamples,
  matrixCrop,
  shapes,
  bytes,
} from '../src/model.js'
import { temperatureChoices } from '../src/probes.js'
import { tensorBits } from '../src/matrices.js'
import { flowSections } from '../src/flow.js'
import { measureRow } from '../src/math.js'
import { makeNetwork } from '../src/network.js'

const raw = key => readFileSync(new URL('../data/' + key + '.bin', import.meta.url))
const near = (n, target, epsilon) =>
  assert.ok(Math.abs(n - target) <= epsilon, `${n} ≉ ${target} ±${epsilon}`)
test('Inkling checkpoint and the reused parameters reconcile', () => {
  assert.deepEqual([model.num_hidden_layers, D, K, E], [24, 2304, 8, 128])
  assert.equal(stats.expert, 3 * 2304 * 1152)
  assert.equal(stats.routedUsed / stats.routed, 1 / 16)
  assert.equal(count(), 26070385152)
  assert.equal(stats.core, count())
  assert.equal(stats.recurrence, 28422144)
  assert.equal(stats.total, 26706539152)
  assert.equal(stats.activeForLoops(), 5349732864)
  assert.equal(stats.vision, 318256128)
  assert.equal(bytes(2 ** 20), '1.05 MB')
})
test('all loop depths have a consistent topology, attention schedule and coda', () => {
  for (let loop_passes = 1; loop_passes <= 9; loop_passes++) {
    const ex = { loop_passes, steps: [{}, {}] },
      n = 12 + 12 * loop_passes
    assert.equal(visitCount(ex), n)
    assert.equal(stagesCount(ex), 2 * n + 2)
    const model = makeNetwork('model', 1, { loopPasses: loop_passes })
    assert.equal(model.plates.filter(p => p.layer).length, n)
    assert.equal(model.cables.filter(c => c.loopArc).length, (loop_passes - 1) * 2)
    for (let i = 1; i <= n; i++) {
      const v = visitInfo(i, ex)
      assert.equal(v.isGlobal, i % 6 === 0)
      assert.equal(v.hasMessages, i > 18 && i <= n - 6)
      assert.equal(v.phys, i <= 6 ? i - 1 : i > n - 6 ? 23 - (n - i) : 6 + ((i - 7) % 12))
      assert.equal(position(A(i), ex).layer, i)
    }
    assert.equal(visitInfo(n, ex).passIdx, loop_passes + 1)
    assert.equal(advance(finalStage(ex), ex, 'layer', 1), stagesCount(ex))
  }
})
test('IEEE half values preserve signs, subnormals and exceptional numbers', () => {
  const data = new Uint16Array([0, 0x8000, 1, 0x3c00, 0xc000, 0x7bff, 0x7c00, 0xfc00, 0x7e00])
  const actual = decodeHalf(new Uint8Array(data.buffer))
  assert.deepEqual([...actual], [0, -0, 2 ** -24, 1, -2, 65504, Infinity, -Infinity, NaN])
})

for (const [key, ex] of Object.entries(examples)) {
  test(key + ' · every token, expert mix, attention head and retained projection row', () => {
    const bin = decodeHalf(raw(key)),
      crops = decodeHalf(raw('crops'))
    assert.ok(bin.every(Number.isFinite))
    assert.equal(
      ex.steps
        .slice(0, ex.count)
        .map(t => t.text)
        .join(''),
      ex.prompt,
    )
    for (let i = 0; i < ex.steps.length; i++) {
      const pass = readPass(key, i, bin)
      if (i >= ex.count) assert.equal(pass.id, ex.steps[i - 1].choices[0][0])
      assert.equal(pass.layers.length, N)
      assert.equal(pass.pass_lens.length, 5)
      assert.deepEqual(
        pass.pass_lens.map(a => a.visit),
        [5, 17, 29, 41, 47],
      )
      assert.equal(vectorFor(pass, FINAL), pass.output)
      assert.equal(vectorFor(pass, 0), pass.embed)
      for (let t = 0; t < 4; t++) {
        const choices = temperatureChoices(pass, t)
        assert.ok(sum(choices.map(c => c[2])) < 1.000001)
        if (t === 1) choices.forEach((c, j) => near(c[2], pass.choices[j][2], 1e-6))
      }
      const out = measureRow(pass, N, 'output', crops)
      near(30 * Math.tanh(out.total / 30), pass.choices[0][3], 0.005)
      for (let v = 1; v <= N; v++) {
        const l = pass.layers[v - 1]
        assert.equal(vectorFor(pass, A(v)), l.attention)
        assert.equal(vectorFor(pass, M(v)), l.moe)
        assert.equal(l.router.length, E)
        assert.equal(new Set(l.ids).size, K)
        assert.ok(l.ids.every(id => id >= 0 && id < E))
        near(sum(l.scores), 1, 0.002)
        assert.equal(l.sinks.length, 24)
        for (let h = 0; h < 24; h++)
          near(sum(l.attn_weights.slice(h * (i + 1), (h + 1) * (i + 1))) + l.sinks[h], 1, 0.002)
        assert.equal(expertSamples(l, 7).down.length, 8)
        assert.equal(l.meta.global, sparse(v))
        assert.equal(!!l.meta.msg_bank_weights, visitInfo(v, ex).hasMessages)
        for (const pair of l.meta.msg_bank_weights ?? []) near(sum(pair), 1, 1e-5)
        const router = measureRow(pass, v, 'router', crops)
        near(1 / (1 + Math.exp(-router.total)), l.router[0], 0.001)
        const query = measureRow(pass, v, 'query', crops)
        for (const row of [router, query]) {
          assert.equal(row.terms.length, D)
          assert.equal(row.sums.at(-1), row.total)
          near(row.positive + row.negative, row.total, 1e-7)
        }
      }
    }
  })
}
test('matrix flow covers every physical tensor and offline crop', () => {
  const data = decodeHalf(raw('crops'))
  const all = new Set()
  for (let v = 1; v <= N; v++) {
    const keys = flowSections(v, examples.fox).flatMap(s => s[2])
    assert.equal(keys.length, new Set(keys).size)
    for (const k of keys) {
      all.add(k)
      const c = matrixCrop(k, visitInfo(v), data)
      assert.equal(c.values.length, c.rows * c.cols)
      assert.ok(c.rows <= 16 && c.cols <= 16 && c.values.every(Number.isFinite))
    }
  }
  assert.deepEqual(all, new Set(Object.keys(shapes)))
  assert.deepEqual(new Set(Array.from(all, tensorBits)), new Set([2, 3, 4, 6, undefined]))
})
test('forward/back stepping visits all 98 operations and wraps across tokens', () => {
  const ex = examples.fox
  assert.equal(STAGES, 98)
  assert.equal(advance(0, ex, 'token', -1), 0)
  assert.equal(advance(maxTick(ex), ex, 'operation', 1), maxTick(ex))
  for (let i = 0; i < ex.steps.length; i++) {
    const start = i * STAGES
    assert.equal(position(start, ex).kind, 'embed')
    for (let l = 1; l <= N; l++) {
      assert.equal(position(start + A(l), ex).layer, l)
      assert.equal(position(start + A(l), ex).kind, 'attention')
      assert.equal(position(start + M(l), ex).kind, 'moe')
      assert.equal(advance(start + A(l), ex, 'operation', 1), start + M(l))
      assert.equal(advance(start + M(l), ex, 'layer', 1), start + A(l + 1))
      assert.equal(advance(start + A(l), ex, 'layer', -1), start + (l === 1 ? 0 : A(l - 1)))
    }
    assert.equal(position(start + FINAL, ex).kind, 'output')
    if (i < ex.steps.length - 1) {
      assert.equal(advance(start, ex, 'token', 1), start + STAGES)
      assert.equal(advance(start + FINAL, ex, 'layer', 1), start + STAGES)
      assert.equal(advance(start + STAGES, ex, 'layer', -1), start + FINAL)
    }
  }
})
test('word steps combine subwords and punctuation and respect prompt boundaries', () => {
  const ex = examples.fox
  assert.equal(advance(4 * STAGES, ex, 'word', 1), 6 * STAGES)
  assert.equal(advance(6 * STAGES, ex, 'word', -1), 4 * STAGES)
  assert.equal(advance(6 * STAGES, ex, 'word', 1), 7 * STAGES)
  assert.equal(advance(0, ex, 'word', -1), 0)
  assert.equal(advance(10 * STAGES, ex, 'word', 1), maxTick(ex))
})
test('the overview is connected and has 48 distinct visits', () => {
  const model = makeNetwork('model')
  assert.equal(model.plates.filter(p => p.layer).length, N)
  assert.equal(model.plates.filter(p => p.isGlobal).length, 8)
  assert.ok(model.plates.every(p => p.rows * p.cols === D))
  for (const mode of [model, makeNetwork('layer', 1), makeNetwork('layer', 2), makeNetwork('layer', 4)]) {
    for (const c of mode.cables)
      assert.ok([...c.a, ...c.b, ...c.c, ...c.d, c.alpha, c.t0, c.t1].every(Number.isFinite))
    if (mode !== model) {
      assert.equal(mode.plates.filter(p => p.expert != null).length, 24)
      assert.ok(mode.plates.find(p => p.id === 'router'))
    }
  }
})
test('all embedded data round-trips with no network dependency', () => {
  const html = readFileSync('index.html', 'utf8')
  assert.doesNotMatch(html, /<script[^>]+src=|<link[^>]+rel="stylesheet"/i)
  for (const id of ['crops', ...Object.keys(examples)]) {
    const start = 'id="bin-' + id + '">'
    const idx = html.indexOf(start) + start.length
    const bytes = Buffer.from(html.slice(idx, html.indexOf('</script>', idx)), 'base64')
    assert.deepEqual(unpack(bytes), decodeHalf(raw(id)))
  }
})
