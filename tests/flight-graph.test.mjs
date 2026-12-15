import { N, E, K } from '../src/model.js'
import test from 'node:test'
import assert from 'node:assert/strict'
import { bindRoutes, makeBlock, center, stops, end, location } from '../showcase/flight-graph.js'
const pass = {
  id: 37550,
  choices: [[33075]],
  layers: Array.from({ length: N }, (_, l) => ({
    ids: Array.from({ length: K }, (_, j) => (j * 31 + l) % E),
    scores: Array(8).fill(0.125),
  })),
}

test('only the selected row lights up at lookup and readout', () => {
  for (const index of [0, N + 1]) {
    const graph = makeBlock(index)
    bindRoutes(graph, pass)
    const active = graph.cables.filter(w => w.t0 === index + (index === 0 ? 0 : 0.5))
    assert.equal(active.length, 1)
    assert.ok(active[0].spark)
    if (!index) {
      for (const w of graph.cables.filter(w => w.source.id === 'embed'))
        assert.deepEqual(w.pose.a, active[0].pose.d)
    }
  }
  assert.equal(stops.at(-1), end)
  for (let i = 1; i < stops.length; i++) assert.ok(location(stops[i]) > location(stops[i - 1]))
})

test('all expanded blocks keep local connections and use the eight recorded router cells', () => {
  for (let i = 1; i <= N; i++) {
    const graph = makeBlock(i)
    bindRoutes(graph, pass)
    const ids = new Set()
    for (const wire of graph.cables) {
      assert.ok(wire.t0 < wire.t1)
      for (const p of [wire.pose.a, wire.pose.b, wire.pose.c, wire.pose.d])
        assert.ok(Math.abs(p[0] - center(i)) < 15)
      if (wire.source.id === 'router') {
        const [, y, z] = wire.pose.a
        ids.add(
          Math.floor((y / wire.source.h + 0.5) * wire.source.rows) * wire.source.cols +
            Math.floor((0.5 - z / wire.source.d) * wire.source.cols),
        )
      }
      if (wire.t1 === i + 1) assert.ok(Math.abs(wire.d[0] - location(i + 1)) < 1e-9)
    }
    assert.deepEqual(ids, new Set(pass.layers[i - 1].ids))
    assert.equal(graph.plates.filter(p => p.expert != null).length, K * 3)
  }
})
