import { colourBundles, splitExperts } from './team-paths.js'
import { makeNetwork, palette } from '../src/network.js'
import { N, VOCAB, clamp, sparse } from '../src/model.js'
import { prepare } from '../src/unfold.js'

// One time unit per block. Operations have legible display durations,
// independent of GPU timings. Adjacent blocks share a boundary at t = i+1.
export const pitch = 25
export const end = N + 2
export const stages = [0, 0.17, 0.32, 0.41, 0.51, 0.64, 0.74, 0.86, 1].map(t => t * 0.84)
export const stops = [
  0,
  0.5,
  ...Array.from({ length: N }, (_, i) => stages.map(t => i + 1 + t)).flat(),
  N + 1,
  N + 1.5,
  end,
]
export const block = t => clamp(Math.floor(t), 1, N)
export const center = i => (i - 1) * pitch
export const firstX = -10.3
const lastX = center(N) + pitch + firstX
export function location(t) {
  if (t < 1) return firstX - 16 + 16 * t
  if (t > N + 1) return lastX + 16 * (t - N - 1)
  return firstX + (t - 1) * pitch
}
export function operation(t) {
  if (t < 1) return t < 0.5 ? 'Token lookup' : 'Embedding vector'
  if (t >= N + 1) return t < N + 1.5 ? 'Final mix' : 'Vocabulary readout'
  const i = block(t),
    u = t - i
  const names = [
    'Input mix',
    'Projections',
    sparse(i) ? 'Attention' : 'Local SWA',
    'Output projection',
    'Expert input',
    'Router',
    'Gate & up',
    'Down projection',
    'Merge',
  ]
  return names[stages.findLastIndex(s => s <= u + 1e-6)]
}

function sheet(id, x, t, color) {
  return { id, src: id, x, y: 0, z: 0, t, h: 5, d: 3, w: 0.15, rows: 48, cols: 48, color, opacity: 1 }
}
function point(id, x, t, color) {
  return { id, x, y: 0, z: 0, t, color, w: 0, h: 0, d: 0 }
}
function connect(graph, source, target, count, lookup = false) {
  const dx = target.x - source.x
  for (let i = 0; i < count; i++) {
    const single = lookup && i === 0
    const y = ((i * 0.618034) % 1) - 0.5,
      z = ((i * 0.414214) % 1) - 0.5
    const a = [source.x, source.h * y, source.d * z]
    const d = [target.x, target.h * (i % 3 ? y : -y), target.d * (i % 3 ? z : -z)]
    const b = [a[0] + dx * 0.4, a[1], a[2]],
      c = [d[0] - dx * 0.4, d[1], d[2]]
    graph.cables.push({
      source,
      target,
      a,
      b,
      c,
      d,
      from: source.color,
      to: target.color,
      alpha: single ? 1.25 : lookup ? 0.05 : 0.18,
      speed: 1,
      phase: i / count,
      t0: !lookup || single ? source.t : -10,
      t1: !lookup || single ? target.t : -9,
      spark: lookup ? single : i % 3 === 0,
      lookup: single,
    })
  }
}

// All visits are fully unfolded in the same world. Only the blocks
// intersecting the camera need geometry and textures on the GPU.
export function makeBlock(i, lanes = []) {
  let graph
  if (i === 0 || i === N + 1) {
    const input = i === 0,
      color = input ? palette.mint : palette.gold
    const x = input ? firstX - 8 : lastX + 8
    const table = sheet(input ? 'embed' : 'output', x, i + 0.5, color)
    const token = point(input ? 'token' : 'next', x + (input ? -8 : 8), input ? 0 : end, color)
    graph = { mode: 'flight', plates: [table], nodes: [table, token], cables: [], dots: [] }
    for (const [radius, intensity] of [
      [50, 0.4],
      [18, 0.7],
      [8, 1.5],
    ])
      graph.dots.push({ owner: token, p: [token.x, 0, 0], color, radius, intensity })
    if (input) {
      connect(graph, token, table, 96, true)
      connect(graph, table, sheet('mix', firstX, 1, palette.mint), 160)
    } else {
      connect(graph, sheet('final', lastX, i, palette.gold), table, 160)
      connect(graph, table, token, 96, true)
    }
  } else {
    graph = makeNetwork('layer', i)
    const shift = center(i)
    for (const p of graph.nodes) {
      p.x += shift
      p.t = i + p.t * 0.84
      if (p.id === 'mix') {
        p.rows = 48
        p.cols = 48
      }
    }
    for (const w of graph.cables) {
      for (const v of [w.a, w.b, w.c, w.d]) v[0] += shift
      w.t0 = w.source.t
      w.t1 = w.target.t
      if (w.target.expert != null || w.source.expert != null) w.spark = true
    }
    // Beads share the cable endpoint arrays, already translated above.
    // Bind their displayed position separately when a route moves its origin.
    const merge = graph.plates.find(p => p.id === 'collect')
    connect(
      graph,
      merge,
      sheet('mix', shift + pitch + firstX, i + 1, i === N ? palette.gold : palette.mint),
      90,
    )
  }
  if (lanes.length) {
    colourBundles(graph, lanes)
    if (i > 0 && i <= N) splitExperts(graph, lanes, center(i))
  }
  graph.visible = true
  graph.index = i
  return prepare(graph)
}

export function bindRoutes(graph, pass, team = [], gain = 1) {
  for (const w of graph.cables) {
    w.pose.gain = gain
    const agent = team[w.slot] ?? pass
    if (w.lookup) {
      const input = graph.index === 0
      const id = input ? agent.id : agent.choices[0][0]
      const row = 5 * (0.5 - (id + 0.5) / VOCAB)
      if (input) w.pose.c[1] = w.pose.d[1] = row
      else w.pose.a[1] = w.pose.b[1] = row
      w.pose.gain = id < 0 ? 0 : 1
    }
    if (w.source.id === 'router' && w.target.expert != null) {
      const info = agent.layers[graph.index - 1]
      const id = info.ids[w.target.expert]
      // Use the current router texture dimensions, ordered from the bottom left.
      const { rows, cols } = w.source
      w.pose.a[1] = w.pose.b[1] = w.source.h * ((Math.floor(id / cols) + 0.5) / rows - 0.5)
      w.pose.a[2] = w.pose.b[2] = w.source.d * (0.5 - ((id % cols) + 0.5) / cols)
      w.pose.gain = gain * (0.65 + info.scores[w.target.expert] * 3)
    }
    if (w.lookup) w.pose.a[2] = w.pose.b[2] = w.pose.c[2] = w.pose.d[2] = 0
    if (w.source.id === 'embed') {
      w.pose.a[2] = w.pose.b[2] = 0
      w.pose.a[1] = w.pose.b[1] = 5 * (0.5 - (agent.id + 0.5) / VOCAB)
    }
  }
  for (const p of graph.plates)
    if (p.slot != null) p.score = team[p.slot].layers[graph.index - 1].scores[p.expert]
  const endpoints = new Map()
  for (const w of graph.cables) {
    endpoints.set(w.a, w.pose.a)
    endpoints.set(w.d, w.pose.d)
  }
  for (const dot of graph.dots) {
    dot.pose.p = endpoints.get(dot.p) ?? dot.p
    dot.pose.gain = gain * gain
    if (dot.slot != null && graph.index === N + 1) dot.pose.gain = team[dot.slot].choices[0][0] < 0 ? 0 : 1
  }
  graph.revision++
}
