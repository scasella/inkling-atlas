// Match np.random.default_rng(seed).standard_normal(dtype=float32).
// SeedSequence mixes the integer into four 32-bit words, then expands
// them into the 128-bit initial state and stream selector for PCG64.
function seedSequence(seed) {
  const entropy = [seed >>> 0, Math.floor(seed / 2 ** 32), 0, 0]
  let h = 0x43b0d7e5
  function mix(value, step) {
    value ^= h
    h = Math.imul(h, step)
    value = Math.imul(value, h)
    return (value ^ (value >>> 16)) >>> 0
  }
  const pool = entropy.map(v => mix(v, 0x931e8875))
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++) {
      if (i === j) continue
      const word = (Math.imul(pool[j], 0xca01f9dd) - Math.imul(mix(pool[i], 0x931e8875), 0x4973f715)) >>> 0
      pool[j] = word ^ (word >>> 16)
    }
  h = 0x8b51f9dd
  const words = Array.from({ length: 8 }, (_, i) => BigInt(mix(pool[i % 4], 0x58f38ded)))
  const pair = i => words[i] | (words[i + 1] << 32n)
  return [(pair(0) << 64n) | pair(2), (pair(4) << 64n) | pair(6)]
}

function pcg64Words(seed) {
  const [init, stream] = seedSequence(seed)
  const increment = (stream << 1n) | 1n
  const advance = x => BigInt.asUintN(128, x * 0x2360ed051fc65da44385df649fccf645n + increment)
  let state = advance(init + increment),
    spare = null
  return () => {
    if (spare !== null) {
      const result = spare
      spare = null
      return result
    }
    state = advance(state)
    const mixed = BigInt.asUintN(64, state ^ (state >> 64n))
    const rotate = state >> 122n
    const value = BigInt.asUintN(64, (mixed >> rotate) | (mixed << (64n - rotate)))
    spare = Number(value >> 32n)
    return Number(value & 0xffffffffn)
  }
}

// Build the 256 equal-area normal strips once. The bottom strip extends
// into an exponential tail beyond R. Each unsigned sample has 23 bits.
const R = 3.6541528853610088
function normalStrips() {
  const area = 0.00492867323399,
    span = 2 ** 23
  const width = new Float32Array(256),
    height = new Float32Array(256),
    limit = new Uint32Array(256)
  const density = x => Math.exp(-0.5 * x * x)
  width[0] = area / density(R) / span
  height[0] = 1
  limit[0] = Math.floor((R * density(R) * span) / area)
  let right = R
  for (let i = 255; i > 0; i--) {
    width[i] = right / span
    height[i] = density(right)
    if (i === 1) break
    const left = Math.sqrt(-2 * Math.log(density(right) + area / right))
    limit[i] = Math.floor((span * left) / right)
    right = left
  }
  return { width, height, limit }
}
let strips
export function normalSamples(seed) {
  const next = pcg64Words(seed)
  const uniform = () => (next() >>> 8) * 2 ** -24
  const { width, height, limit } = (strips ??= normalStrips())
  const f = Math.fround
  return () => {
    for (;;) {
      const word = next(),
        i = word & 255,
        magnitude = word >>> 9
      const x = f(magnitude * width[i]) * (word & 256 ? -1 : 1)
      if (magnitude < limit[i]) return x
      if (!i) {
        for (;;) {
          const offset = f(-f(1 / R) * f(Math.log1p(-uniform())))
          const y = -f(Math.log1p(-uniform()))
          if (2 * y > f(offset * offset)) return f(f(R) + offset) * (magnitude & 256 ? -1 : 1)
        }
      }
      const y = f(height[i] + f((height[i - 1] - height[i]) * uniform()))
      if (y < f(Math.exp(f(-0.5 * x * x)))) return x
    }
  }
}
