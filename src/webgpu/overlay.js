import { normalSamples } from './noise.js'
// All matrix coordinates in this module are in the unrotated, logical weight space.
import { f16BitsToF32 } from './safetensors_opfs.js'

export const bitsFor = { vq5: 5, vq6: 6, vq8: 8, sc3: 3, sc4: 4 }
export function rowBytes(mode, K, blockSize = K % 128 ? 64 : 128) {
  const items = mode.startsWith('vq') ? blockSize / 4 : blockSize
  if (!bitsFor[mode] || K % blockSize || ![64, 128].includes(blockSize)) throw Error('Invalid GT-VQ4D layout')
  return (K / blockSize) * Math.ceil((items * bitsFor[mode]) / 32) * 4
}

export function applyRInvCPU(vec, signs, blockSize = signs.length, out = new Float32Array(vec.length)) {
  if (![64, 128].includes(blockSize) || vec.length % blockSize) throw Error('Invalid rotor width')
  out.set(vec)
  const inv = 0.5 / Math.sqrt(blockSize / 4)
  for (let base = 0; base < out.length; base += blockSize) {
    // H is symmetric. A butterfly operates on pairs of four-component vectors.
    for (let stride = 4; stride < blockSize; stride *= 2) {
      for (let a = base; a < base + blockSize; a += 2 * stride) {
        for (let j = a; j < a + stride; j++) {
          const x = out[j],
            y = out[j + stride]
          out[j] = x + y
          out[j + stride] = x - y
        }
      }
    }
    for (let i = 0; i < blockSize; i += 4) {
      const j = base + i,
        a = out[j],
        b = out[j + 1],
        c = out[j + 2],
        d = out[j + 3]
      out[j] = (a + b + c + d) * inv * signs[i]
      out[j + 1] = (-a + b + c - d) * inv * signs[i + 1]
      out[j + 2] = (-a - b + c + d) * inv * signs[i + 2]
      out[j + 3] = (-a + b - c + d) * inv * signs[i + 3]
    }
  }
  return out
}

const bytes = a =>
  ArrayBuffer.isView(a) ? new Uint8Array(a.buffer, a.byteOffset, a.byteLength) : new Uint8Array(a)

// Row ranges are half open. VQ indexes are little-endian, padded to whole
// words per block (not per row). 64-wide vq5 has a partial final word.
export function decodeQuantRows(
  { mode, K, N, weight, scales_u8, row_scale, codebooks, signs, blockSize = K % 128 ? 64 : 128 },
  rowStart = 0,
  rowEnd = N,
  colStart = 0,
  colEnd = K,
) {
  const stride = rowBytes(mode, K, blockSize),
    nBlk = K / blockSize,
    blockBytes = stride / nBlk
  const w = bytes(weight),
    scales = bytes(scales_u8),
    rs = bytes(row_scale)
  const bits = bitsFor[mode],
    mask = (1 << bits) - 1,
    components = mode.startsWith('vq') ? 4 : 1
  const cb = codebooks[mode] ?? codebooks[mode.replace('vq', 'c')]
  if (
    !cb ||
    cb.length !== (mask + 1) * components ||
    signs.length !== blockSize ||
    w.length < stride * rowEnd ||
    scales.length < rowEnd * nBlk ||
    rs.length < rowEnd * 2 ||
    rowStart < 0 ||
    rowEnd > N ||
    rowStart > rowEnd ||
    colStart < 0 ||
    colEnd > K ||
    colStart > colEnd
  )
    throw Error('Invalid packed matrix or row window')
  const width = colEnd - colStart
  const out = new Float32Array((rowEnd - rowStart) * width)
  const block = new Float32Array(blockSize)
  for (let r = rowStart; r < rowEnd; r++) {
    const scale = f16BitsToF32(rs[2 * r] | (rs[2 * r + 1] << 8)) / 255
    for (let b = Math.floor(colStart / blockSize); b * blockSize < colEnd; b++) {
      const off = r * stride + b * blockBytes
      const s = scale * scales[r * nBlk + b]
      for (let i = 0, bit = 0; i < blockSize; i += components, bit += bits) {
        const k = off + (bit >> 3)
        const id = ((w[k] | (w[k + 1] << 8)) >>> (bit & 7)) & mask
        for (let j = 0; j < components; j++) block[i + j] = s * cb[id * components + j]
      }
      applyRInvCPU(block, signs, blockSize, block)
      const start = Math.max(0, colStart - b * blockSize),
        end = Math.min(blockSize, colEnd - b * blockSize)
      out.set(
        start === 0 && end === blockSize ? block : block.subarray(start, end),
        (r - rowStart) * width + b * blockSize + start - colStart,
      )
    }
  }
  return out
}

export function dot(a, b, offset = 0) {
  let sum = 0
  for (let j = 0; j < b.length; j++) sum += a[offset + j] * b[j]
  return sum
}

function solveSPD(gram, b) {
  const y = b.slice()
  for (let i = 0; i < y.length; i++) {
    for (let j = 0; j <= i; j++) {
      let v = gram[i][j]
      for (let k = 0; k < j; k++) v -= gram[i][k] * gram[j][k]
      if (i === j && !(v > 0)) throw Error('Calibration metric is not positive definite')
      gram[i][j] = i === j ? Math.sqrt(v) : v / gram[j][j]
    }
    for (let k = 0; k < i; k++) y[i] -= gram[i][k] * y[k]
    y[i] /= gram[i][i]
  }
  for (let i = y.length - 1; i >= 0; i--) {
    for (let k = i + 1; k < y.length; k++) y[i] -= gram[k][i] * y[k]
    y[i] /= gram[i][i]
  }
  return y
}

// For one binary contrast U and V have at most one column. Store that
// column as a flat Float64Array. No full D-by-D projector is materialized.
export function computeHgtLeaceProjector(pos, neg, ridge_frac = 1e-3, max_rank = 4) {
  const d = pos[0]?.length,
    n = pos.length + neg.length
  if (
    !d ||
    !neg.length ||
    !Number.isFinite(ridge_frac) ||
    ridge_frac < 0 ||
    (max_rank != null && (!Number.isInteger(max_rank) || max_rank < 1))
  )
    throw Error('Invalid calibration inputs, ridge or rank')
  const mean = new Float64Array(d)
  const X = [...pos, ...neg].map(row => {
    if (row.length !== d || !row.every(Number.isFinite))
      throw Error('Expected finite activation matrices of equal width')
    for (let j = 0; j < d; j++) mean[j] += row[j] / n
    return Float64Array.from(row)
  })
  const c = Float64Array.from(X, (_, i) =>
    i < pos.length ? Math.sqrt(neg.length / pos.length) : -Math.sqrt(pos.length / neg.length),
  )
  const sigma = new Float64Array(d)
  let sq = 0
  X.forEach((row, i) => {
    for (let j = 0; j < d; j++) {
      row[j] -= mean[j]
      sq += row[j] * row[j]
      sigma[j] += (row[j] * c[i]) / n
    }
  })
  const ridge_added = Math.max(1e-9, ridge_frac * Math.max(1e-8, sq / (n * d)))
  const dual = d > 2 * n
  const basis = dual ? X : Array.from({ length: d }, (_, j) => Float64Array.from(X, row => row[j]))
  const gram = basis.map((a, i) =>
    Float64Array.from(basis.slice(0, i + 1), (b, j) => dot(a, b) / n + (i === j ? ridge_added : 0)),
  )
  const solved = solveSPD(gram, dual ? c : sigma)
  let v = solved
  if (dual) {
    v = new Float64Array(d)
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) v[j] += (X[i][j] * solved[i]) / n
  }
  const length = Math.sqrt(Math.max(0, dot(sigma, v)))
  const rank = Number(length > 1e-12)
  const U = rank ? sigma.map(t => t / length) : new Float64Array()
  const V = rank ? v.map(t => t / length) : new Float64Array()
  const erasedCov = new Float64Array(d)
  X.forEach((row, i) => {
    const projection = dot(row, V)
    for (let j = 0; j < d; j++) erasedCov[j] += ((row[j] - (rank ? projection * U[j] : 0)) * c[i]) / n
  })
  const max_cov_residual = erasedCov.reduce((m, a) => Math.max(m, Math.abs(a)), 0)
  return {
    U,
    V,
    U_left: U,
    V_right: V,
    rank,
    ridge_added,
    max_cov_residual,
    idempotence_err: Math.abs(dot(U, V) - rank),
  }
}

export function finite(x) {
  if (!Number.isFinite(x) || !Number.isFinite(Math.fround(x))) throw Error('Expected a finite number')
  return x
}
export function integer(x, min, max, label = 'index') {
  if (!Number.isInteger(x) || x < min || x > max)
    throw Error('Invalid ' + label + ' (expected ' + min + '–' + max + ')')
  return x
}
function bounds(spec, N, K, headDim) {
  let r = 0,
    end = N,
    c = 0,
    last = K
  if (spec.head_idx != null) {
    const q = spec.key.endsWith('self_attn.q_proj')
    if (!q && !spec.key.endsWith('self_attn.o_proj')) throw Error('Select a Q or O projection')
    const start = integer(spec.head_idx, 0, (q ? N : K) / headDim - 1, 'head') * headDim
    if (q) {
      r = start
      end = r + headDim
    } else {
      c = start
      last = c + headDim
    }
  } else if (spec.op !== 'scale') {
    r = integer(spec.row_start ?? 0, 0, N - 1, 'row')
    end = integer(spec.row_end ?? N, r + 1, N, 'row end')
    c = integer(spec.col_start ?? 0, 0, K - 1, 'column')
    last = integer(spec.col_end ?? K, c + 1, K, 'column end')
  }
  return { r, c, rows: end - r, cols: last - c }
}

// An ordered list of left row scales, window deltas and factored rank-one
// updates. Compile each operation against the *current* matrix, never requantize.
export class WeightOverlay {
  constructor(N, K, headDim = 128) {
    this.N = N
    this.K = K
    this.headDim = headDim
    this.ops = []
  }
  async append(spec, readBase, projector) {
    const { N, K } = this
    const read = async (r, end) => this.applyRows(await readBase(r, end), r)
    if (spec.op === 'leace_clamp') {
      const { U, V, rank } = projector
      const alpha = finite(spec.alpha ?? 1)
      if (!rank) return
      const x = await read(0, N)
      const A = Float32Array.from({ length: N }, (_, i) => finite(-alpha * dot(x, U, i * K)))
      this.ops.push({ kind: 'rank', r: 0, rows: N, c: 0, cols: K, A, B: Float32Array.from(V) })
    } else if (spec.op === 'set_cells') {
      if (!Array.isArray(spec.cells) || !spec.cells.length) throw Error('Expected [row, column, value] cells')
      for (const [r, c, value] of spec.cells) {
        integer(r, 0, N - 1, 'row')
        integer(c, 0, K - 1, 'column')
        const before = await read(r, r + 1)
        const delta = Float32Array.of(finite(finite(value) - before[c]))
        this.ops.push({ kind: 'delta', r, c, rows: 1, cols: 1, delta, value: Math.fround(value) })
      }
    } else if (['scale', 'scale_slice', 'zero_slice', 'add_noise'].includes(spec.op)) {
      const random =
        spec.op === 'add_noise'
          ? normalSamples(integer(spec.seed ?? 0, 0, Number.MAX_SAFE_INTEGER, 'seed'))
          : null
      if (random && finite(spec.std) < 0) throw Error('Negative noise deviation')
      const scale = random ? 1 : spec.op === 'zero_slice' ? 0 : finite(spec.scale)
      const window = bounds(random ? { op: 'scale' } : spec, N, K, this.headDim)
      if (!random && window.cols === K) {
        this.ops.push({ ...window, kind: 'scale', scale })
        return
      }
      const { c, cols } = window
      const batch = Math.max(1, Math.floor((random ? 1048576 : 4194304) / K))
      for (let r = window.r; r < window.r + window.rows; r += batch) {
        if (r > window.r) await new Promise(resolve => setTimeout(resolve, 0))
        const rows = Math.min(batch, window.r + window.rows - r)
        const before = await read(r, r + rows)
        const delta = new Float32Array(rows * cols)
        for (let i = 0; i < rows; i++)
          for (let j = 0; j < cols; j++) {
            const old = before[i * K + c + j]
            const after = Math.fround(
              random ? old + Math.fround(random() * Math.fround(spec.std)) : old * scale,
            )
            delta[i * cols + j] = finite(after - old)
          }
        this.ops.push({ kind: 'delta', r, rows, c, cols, delta, scale: random ? undefined : scale })
      }
    } else throw Error('Unknown weight operation')
  }
  applyRows(data, start = 0) {
    const end = start + data.length / this.K
    for (const op of this.ops) {
      for (let r = Math.max(op.r, start); r < Math.min(end, op.r + op.rows); r++) {
        const off = (r - start) * this.K + op.c
        for (let j = 0; j < op.cols; j++) {
          if (op.kind === 'rank') data[off + j] += op.A[r] * op.B[j]
          else if (op.value != null) data[off + j] = op.value
          else if (op.scale != null) data[off + j] *= op.scale
          else data[off + j] += op.delta[(r - op.r) * op.cols + j]
        }
      }
    }
    return data
  }
  applyOutput(y, x) {
    for (const op of this.ops) {
      const b = op.kind === 'rank' ? dot(x, op.B) : 0
      for (let i = 0; i < op.rows; i++) {
        if (op.kind === 'scale') y[op.r + i] *= op.scale
        else if (op.kind === 'rank') y[op.r + i] += op.A[i] * b
        else y[op.r + i] += dot(op.delta, x.subarray(op.c, op.c + op.cols), i * op.cols)
      }
    }
    return y
  }
}

// Round to nearest, ties to even. Includes subnormal half values on browsers
// that don't have Float16Array yet.
const scratch = new Float32Array(1),
  bits = new Uint32Array(scratch.buffer)
export function halfBits(v) {
  scratch[0] = v
  const u = bits[0],
    sign = (u >>> 16) & 32768,
    exp = (u >>> 23) & 255,
    mant = u & 8388607
  if (exp === 255) return sign | (mant ? 32256 : 31744)
  if (exp < 102) return sign
  if (exp > 142) return sign | 31744
  const shift = exp < 113 ? 126 - exp : 13
  const val = exp < 113 ? mant | 8388608 : mant
  const rounded = (val + 2 ** (shift - 1) - 1 + ((val >>> shift) & 1)) >>> shift
  return sign | ((exp < 113 ? 0 : (exp - 112) << 10) + rounded)
}

export function packRaw(data, dtype) {
  if (dtype === 'F32') return new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  const packed = Uint16Array.from(data, v => {
    if (dtype === 'F16') return halfBits(v)
    scratch[0] = v
    return (bits[0] + 32767 + ((bits[0] >>> 16) & 1)) >>> 16
  })
  return new Uint8Array(packed.buffer)
}
export function unpackRaw(raw, dtype) {
  if (dtype === 'F32') return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice()
  return Float32Array.from(new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2), x => {
    if (dtype === 'F16') return f16BitsToF32(x)
    bits[0] = x << 16
    return scratch[0]
  })
}
