const STREAM_CHUNK_BYTES = 8 * 1024 * 1024 // 8 MiB chunks (low peak RAM on iOS Safari!)
const OPFS_ROOT_DIR = 'inkling2_gt_vq4d'

export function buildHuggingFaceModelUrl(repoId, revision = 'main') {
  let raw = String(repoId || '')
    .trim()
    .replace(/^\/+|\/+$/g, '')
  let rev = String(revision || 'main').trim()
  const atIdx = raw.lastIndexOf('@')
  if (atIdx > 0 && atIdx < raw.length - 1) {
    rev = raw.slice(atIdx + 1).trim()
    raw = raw.slice(0, atIdx).trim()
  }
  return `https://huggingface.co/${raw}/resolve/${rev}`
}

export function sanitizeCacheNamespace(sourceKey) {
  return (
    String(sourceKey || 'default')
      .replace(/[^a-zA-Z0-9._-]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 96) || 'default'
  )
}

export function makeAuthHeaders(authToken, extra = {}) {
  const h = { ...extra }
  const tok = String(authToken || '').trim()
  if (tok) {
    h.Authorization = `Bearer ${tok}`
  }
  return h
}

export function dtypeCode(dtypeStr) {
  if (dtypeStr === 'F32') return 0
  if (dtypeStr === 'F16') return 1
  if (dtypeStr === 'BF16') return 2
  return 0
}

export function f16BitsToF32(h) {
  const s = (h >> 15) & 1
  const e = (h >> 10) & 0x1f
  const m = h & 0x3ff
  if (e === 0) {
    if (m === 0) return s ? -0.0 : 0.0
    return (s ? -1 : 1) * Math.pow(2, -14) * (m / 1024)
  }
  if (e === 31) return m ? NaN : s ? -Infinity : Infinity
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 1024)
}

const _netStats = {
  networkBytesFetched: 0,
  rangeRequests: 0,
  full200Fallbacks: 0,
  opfsHits: 0,
  opfsMisses: 0,
  opfsFallbacks: 0,
  workerBatchReads: 0,
}

export function resetNetStats() {
  _netStats.networkBytesFetched = 0
  _netStats.rangeRequests = 0
  _netStats.full200Fallbacks = 0
  _netStats.opfsHits = 0
  _netStats.opfsMisses = 0
  _netStats.opfsFallbacks = 0
  _netStats.workerBatchReads = 0
}

export function getNetStats() {
  return { ..._netStats }
}

// ---------------------------------------------------------------------------
// Dedicated OPFS SyncAccessHandle Worker Client (iOS Safari + Chrome)
// ---------------------------------------------------------------------------

class OpfsWorkerClient {
  constructor() {
    const url = URL.createObjectURL(new Blob([OPFS_WORKER_CODE], { type: 'text/javascript' }))
    try {
      this.worker = new Worker(url)
    } finally {
      URL.revokeObjectURL(url)
    }
    this._nextId = 1
    this._pending = new Map()
    this._progressCbs = new Map()
    this.available = false

    this.worker.onmessage = ev => {
      const msg = ev.data || {}
      if (msg.type === 'progress') {
        const cb = this._progressCbs.get(msg.id)
        if (cb) cb(msg.done, msg.total, false)
        return
      }
      const p = this._pending.get(msg.id)
      if (!p) return
      if (msg.ok) p.resolve(msg)
      else p.reject(new Error(msg.error || 'OPFS worker error'))
    }
    this.worker.onerror = err => {
      const msg = String((err && err.message) || err || 'OPFS worker crashed')
      for (const p of this._pending.values()) p.reject(new Error(msg))
      this._pending.clear()
      this._progressCbs.clear()
      this.available = false
    }
  }

  async _rpc(payload, onProgress = null, signal) {
    signal?.throwIfAborted()
    const id = this._nextId++
    if (onProgress) this._progressCbs.set(id, onProgress)
    const cancel = () => this.worker.postMessage({ cmd: 'cancel', id })
    signal?.addEventListener('abort', cancel, { once: true })
    // Wait for the download reply, including cleanup, before terminating a worker.
    try {
      return await new Promise((resolve, reject) => {
        this._pending.set(id, { resolve, reject })
        this.worker.postMessage({ ...payload, id })
      })
    } finally {
      signal?.removeEventListener('abort', cancel)
      this._pending.delete(id)
      this._progressCbs.delete(id)
      signal?.throwIfAborted()
    }
  }

  async probe() {
    const res = await this._rpc({ cmd: 'probe' })
    this.available = Boolean(res.syncAccessAvailable)
    return this.available
  }

  async ensureShard({
    namespace,
    shardName,
    url,
    expectedBytes = 0,
    authToken = null,
    signal,
    onChunkProgress = null,
  }) {
    return this._rpc(
      { cmd: 'ensureShard', namespace, shardName, url, expectedBytes, authToken },
      onChunkProgress,
      signal,
    )
  }

  async readSlice(namespace, shardName, offset, length) {
    const res = await this._rpc({ cmd: 'readSlice', namespace, shardName, offset, length })
    return new Uint8Array(res.buffer)
  }

  async readBatch(namespace, items) {
    _netStats.workerBatchReads += 1
    const res = await this._rpc({ cmd: 'readBatch', namespace, items })
    const full = new Uint8Array(res.buffer)
    const out = new Array(items.length)
    for (let i = 0; i < items.length; i++) {
      const off = res.offsets[i]
      out[i] = full.subarray(off, off + items[i].length)
    }
    return out
  }

  async closeHandles(namespace = null) {
    if (!this.available) return
    await this._rpc({ cmd: 'closeHandles', namespace })
  }
}

let _workerClientPromise = null

export async function getOpfsWorkerClient() {
  if (_workerClientPromise) return _workerClientPromise
  _workerClientPromise = (async () => {
    if (
      typeof Worker === 'undefined' ||
      typeof navigator === 'undefined' ||
      !navigator.storage ||
      !navigator.storage.getDirectory
    ) {
      return null
    }
    try {
      const cli = new OpfsWorkerClient()
      const ok = await cli.probe()
      if (!ok) {
        try {
          cli.worker.terminate()
        } catch (_e) {}
        return null
      }
      return cli
    } catch (_err) {
      return null
    }
  })()
  return _workerClientPromise
}

export async function closeOpfsWorkerHandles(namespace = null) {
  const cli = await _workerClientPromise
  if (cli) {
    try {
      await cli.closeHandles(namespace)
    } catch (_e) {}
  }
}

export async function clearOpfsCache(namespace = null) {
  await closeOpfsWorkerHandles(namespace ? sanitizeCacheNamespace(namespace) : null)
  if (typeof navigator === 'undefined' || !navigator.storage || !navigator.storage.getDirectory) {
    return { cleared: false, reason: 'OPFS unavailable' }
  }
  try {
    const root = await navigator.storage.getDirectory()
    if (namespace) {
      const parent = await root.getDirectoryHandle(OPFS_ROOT_DIR, { create: false })
      await parent.removeEntry(sanitizeCacheNamespace(namespace), { recursive: true })
      return { cleared: true, namespace: sanitizeCacheNamespace(namespace) }
    }
    await root.removeEntry(OPFS_ROOT_DIR, { recursive: true })
    return { cleared: true, namespace: 'all' }
  } catch (err) {
    return err.name === 'NotFoundError' ? { cleared: true } : { cleared: false, reason: String(err) }
  }
}

export async function getOpfsCacheSummary(namespace = null) {
  if (typeof navigator === 'undefined' || !navigator.storage || !navigator.storage.getDirectory) {
    return { available: false, files: 0, totalBytes: 0, shards: [] }
  }
  try {
    const root = await navigator.storage.getDirectory()
    const base = await root.getDirectoryHandle(OPFS_ROOT_DIR, { create: false })
    const shards = []
    let totalBytes = 0
    const walk = async (dirHandle, prefix = '') => {
      for await (const [name, handle] of dirHandle.entries()) {
        if (handle.kind === 'file') {
          const f = await handle.getFile()
          shards.push({ name: prefix ? `${prefix}/${name}` : name, bytes: f.size })
          totalBytes += f.size
        } else if (handle.kind === 'directory') {
          if (!namespace || name === sanitizeCacheNamespace(namespace)) {
            await walk(handle, prefix ? `${prefix}/${name}` : name)
          }
        }
      }
    }
    await walk(base)
    return { available: true, files: shards.length, totalBytes, shards }
  } catch (_err) {
    return { available: true, files: 0, totalBytes: 0, shards: [] }
  }
}

export async function getStorageQuotaSummary() {
  if (typeof navigator === 'undefined' || !navigator.storage || !navigator.storage.estimate) {
    return { available: false, usageBytes: null, quotaBytes: null, freeBytes: null }
  }
  try {
    const est = await navigator.storage.estimate()
    const usage = typeof est.usage === 'number' ? est.usage : null
    const quota = typeof est.quota === 'number' ? est.quota : null
    const free = usage !== null && quota !== null ? Math.max(0, quota - usage) : null
    return { available: true, usageBytes: usage, quotaBytes: quota, freeBytes: free }
  } catch (_err) {
    return { available: false, usageBytes: null, quotaBytes: null, freeBytes: null }
  }
}

export async function fetchRangeBytes(url, start, endInclusive, { authToken = null, signal } = {}) {
  if (start < 0 || endInclusive < start) {
    throw new Error(`Invalid byte range [${start}-${endInclusive}] for ${url}`)
  }
  const expectedLen = endInclusive - start + 1
  _netStats.rangeRequests += 1
  const resp = await fetch(url, {
    headers: makeAuthHeaders(authToken, { Range: `bytes=${start}-${endInclusive}` }),
    signal,
    cache: 'no-store',
  })
  if (resp.status === 206) {
    const arr = new Uint8Array(await resp.arrayBuffer())
    _netStats.networkBytesFetched += arr.byteLength
    if (arr.byteLength !== expectedLen) {
      throw new Error(
        `Truncated HTTP 206 Range for ${url} [${start}-${endInclusive}]: got ${arr.byteLength} B, expected ${expectedLen} B`,
      )
    }
    return arr
  }
  if (resp.status === 200) {
    _netStats.full200Fallbacks += 1
    const full = new Uint8Array(await resp.arrayBuffer())
    _netStats.networkBytesFetched += full.byteLength
    if (endInclusive >= full.byteLength) {
      throw new Error(
        `Short HTTP 200 response for ${url} [${start}-${endInclusive}]: got ${full.byteLength} B`,
      )
    }
    return full.subarray(start, endInclusive + 1)
  }
  throw new Error(`HTTP Range fetch failed (${resp.status}) for ${url} [${start}-${endInclusive}]`)
}

async function _probeTotalBytes(url, expectedBytes = 0, { authToken = null, signal } = {}) {
  if (expectedBytes > 0) return expectedBytes
  try {
    const headResp = await fetch(url, {
      method: 'HEAD',
      headers: makeAuthHeaders(authToken),
      signal,
      cache: 'no-store',
    })
    const cl = Number(headResp.headers.get('Content-Length') || 0)
    if (headResp.ok && cl > 0) return cl
  } catch (_e) {}
  const r = await fetch(url, {
    headers: makeAuthHeaders(authToken, { Range: 'bytes=0-0' }),
    signal,
    cache: 'no-store',
  })
  const cr = r.headers.get('Content-Range') || ''
  const m = cr.match(/\/(\d+)$/)
  if (m) return Number(m[1])
  return Number(r.headers.get('Content-Length') || 0)
}

export class SafetensorsShardHandle {
  constructor(
    url,
    shardName,
    header,
    dataBaseOffset,
    opfsFileHandle = null,
    {
      opfsCacheHit = false,
      totalBytes = 0,
      opfsFallbackReason = null,
      workerClient = null,
      namespace = null,
      authToken = null,
    } = {},
  ) {
    this.url = url
    this.shardName = shardName
    this.header = header
    this.dataBaseOffset = dataBaseOffset
    this.opfsFileHandle = opfsFileHandle
    this.workerClient = workerClient
    this.namespace = namespace
    this.authToken = authToken || null
    this.opfsCacheHit = Boolean(opfsCacheHit)
    this.opfsPersisted = Boolean(opfsFileHandle || workerClient)
    this.opfsFallbackReason = opfsFallbackReason
    this.totalBytes = totalBytes
    this.ramCache = null // Optional passive host-RAM Uint8Array (0.00 MiB on iPhone!)
    this.backingKind = workerClient ? 'opfs_worker' : opfsFileHandle ? 'opfs' : 'http_range'
  }

  static async open(
    baseUrl,
    shardName,
    {
      useOpfs = true,
      cacheInOpfs = false,
      cacheInRam = false,
      cacheNamespace = null,
      expectedBytes = 0,
      authToken = null,
      signal,
      onChunkProgress = null,
    } = {},
  ) {
    signal?.throwIfAborted()
    if (!/^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$/.test(shardName)) throw Error('Invalid shard filename')
    const cleanBase = String(baseUrl).replace(/\/+$/, '')
    const url = `${cleanBase}/${shardName}`
    const ns = sanitizeCacheNamespace(cacheNamespace || cleanBase)
    let opfsHandle = null
    let workerClient = null
    let opfsCacheHit = false
    let opfsFallbackReason = null
    let ramCache = null
    let totalLen = expectedBytes || 0

    // 1. Prefer Dedicated Worker SyncAccessHandle OPFS (works across ALL iOS Safari 15.2-26+ & Chrome!)
    if (useOpfs && cacheInOpfs) {
      const cli = await getOpfsWorkerClient()
      if (cli) {
        try {
          const wRes = await cli.ensureShard({
            namespace: ns,
            shardName,
            url,
            expectedBytes,
            authToken,
            onChunkProgress,
            signal,
          })
          workerClient = cli
          opfsCacheHit = Boolean(wRes.opfsCacheHit)
          totalLen = wRes.totalBytes || totalLen
          if (opfsCacheHit) {
            _netStats.opfsHits += 1
            if (onChunkProgress) onChunkProgress(totalLen, totalLen, true)
          } else {
            _netStats.opfsMisses += 1
            _netStats.networkBytesFetched += wRes.networkBytes || 0
            _netStats.rangeRequests += wRes.rangeRequests || 0
            _netStats.full200Fallbacks += wRes.full200Fallbacks || 0
          }
          if (cacheInRam && totalLen > 0) {
            try {
              const buf = await cli.readSlice(ns, shardName, 0, totalLen)
              if (buf.byteLength === totalLen) ramCache = buf
            } catch (_oom) {
              ramCache = null
            }
          }
        } catch (wErr) {
          signal?.throwIfAborted()
          workerClient = null
          opfsCacheHit = false
          ramCache = null
          opfsFallbackReason = String((wErr && wErr.message) || wErr)
          _netStats.opfsFallbacks += 1
        }
      }
    }

    // 2. Main-thread OPFS fallback (if worker unavailable)
    if (
      !workerClient &&
      useOpfs &&
      cacheInOpfs &&
      typeof navigator !== 'undefined' &&
      navigator.storage &&
      navigator.storage.getDirectory
    ) {
      let dir = null
      try {
        const root = await navigator.storage.getDirectory()
        const baseDir = await root.getDirectoryHandle(OPFS_ROOT_DIR, { create: true })
        dir = await baseDir.getDirectoryHandle(ns, { create: true })
        let existingFh = null
        try {
          existingFh = await dir.getFileHandle(shardName, { create: false })
        } catch (_notFound) {
          existingFh = null
        }
        if (existingFh) {
          const existingFile = await existingFh.getFile()
          const validSize = expectedBytes > 0 ? existingFile.size === expectedBytes : existingFile.size > 16
          if (validSize) {
            opfsHandle = existingFh
            opfsCacheHit = true
            totalLen = existingFile.size
            _netStats.opfsHits += 1
            if (onChunkProgress) onChunkProgress(totalLen, totalLen, true)
            if (cacheInRam) {
              try {
                const candidate = new Uint8Array(await existingFile.arrayBuffer())
                if (candidate.byteLength === totalLen) ramCache = candidate
              } catch (_oom) {
                ramCache = null
              }
            }
          }
        }
        if (!opfsHandle) {
          _netStats.opfsMisses += 1
          totalLen = await _probeTotalBytes(url, expectedBytes, { authToken, signal })
          const fh = await dir.getFileHandle(shardName, { create: true })
          if (totalLen > 0 && fh.createWritable) {
            let stageRam = null
            if (cacheInRam) {
              try {
                stageRam = new Uint8Array(totalLen)
              } catch (_oom) {
                stageRam = null
              }
            }
            const writable = await fh.createWritable()
            let done = 0
            try {
              for (let off = 0; off < totalLen; off += STREAM_CHUNK_BYTES) {
                const end = Math.min(totalLen - 1, off + STREAM_CHUNK_BYTES - 1)
                const chunk = await fetchRangeBytes(url, off, end, { authToken, signal })
                await writable.write(chunk)
                if (stageRam) stageRam.set(chunk, off)
                done += chunk.byteLength
                if (onChunkProgress) onChunkProgress(done, totalLen, false)
              }
              signal?.throwIfAborted()
              await writable.close()
              opfsHandle = fh
              if (stageRam) ramCache = stageRam
            } catch (writeErr) {
              stageRam = null
              try {
                await writable.abort()
              } catch (_e) {}
              try {
                await dir.removeEntry(shardName)
              } catch (_e) {}
              throw writeErr
            }
          }
        }
      } catch (opfsErr) {
        signal?.throwIfAborted()
        opfsHandle = null
        opfsCacheHit = false
        ramCache = null
        opfsFallbackReason = String((opfsErr && opfsErr.message) || opfsErr)
        _netStats.opfsFallbacks += 1
      }
    }

    // 3. Optional Passive Host-RAM backing without OPFS (desktop only; disabled on iPhone!)
    if (!ramCache && cacheInRam) {
      try {
        if (opfsHandle) {
          const f = await opfsHandle.getFile()
          totalLen = f.size
          const candidate = new Uint8Array(await f.arrayBuffer())
          if (candidate.byteLength === totalLen) ramCache = candidate
        } else {
          totalLen = await _probeTotalBytes(url, expectedBytes, { authToken, signal })
          if (totalLen > 0) {
            const buf = new Uint8Array(totalLen)
            let done = 0
            for (let off = 0; off < totalLen; off += STREAM_CHUNK_BYTES) {
              const end = Math.min(totalLen - 1, off + STREAM_CHUNK_BYTES - 1)
              const chunk = await fetchRangeBytes(url, off, end, { authToken, signal })
              buf.set(chunk, off)
              done += chunk.byteLength
              if (onChunkProgress) onChunkProgress(done, totalLen, false)
            }
            ramCache = buf
          }
        }
      } catch (_oom) {
        ramCache = null
      }
    }

    signal?.throwIfAborted()
    // 4. Parse ONLY 8-byte header length + JSON header
    let lenBytes, hdrLen, hdrBytes
    if (ramCache) {
      lenBytes = ramCache.subarray(0, 8)
      hdrLen = Number(new DataView(lenBytes.buffer, lenBytes.byteOffset, 8).getBigUint64(0, true))
      hdrBytes = ramCache.subarray(8, 8 + hdrLen)
    } else if (workerClient) {
      lenBytes = await workerClient.readSlice(ns, shardName, 0, 8)
      hdrLen = Number(new DataView(lenBytes.buffer, lenBytes.byteOffset, 8).getBigUint64(0, true))
      hdrBytes = await workerClient.readSlice(ns, shardName, 8, hdrLen)
    } else {
      lenBytes = await SafetensorsShardHandle._readSliceRaw(url, opfsHandle, 0, 7, authToken, signal)
      hdrLen = Number(new DataView(lenBytes.buffer, lenBytes.byteOffset, 8).getBigUint64(0, true))
      hdrBytes = await SafetensorsShardHandle._readSliceRaw(
        url,
        opfsHandle,
        8,
        8 + hdrLen - 1,
        authToken,
        signal,
      )
    }
    const header = JSON.parse(new TextDecoder('utf-8').decode(hdrBytes))
    for (const [key, info] of Object.entries(header)) {
      if (key === '__metadata__') continue
      const [begin, end] = info.data_offsets
      if (
        !Number.isSafeInteger(begin) ||
        !Number.isSafeInteger(end) ||
        begin < 0 ||
        end < begin ||
        (totalLen > 0 && end + 8 + hdrLen > totalLen) ||
        !info.shape.every(n => Number.isSafeInteger(n) && n >= 0)
      )
        throw Error('Invalid safetensors header')
    }
    const handle = new SafetensorsShardHandle(url, shardName, header, 8 + hdrLen, opfsHandle, {
      opfsCacheHit,
      totalBytes: totalLen || expectedBytes || 0,
      opfsFallbackReason,
      workerClient,
      namespace: ns,
      authToken,
    })
    handle.ramCache = ramCache
    handle.backingKind = ramCache
      ? workerClient || opfsHandle
        ? 'ram+opfs'
        : 'ram'
      : workerClient
        ? 'opfs_worker'
        : opfsHandle
          ? 'opfs'
          : 'http_range'

    // Auto-cache tiny shards (<= 4 MiB, e.g. toy_parity_model) when neither OPFS nor ramCache is active
    if (
      !handle.ramCache &&
      !opfsHandle &&
      !workerClient &&
      expectedBytes > 0 &&
      expectedBytes <= 4 * 1024 * 1024
    ) {
      const resp = await fetch(url, { headers: makeAuthHeaders(authToken), signal, cache: 'no-store' })
      if (!resp.ok) throw Error('Shard request failed (HTTP ' + resp.status + ')')
      const arr = new Uint8Array(await resp.arrayBuffer())
      if (arr.byteLength !== expectedBytes) throw Error('Unexpected shard length')
      _netStats.networkBytesFetched += arr.byteLength
      handle.ramCache = arr
      handle.totalBytes = arr.byteLength
      onChunkProgress?.(arr.byteLength, arr.byteLength, false)
    }
    if (!handle.ramCache && !handle.opfsPersisted) handle.onChunkProgress = onChunkProgress
    handle.signal = signal
    handle.downloaded = 0
    signal?.throwIfAborted()
    return handle
  }

  static async _readSliceRaw(url, opfsHandle, start, endInclusive, authToken = null, signal) {
    if (opfsHandle) {
      const file = await opfsHandle.getFile()
      const buf = await file.slice(start, endInclusive + 1).arrayBuffer()
      return new Uint8Array(buf)
    }
    return fetchRangeBytes(url, start, endInclusive, { authToken, signal })
  }

  hasTensor(name) {
    return Object.prototype.hasOwnProperty.call(this.header, name)
  }

  tensorInfo(name) {
    const info = this.header[name]
    if (!info) throw new Error(`Tensor ${name} not in shard ${this.shardName}`)
    return info
  }

  absOffsetForSubRange(tensorName, byteOffsetInTensor, byteLength) {
    const info = this.tensorInfo(tensorName)
    const [s0, s1] = info.data_offsets
    if (byteOffsetInTensor < 0 || byteLength < 0 || s0 + byteOffsetInTensor + byteLength > s1) {
      throw new Error(`Out-of-bounds read on ${tensorName} (${s0 + byteOffsetInTensor + byteLength} > ${s1})`)
    }
    return this.dataBaseOffset + s0 + byteOffsetInTensor
  }

  readSubRangeSync(tensorName, byteOffsetInTensor, byteLength) {
    if (!this.ramCache) return null
    const absStart = this.absOffsetForSubRange(tensorName, byteOffsetInTensor, byteLength)
    return this.ramCache.subarray(absStart, absStart + byteLength)
  }

  async readSubRange(tensorName, byteOffsetInTensor, byteLength) {
    this.signal?.throwIfAborted()
    const sync = this.readSubRangeSync(tensorName, byteOffsetInTensor, byteLength)
    if (sync) return sync
    const absStart = this.absOffsetForSubRange(tensorName, byteOffsetInTensor, byteLength)
    if (this.workerClient) {
      return this.workerClient.readSlice(this.namespace, this.shardName, absStart, byteLength)
    }
    const data = await SafetensorsShardHandle._readSliceRaw(
      this.url,
      this.opfsFileHandle,
      absStart,
      absStart + byteLength - 1,
      this.authToken,
      this.signal,
    )
    this.downloaded += data.byteLength
    this.onChunkProgress?.(this.downloaded, this.totalBytes, false)
    return data
  }

  async readTensorBytes(tensorName) {
    const info = this.tensorInfo(tensorName)
    const [s0, s1] = info.data_offsets
    return this.readSubRange(tensorName, 0, s1 - s0)
  }

  async uploadTensorSubRangeToGPUBuffer(
    device,
    tensorName,
    byteOffsetInTensor,
    byteLength,
    usage,
    byteTracker,
  ) {
    const info = this.tensorInfo(tensorName)
    const alignedLen = Math.max(4, (byteLength + 3) & ~3)
    if (alignedLen > device.limits.maxBufferSize) {
      throw new Error(
        `Tensor ${tensorName} (${alignedLen} B) exceeds maxBufferSize (${device.limits.maxBufferSize} B)`,
      )
    }
    if (usage & GPUBufferUsage.STORAGE && alignedLen > device.limits.maxStorageBufferBindingSize) {
      throw new Error(
        `Tensor ${tensorName} (${(alignedLen / 1048576).toFixed(1)} MiB) exceeds maxStorageBufferBindingSize ` +
          `(${(device.limits.maxStorageBufferBindingSize / 1048576).toFixed(1)} MiB)`,
      )
    }
    const buf = device.createBuffer({
      size: alignedLen,
      usage: usage | GPUBufferUsage.COPY_DST,
    })
    if (byteTracker) byteTracker.add(alignedLen)

    try {
      for (let off = 0; off < byteLength; off += STREAM_CHUNK_BYTES) {
        const len = Math.min(STREAM_CHUNK_BYTES, byteLength - off)
        const chunk = await this.readSubRange(tensorName, byteOffsetInTensor + off, len)
        const padLen = (len + 3) & ~3
        if (padLen === len && (chunk.byteOffset & 3) === 0) {
          device.queue.writeBuffer(buf, off, chunk.buffer, chunk.byteOffset, len)
        } else {
          const tmp = new Uint8Array(padLen)
          tmp.set(chunk)
          device.queue.writeBuffer(buf, off, tmp.buffer, 0, padLen)
        }
      }
      return { buffer: buf, info, rawLen: byteLength, alignedLen }
    } catch (err) {
      buf.destroy()
      throw err
    }
  }

  async uploadTensorToGPUBuffer(device, tensorName, usage, byteTracker) {
    const info = this.tensorInfo(tensorName)
    const [s0, s1] = info.data_offsets
    return this.uploadTensorSubRangeToGPUBuffer(device, tensorName, 0, s1 - s0, usage, byteTracker)
  }
}

export async function releaseOpfsWorker() {
  const client = await _workerClientPromise
  await closeOpfsWorkerHandles()
  client?.worker.terminate()
  _workerClientPromise = null
}
