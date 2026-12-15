// opfs_worker.js
// Dedicated Web Worker providing Safari/iOS-compatible Origin Private File System (OPFS)
// via FileSystemSyncAccessHandle (works on iOS Safari 15.2-26+, macOS Safari, Chrome, Firefox!).
//
// Key benefits for 8 GB iPhones (<= 1.25 GiB unified RAM Jetsam ceiling):
//   1. Streams shards from HTTP 206 Range in 8 MiB chunks straight to NVMe flash (<= 16 MiB peak RAM!).
//   2. Keeps an LRU pool of open SyncAccessHandles so cold MoE expert reads perform native pread()
//      in ONE batched postMessage per layer visit with zero-copy ArrayBuffer transfer and 0 MiB Host RAM!
//   3. Supports Authorization: Bearer <token> for private Hugging Face model repositories.

const OPFS_ROOT_DIR = 'inkling2_gt_vq4d'
const STREAM_CHUNK_BYTES = 8 * 1024 * 1024 // 8 MiB chunks -> tiny peak RAM on iOS Safari!
const MAX_OPEN_HANDLES = 48 // Safe under iOS/WebKit per-process FD limits

let rootDirPromise = null
const openHandles = new Map() // key -> { access, tick, size }
let handleClock = 0

async function getNamespaceDir(namespace, create = true) {
  if (!rootDirPromise) {
    rootDirPromise = navigator.storage.getDirectory()
  }
  const root = await rootDirPromise
  const base = await root.getDirectoryHandle(OPFS_ROOT_DIR, { create })
  return base.getDirectoryHandle(namespace, { create })
}

function closeHandleEntry(key) {
  const ent = openHandles.get(key)
  if (!ent) return
  openHandles.delete(key)
  try {
    ent.access.close()
  } catch (_e) {}
}

function closeAllHandles(namespacePrefix = null) {
  for (const key of Array.from(openHandles.keys())) {
    if (!namespacePrefix || key.startsWith(namespacePrefix + '/')) {
      closeHandleEntry(key)
    }
  }
}

function evictOneHandleIfNeeded() {
  if (openHandles.size < MAX_OPEN_HANDLES) return
  let oldestKey = null
  let oldestTick = Infinity
  for (const [k, v] of openHandles.entries()) {
    if (v.tick < oldestTick) {
      oldestTick = v.tick
      oldestKey = k
    }
  }
  if (oldestKey !== null) closeHandleEntry(oldestKey)
}

async function getOpenAccess(namespace, shardName, create = false) {
  const key = `${namespace}/${shardName}`
  const existing = openHandles.get(key)
  if (existing) {
    existing.tick = ++handleClock
    return existing
  }
  evictOneHandleIfNeeded()
  const dir = await getNamespaceDir(namespace, create)
  const fh = await dir.getFileHandle(shardName, { create })
  if (typeof fh.createSyncAccessHandle !== 'function') {
    throw new Error('OPFS createSyncAccessHandle unavailable in this browser worker')
  }
  const access = await fh.createSyncAccessHandle()
  const size = access.getSize()
  const ent = { access, tick: ++handleClock, size }
  openHandles.set(key, ent)
  return ent
}

function makeAuthHeaders(authToken, extra = {}) {
  const h = { ...extra }
  if (authToken) h.Authorization = `Bearer ${authToken}`
  return h
}

async function fetchRangeChunk(url, start, endInclusive, authToken, signal) {
  const expectedLen = endInclusive - start + 1
  const resp = await fetch(url, {
    headers: makeAuthHeaders(authToken, { Range: `bytes=${start}-${endInclusive}` }),
    signal,
    cache: 'no-store',
  })
  if (resp.status === 206) {
    const arr = new Uint8Array(await resp.arrayBuffer())
    if (arr.byteLength !== expectedLen) {
      throw new Error(
        `Truncated HTTP 206 Range [${start}-${endInclusive}]: got ${arr.byteLength} B != ${expectedLen} B`,
      )
    }
    return { arr, rangeRequests: 1, full200: 0 }
  }
  if (resp.status === 200) {
    const full = new Uint8Array(await resp.arrayBuffer())
    if (endInclusive >= full.byteLength) {
      throw new Error(`Short HTTP 200 [${start}-${endInclusive}]: got ${full.byteLength} B`)
    }
    return { arr: full.subarray(start, endInclusive + 1), rangeRequests: 1, full200: 1 }
  }
  throw new Error(`HTTP ${resp.status} fetching ${url} [${start}-${endInclusive}]`)
}

async function probeTotalBytes(url, expectedBytes, authToken, signal) {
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

async function handleEnsureShard(msg, signal) {
  const { id, namespace, shardName, url, expectedBytes = 0, authToken = null } = msg
  const key = `${namespace}/${shardName}`

  // 1. Check for existing complete OPFS cache hit
  try {
    const ent = await getOpenAccess(namespace, shardName, false)
    const valid = expectedBytes > 0 ? ent.size === expectedBytes : ent.size > 16
    if (valid) {
      return {
        ok: true,
        opfsCacheHit: true,
        totalBytes: ent.size,
        networkBytes: 0,
        rangeRequests: 0,
        full200Fallbacks: 0,
      }
    }
    // Truncated / stale file -> close and re-stream cleanly
    closeHandleEntry(key)
  } catch (_notFound) {
    // Missing in OPFS -> proceed to download
  }

  signal.throwIfAborted()
  const totalLen = await probeTotalBytes(url, expectedBytes, authToken, signal)
  if (!(totalLen > 0)) {
    throw new Error(`Unable to determine size of ${shardName}`)
  }

  // Publish a verified shard atomically when OPFS supports move().
  const dir = await getNamespaceDir(namespace)
  const staged = typeof globalThis.FileSystemFileHandle?.prototype.move === 'function'
  const name = staged ? shardName + '.tmp' : shardName
  const ent = await getOpenAccess(namespace, name, true)
  let netBytes = 0
  let rangeReqs = 0
  let full200 = 0
  try {
    signal.throwIfAborted()
    ent.access.truncate(0)
    let done = 0
    for (let off = 0; off < totalLen; off += STREAM_CHUNK_BYTES) {
      const end = Math.min(totalLen - 1, off + STREAM_CHUNK_BYTES - 1)
      const { arr, rangeRequests, full200: f200 } = await fetchRangeChunk(url, off, end, authToken, signal)
      netBytes += arr.byteLength
      rangeReqs += rangeRequests
      full200 += f200
      const written = ent.access.write(arr, { at: off })
      if (written !== arr.byteLength) {
        throw new Error(`Short OPFS write on ${shardName}: wrote ${written} != ${arr.byteLength}`)
      }
      done += written
      self.postMessage({ type: 'progress', id, done, total: totalLen })
    }
    if (done !== totalLen) {
      throw new Error(`Incomplete OPFS shard ${shardName}: ${done} != ${totalLen}`)
    }
    ent.access.flush()
    ent.size = ent.access.getSize()
    if (ent.size !== totalLen) {
      throw new Error(`OPFS size verify mismatch for ${shardName}: ${ent.size} != ${totalLen}`)
    }
    signal.throwIfAborted()
    if (staged) {
      closeHandleEntry(namespace + '/' + name)
      const file = await dir.getFileHandle(name)
      signal.throwIfAborted()
      await file.move(shardName)
    }
    return {
      ok: true,
      opfsCacheHit: false,
      totalBytes: ent.size,
      networkBytes: netBytes,
      rangeRequests: rangeReqs,
      full200Fallbacks: full200,
    }
  } catch (err) {
    closeHandleEntry(namespace + '/' + name)
    try {
      await dir.removeEntry(name)
    } catch (_rmErr) {}
    throw err
  }
}

async function handleReadSlice(msg) {
  const { namespace, shardName, offset, length } = msg
  const ent = await getOpenAccess(namespace, shardName, false)
  const out = new Uint8Array(length)
  const n = ent.access.read(out, { at: offset })
  if (n !== length) {
    throw new Error(`Short OPFS SyncAccessHandle read on ${shardName} @ ${offset}: got ${n} != ${length}`)
  }
  return { result: { ok: true, buffer: out.buffer }, transfer: [out.buffer] }
}

async function handleReadBatch(msg) {
  // Batch-read multiple (shardName, offset, length) slices into ONE packed transferable ArrayBuffer!
  const { namespace, items } = msg
  let totalBytes = 0
  for (let i = 0; i < items.length; i++) {
    totalBytes += items[i].length
  }
  const packed = new Uint8Array(totalBytes)
  const offsets = new Array(items.length)
  let cursor = 0
  for (let i = 0; i < items.length; i++) {
    const it = items[i]
    const ent = await getOpenAccess(namespace, it.shardName, false)
    const view = packed.subarray(cursor, cursor + it.length)
    const n = ent.access.read(view, { at: it.offset })
    if (n !== it.length) {
      throw new Error(`Short OPFS batch read on ${it.shardName} @ ${it.offset}: got ${n} != ${it.length}`)
    }
    offsets[i] = cursor
    cursor += it.length
  }
  return { result: { ok: true, buffer: packed.buffer, offsets }, transfer: [packed.buffer] }
}

const downloads = new Map()
self.onmessage = async ev => {
  const msg = ev.data || {}
  const id = msg.id
  try {
    if (msg.cmd === 'probe') {
      const ok = Boolean(navigator.storage && typeof navigator.storage.getDirectory === 'function')
      let syncOk = false
      if (ok) {
        try {
          const root = await navigator.storage.getDirectory()
          const probeFh = await root.getFileHandle('__opfs_sync_probe__.tmp', { create: true })
          if (typeof probeFh.createSyncAccessHandle === 'function') {
            const h = await probeFh.createSyncAccessHandle()
            h.close()
            syncOk = true
          }
          await root.removeEntry('__opfs_sync_probe__.tmp')
        } catch (_e) {
          syncOk = false
        }
      }
      self.postMessage({ id, ok: true, syncAccessAvailable: syncOk })
      return
    }
    if (msg.cmd === 'cancel') {
      downloads.get(id)?.abort()
      return
    }
    if (msg.cmd === 'ensureShard') {
      const controller = new AbortController()
      downloads.set(id, controller)
      try {
        const res = await handleEnsureShard(msg, controller.signal)
        self.postMessage({ id, ...res })
      } finally {
        downloads.delete(id)
      }
      return
    }
    if (msg.cmd === 'readSlice') {
      const { result, transfer } = await handleReadSlice(msg)
      self.postMessage({ id, ...result }, transfer)
      return
    }
    if (msg.cmd === 'readBatch') {
      const { result, transfer } = await handleReadBatch(msg)
      self.postMessage({ id, ...result }, transfer)
      return
    }
    if (msg.cmd === 'closeHandles') {
      closeAllHandles(msg.namespace || null)
      self.postMessage({ id, ok: true })
      return
    }
    throw new Error(`Unknown opfs_worker command: ${msg.cmd}`)
  } catch (err) {
    self.postMessage({ id, ok: false, error: String((err && err.message) || err) })
  }
}
