// bpe_tokenizer.js
// Zero-dependency pure-JS HuggingFace `tokenizer.json` BPE Tokenizer for Inkling-2-Mini (Base & Instruct).
// Memory-optimized for 8 GB iOS Safari (plain Array for idToToken, optional Bearer auth + OPFS caching).

import { getOpfsWorkerClient, makeAuthHeaders } from './safetensors_opfs.js'

function buildByteToUnicodeMap() {
  const bs = []
  for (let b = 33; b <= 126; b++) bs.push(b)
  for (let b = 161; b <= 172; b++) bs.push(b)
  for (let b = 174; b <= 255; b++) bs.push(b)
  const cs = bs.slice()
  let n = 0
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b)
      cs.push(256 + n)
      n++
    }
  }
  const b2u = new Array(256)
  const u2b = new Map()
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i])
    b2u[bs[i]] = ch
    u2b.set(ch, bs[i])
  }
  return { b2u, u2b }
}

const { b2u: BYTE_TO_UNI, u2b: UNI_TO_BYTE } = buildByteToUnicodeMap()
const UTF8_ENC = new TextEncoder()
const UTF8_DEC = new TextDecoder('utf-8', { fatal: false })

export class PureJSBPETokenizer {
  constructor(tokJson) {
    this.vocab = new Map()
    const rawVocab = (tokJson.model && tokJson.model.vocab) || {}
    const entries = Object.entries(rawVocab)
    let maxId = entries.length
    for (let i = 0; i < entries.length; i++) {
      if (entries[i][1] >= maxId) maxId = entries[i][1] + 1
    }
    const added = tokJson.added_tokens || []
    for (let i = 0; i < added.length; i++) {
      if (added[i].id >= maxId) maxId = added[i].id + 1
    }

    // Compact plain JS Array instead of 200K-entry Map -> saves ~35 MiB JSC heap on iPhone!
    this.idToToken = new Array(maxId)
    for (let i = 0; i < entries.length; i++) {
      const k = entries[i][0]
      const v = entries[i][1]
      this.vocab.set(k, v)
      this.idToToken[v] = k
    }

    this.addedTokens = new Map()
    for (let i = 0; i < added.length; i++) {
      const entry = added[i]
      this.addedTokens.set(entry.content, entry.id)
      this.vocab.set(entry.content, entry.id)
      this.idToToken[entry.id] = entry.content
    }

    this.merges = new Map()
    const rawMerges = (tokJson.model && tokJson.model.merges) || []
    for (let i = 0; i < rawMerges.length; i++) {
      const m = rawMerges[i]
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m
      this.merges.set(key, i)
    }

    const specialList = Array.from(this.addedTokens.keys()).sort((a, b) => b.length - a.length)
    this.specialRegex = specialList.length
      ? new RegExp('(' + specialList.map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'g')
      : null

    this.chunkRegex =
      /'(?:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu
    this.bpeCache = new Map()
  }

  static async loadFromUrl(url, { authToken = null, useOpfs = false, cacheNamespace = null, signal } = {}) {
    if (useOpfs && cacheNamespace) {
      try {
        const cli = await getOpfsWorkerClient()
        if (cli) {
          const wRes = await cli.ensureShard({
            namespace: cacheNamespace,
            shardName: 'tokenizer.json',
            url,
            expectedBytes: 0,
            authToken,
            signal,
          })
          if (wRes && wRes.totalBytes > 0) {
            const bytes = await cli.readSlice(cacheNamespace, 'tokenizer.json', 0, wRes.totalBytes)
            const text = new TextDecoder('utf-8').decode(bytes)
            return new PureJSBPETokenizer(JSON.parse(text))
          }
        }
      } catch (_opfsTokErr) {
        signal?.throwIfAborted()
        // Fall through cleanly to direct fetch
      }
    }
    const resp = await fetch(url, { signal, headers: makeAuthHeaders(authToken), cache: 'no-store' })
    if (!resp.ok) return null
    const json = await resp.json()
    return new PureJSBPETokenizer(json)
  }

  _bpeWord(tokenStr) {
    if (this.bpeCache.has(tokenStr)) return this.bpeCache.get(tokenStr)
    let word = Array.from(tokenStr)
    if (word.length <= 1) {
      this.bpeCache.set(tokenStr, word)
      return word
    }
    while (word.length > 1) {
      let bestRank = Infinity
      let bestPair = null
      for (let i = 0; i < word.length - 1; i++) {
        const key = `${word[i]} ${word[i + 1]}`
        const rank = this.merges.get(key)
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank
          bestPair = [word[i], word[i + 1]]
        }
      }
      if (!bestPair) break
      const [first, second] = bestPair
      const next = []
      let i = 0
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(first + second)
          i += 2
        } else {
          next.push(word[i])
          i += 1
        }
      }
      word = next
    }
    if (this.bpeCache.size < 16384) this.bpeCache.set(tokenStr, word)
    return word
  }

  encode(text) {
    const ids = []
    const parts = this.specialRegex ? text.split(this.specialRegex) : [text]
    for (const part of parts) {
      if (!part) continue
      if (this.addedTokens.has(part)) {
        ids.push(this.addedTokens.get(part))
        continue
      }
      const matches = part.match(this.chunkRegex) || [part]
      for (const m of matches) {
        const bytes = UTF8_ENC.encode(m)
        let mapped = ''
        for (let i = 0; i < bytes.length; i++) mapped += BYTE_TO_UNI[bytes[i]]
        const pieces = this._bpeWord(mapped)
        for (const p of pieces) {
          const id = this.vocab.get(p)
          if (id !== undefined) ids.push(id)
        }
      }
    }
    return ids
  }

  decode(ids, { skipSpecialTokens = false } = {}) {
    const outChunks = []
    let byteBuf = []
    const flushBytes = () => {
      if (byteBuf.length > 0) {
        outChunks.push(UTF8_DEC.decode(new Uint8Array(byteBuf)))
        byteBuf = []
      }
    }
    for (const id of ids) {
      const tok = this.idToToken[id]
      if (tok === undefined) continue
      if (this.addedTokens.has(tok)) {
        if (!skipSpecialTokens) {
          flushBytes()
          outChunks.push(tok)
        }
        continue
      }
      for (const ch of tok) {
        const b = UNI_TO_BYTE.get(ch)
        if (b !== undefined) byteBuf.push(b)
      }
    }
    flushBytes()
    return outChunks.join('')
  }

  formatInkling2Chat(userPrompt, systemPrompt = 'You are a helpful, concise assistant.') {
    return (
      `<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>` +
      `<|message_system|><|content_text|>${systemPrompt}<|end_message|>` +
      `<|message_user|><|content_text|>${userPrompt}<|end_message|>` +
      `<|message_model|><|content_text|>`
    )
  }
}
