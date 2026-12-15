import { createServer } from 'node:http'
import { createReadStream } from 'node:fs'
import { realpath, stat } from 'node:fs/promises'
import { resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { randomUUID } from 'node:crypto'
import { pipeline } from 'node:stream/promises'

const index = fileURLToPath(new URL('../index.html', import.meta.url))

// Inclusive bounds, including suffix, open-ended and multipart requests.
export function byteRanges(header, size) {
  if (!header || !/^bytes=/i.test(header)) return null
  const ranges = []
  for (const part of header.slice(6).split(',')) {
    const match = /^(\d*)-(\d*)$/.exec(part.trim())
    if (!match || !(match[1] || match[2])) return []
    const [, a, b] = match
    const start = a ? Number(a) : Math.max(0, size - Number(b))
    const end = a && b ? Math.min(Number(b), size - 1) : size - 1
    if (start <= end) ranges.push({ start, end })
  }
  return ranges
}

async function modelRoot(dir) {
  if (!dir) return null
  const root = await realpath(dir)
  await stat(resolve(root, 'gt_vq4d_manifest.json'))
  return root
}

export async function webgpuServer({ modelDir, toyDir } = {}) {
  const roots = { model: await modelRoot(modelDir), toy_parity_model: await modelRoot(toyDir) }
  return createServer(async (req, res) => {
    res.setHeaders(
      new Headers({
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'require-corp',
        'Accept-Ranges': 'bytes',
        Allow: 'GET, HEAD, OPTIONS',
        'Cache-Control': 'no-store',
      }),
    )
    const finish = (status, body = '') =>
      res.writeHead(status, { 'Content-Length': Buffer.byteLength(body) }).end(body)
    try {
      if (req.method === 'OPTIONS') return finish(204)
      if (!['GET', 'HEAD'].includes(req.method)) return finish(405)
      const path = req.url.split('?')[0]
      if (path === '/api/webgpu-local') {
        res.setHeader('Content-Type', 'application/json')
        return finish(200, JSON.stringify({ model: !!roots.model, toy: !!roots.toy_parity_model }))
      }
      let file = index
      if (path !== '/' && path !== '/index.html') {
        const match = /^\/(model|toy_parity_model)\/([\w.-]+(?:\/[\w.-]+)*)$/.exec(path)
        if (!match || !roots[match[1]] || match[2].split('/').some(name => name.startsWith('.')))
          return finish(404)
        const root = roots[match[1]]
        file = await realpath(resolve(root, match[2]))
        if (!file.startsWith(root + sep) || !(await stat(file)).isFile()) return finish(404)
      }
      const { size, mtime } = await stat(file)
      const type =
        file === index
          ? 'text/html; charset=utf-8'
          : file.endsWith('.json')
            ? 'application/json'
            : 'application/octet-stream'
      res.setHeader('Content-Type', type)
      res.setHeader('Last-Modified', mtime.toUTCString())
      const ifRange = req.headers['if-range']
      const ranges = ifRange && ifRange !== mtime.toUTCString() ? null : byteRanges(req.headers.range, size)
      const contentRange = ({ start, end }) => 'bytes ' + start + '-' + end + '/' + size
      if (ranges?.length === 0) {
        res.setHeader('Content-Range', 'bytes */' + size)
        return finish(416)
      }
      const parts = ranges ?? [{ start: 0, end: size - 1 }]
      const boundary = randomUUID()
      const multipart = parts.length > 1
      const prefix = r =>
        multipart
          ? '--' +
            boundary +
            '\r\nContent-Type: ' +
            type +
            '\r\nContent-Range: ' +
            contentRange(r) +
            '\r\n\r\n'
          : ''
      const suffix = multipart ? '\r\n' : ''
      const trailer = multipart ? '--' + boundary + '--\r\n' : ''
      if (multipart) res.setHeader('Content-Type', 'multipart/byteranges; boundary=' + boundary)
      else if (ranges) res.setHeader('Content-Range', contentRange(parts[0]))
      const length = parts.reduce(
        (n, r) => n + prefix(r).length + r.end - r.start + 1 + suffix.length,
        trailer.length,
      )
      res.writeHead(ranges ? 206 : 200, { 'Content-Length': length })
      if (req.method === 'HEAD' || !size) return res.end()
      if (!multipart) return await pipeline(createReadStream(file, parts[0]), res)
      await pipeline(async function* () {
        for (const r of parts) {
          yield prefix(r)
          yield* createReadStream(file, r)
          yield suffix
        }
        yield trailer
      }, res)
    } catch (e) {
      if (!res.headersSent) finish(e.code === 'ENOENT' ? 404 : 500)
      else res.destroy()
    }
  })
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const { values } = parseArgs({
    options: {
      port: { type: 'string', default: '4175' },
      'model-dir': { type: 'string' },
      'toy-dir': { type: 'string' },
    },
  })
  const server = await webgpuServer({
    modelDir: values['model-dir'] || process.env.INKLING_WEBGPU_MODEL_DIR,
    toyDir: values['toy-dir'] || process.env.INKLING_WEBGPU_TOY_DIR,
  })
  server.listen(Number(values.port), '127.0.0.1', () =>
    console.log('Inkling Atlas · http://127.0.0.1:' + server.address().port),
  )
}
