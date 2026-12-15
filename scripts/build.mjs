import { deflateRawSync } from 'node:zlib'
import { build } from 'esbuild'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { join, resolve } from 'node:path'

async function compileAssets() {
  const common = { bundle: true, minify: true, write: false, target: 'es2022', legalComments: 'inline' }
  const worker = await build({ ...common, entryPoints: ['src/webgpu/opfs_worker.js'], format: 'iife' })
  const [js, css, template] = await Promise.all([
    build({
      ...common,
      entryPoints: ['src/main.js'],
      format: 'iife',
      treeShaking: true,
      loader: { '.wgsl': 'text' },
      define: { OPFS_WORKER_CODE: JSON.stringify(worker.outputFiles[0].text) },
    }),
    build({
      ...common,
      stdin: {
        contents: '@import "./src/style.css"; @import "./src/responsive.css";',
        resolveDir: process.cwd(),
        loader: 'css',
      },
      loader: { '.woff2': 'dataurl' },
    }),
    readFile('src/index.html', 'utf8'),
  ])
  const licenses = []
  for (const name of [
    'three',
    'fflate',
    'lucide',
    '@fontsource-variable/inter',
    '@fontsource-variable/space-grotesk',
    '@fontsource/ibm-plex-mono',
  ]) {
    licenses.push(name + '\n\n' + (await readFile('node_modules/' + name + '/LICENSE', 'utf8')))
  }
  licenses.push(
    'Thinking Machines Lab · Inkling-2-Mini · GT-MLX 3-bit · Apache 2.0\n' +
      (await readFile('data/LICENSE-INKLING.txt', 'utf8')),
  )
  const manifest = JSON.parse(await readFile('scripts/examples.json', 'utf8'))
  const compressed = await Promise.all(
    ['crops', ...Object.keys(manifest)].map(async id => {
      // Separate the FP16 sign/exponent bytes from the less compressible
      // mantissas. The interleaved bit patterns are restored exactly on read.
      const raw = await readFile('data/' + id + '.bin')
      const planar = Buffer.alloc(raw.length)
      for (let i = 0; i < raw.length / 2; i++) {
        planar[i] = raw[i * 2]
        planar[i + raw.length / 2] = raw[i * 2 + 1]
      }
      return [id, deflateRawSync(planar, { level: 6 })]
    }),
  )
  return { js: js.outputFiles[0].text, css: css.outputFiles[0].text, template, licenses, compressed }
}

export async function bundle() {
  const { js, css, template, licenses, compressed } = await compileAssets()
  const binaries = compressed.map(
    ([id, data]) =>
      `<script type="application/octet-stream" id="bin-${id}">${data.toString('base64')}</script>`,
  )
  const content = template
    .replace('/* STYLES */', () => css)
    .replace('/* JS */', () => js.replace(/<\/script/gi, '<\\/script'))
    .replace(
      '<!-- BINARY -->',
      () =>
        binaries.join('\n') +
        '\n<script type="text/plain" id="licenses">\n' +
        licenses.join('\n\n') +
        '\n</script>',
    )
  await writeFile('index.html', content)
  console.log('Built offline index.html (' + (Buffer.byteLength(content) / 1e6).toFixed(2) + ' MB)')
}

export async function bundleWeb(outDir) {
  const dir = resolve(outDir)
  const { js, css, template, licenses, compressed } = await compileAssets()
  await mkdir(join(dir, 'bins'), { recursive: true })
  await Promise.all([
    writeFile(join(dir, 'app.css'), css),
    writeFile(join(dir, 'app.js'), js),
    ...compressed.map(([id, data]) => writeFile(join(dir, 'bins', id + '.z'), data)),
  ])
  const boot = `(async () => {
  const bins = (globalThis.__ATLAS_BINS__ = {});
  await Promise.all(['crops', 'fox'].map(async id => {
    const res = await fetch('bins/' + id + '.z');
    if (!res.ok) throw new Error('Failed to load ' + id + ' (' + res.status + ')');
    bins[id] = new Uint8Array(await res.arrayBuffer());
  }));
  const el = document.createElement('script');
  el.src = 'app.js';
  document.body.appendChild(el);
})().catch(err => {
  const node = document.getElementById('error');
  if (node) { node.textContent = err.message; node.hidden = false; }
  console.error(err);
});`
  const html = template
    .replace(
      /<style>\s*\/\* STYLES \*\/\s*<\/style>/,
      () => '<link rel="preload" href="app.js" as="script" />\n    <link rel="stylesheet" href="app.css" />',
    )
    .replace('/* JS */', () => boot)
    .replace(
      '<!-- BINARY -->',
      () => '<script type="text/plain" id="licenses">\n' + licenses.join('\n\n') + '\n</script>',
    )
  await writeFile(join(dir, 'index.html'), html)
  console.log(
    'Built web bundle in ' +
      dir +
      ' (index.html ' +
      (Buffer.byteLength(html) / 1e3).toFixed(1) +
      ' KB, app.js ' +
      (Buffer.byteLength(js) / 1e6).toFixed(2) +
      ' MB, app.css ' +
      (Buffer.byteLength(css) / 1e3).toFixed(1) +
      ' KB)',
  )
}

if (fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const idx = process.argv.indexOf('--web-dir')
  if (idx !== -1 && process.argv[idx + 1]) await bundleWeb(process.argv[idx + 1])
  else await bundle()
}
