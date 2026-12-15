import { strict as assert } from 'node:assert'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { readFile } from 'node:fs/promises'
import { createInterface } from 'node:readline'
import { parseArgs } from 'node:util'
import { pathToFileURL } from 'node:url'
import { chromium } from 'playwright'
import { build } from 'esbuild'
import { decodeRecipe } from '../src/share.js'
import { examples } from '../src/model.js'

const { values } = parseArgs({
  options: { 'toy-dir': { type: 'string' }, 'full-model-dir': { type: 'string' } },
})
const toy = values['toy-dir'] || process.env.INKLING_WEBGPU_TOY_DIR
const full = values['full-model-dir']
if (!toy) throw Error('Supply --toy-dir or INKLING_WEBGPU_TOY_DIR')
const args = ['scripts/webgpu-serve.mjs', '--port', '0', '--toy-dir', toy]
if (full) args.push('--model-dir', full)
const child = spawn(process.execPath, args, { stdio: ['ignore', 'pipe', 'inherit'] })
const lines = createInterface(child.stdout)
let browser, page
const errors = []
const click = selector => page.click(selector)
const close = () => click('#modal .close')
const text = selector => page.innerText(selector)
const settle = () =>
  page.waitForFunction(() =>
    document.querySelector('#engine.connected[data-pending=false]')?.textContent.startsWith('WebGPU'),
  )
const menu = async () => {
  await click('[data-popup=examples]')
  await click('[data-val=local-record]')
}
async function recording() {
  await menu()
  const [file] = await Promise.all([page.waitForEvent('download'), click('#export-record')])
  const rec = JSON.parse(await readFile(await file.path(), 'utf8'))
  assert.equal(rec.format, 'inkling-atlas-v1')
  await close()
  return rec
}
async function compact(label) {
  for (const [width, height, budget] of [
    [1366, 768, 505],
    [1280, 800, 540],
    [1024, 768, 505],
  ]) {
    await page.setViewportSize({ width, height })
    const size = await page
      .locator('#inspector')
      .evaluate(el => [
        el.getBoundingClientRect().height,
        el.scrollHeight - el.clientHeight,
        el.scrollWidth - el.clientWidth,
        document.documentElement.scrollWidth - innerWidth,
      ])
    console.log('Inspector', label, width, height, ...size)
    assert.ok(
      size[0] > 0 && size[0] <= budget && size.slice(1).every(x => x === 0),
      label + ' ' + width + ' ' + size,
    )
  }
}
async function layout() {
  for (const [width, height] of [
    [1440, 900],
    [1280, 800],
  ]) {
    await page.setViewportSize({ width, height })
    const overflow = await page
      .locator('.dialog-body')
      .evaluate(el => [
        el.scrollWidth - el.clientWidth,
        el.scrollHeight - el.clientHeight,
        document.documentElement.scrollWidth - innerWidth,
        document.documentElement.scrollHeight - innerHeight,
      ])
    assert.deepEqual(overflow, [0, 0, 0, 0], 'Modal overflow at ' + width)
  }
}
async function revert() {
  await click('#modal [data-revert="0"]')
  await page.waitForFunction(() => document.querySelector('#edits').textContent === '0 edits')
  await settle()
}
async function edited(op) {
  await page.waitForFunction(op => document.querySelector('#patch-result')?.textContent.includes(op), op)
  await settle()
}
async function guided(id) {
  await click('[data-popup=examples]')
  await click('[data-val=experiments]')
  assert.equal(await page.locator('[data-experiment]').count(), 4)
  assert.equal(await page.getAttribute('[data-tab="3"]', 'aria-pressed'), 'true')
  await click('[data-experiment="' + id + '"]')
}

async function offlineRecipe() {
  await page.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: async text => (window.copied = text) },
    })
  })
  await guided('leace-sycophancy')
  await page.waitForSelector('[data-weight-tab="2"][aria-pressed=true]')
  assert.match(await page.inputValue('[name=Positive]'), /chief architect/)
  await close()
  await guided('neuron-dla')
  assert.equal(await page.inputValue('#modal [data-select=layer]'), '24')
  assert.equal(await page.inputValue('[data-neuron-sort]'), 'contrib')
  assert.equal(await page.locator('.recorded-neurons tbody tr').count(), 24)
  await close()
  await guided('loop-depth')
  await page.waitForSelector('.jaccard')
  await close()
  await guided('msg-block')
  await page.waitForSelector('#modal', { state: 'hidden' })
  assert.equal(await page.getAttribute('[data-diff="1"]', 'aria-pressed'), 'true')
  await compact('offline preview')
  await click('#edits')
  await click('[data-share]')
  await page.waitForFunction(() => document.querySelector('[data-share]').textContent === 'Copied link')
  const hash = new URL(await page.evaluate(() => window.copied)).hash
  const recipe = decodeRecipe(hash)
  assert.equal(recipe.hooks.visits[23].msg_scale, 0)
  assert.equal(recipe.prompt, examples.nhop.prompt)
  await page.goto(pathToFileURL('index.html').href + hash)
  await page.reload()
  assert.equal(await page.evaluate(() => window.probes), 0)
  await click('#edits')
  assert.match(await text('.shared-recipe'), /Shared recipe ready/)
  assert.equal(await page.isDisabled('[data-apply-recipe]'), true)
  await close()
  await click('#engine')
  assert.ok(await page.isDisabled('[data-gpu-preset=toy]'))
  assert.match(await text('.shared-recipe'), /Shared recipe ready/)
  await close()
  console.log('Offline experiment previews, shared recipe', hash.length, 'characters, zero adapter probes')
  return hash
}

async function cancelLoad() {
  for (const [key, repo] of [
    ['base', 'Inkling-2-Mini-Base-GT-VQ4D-WebGPU'],
    ['instruct', 'Inkling-2-Mini-GT-VQ4D-WebGPU'],
  ]) {
    await click('[data-gpu-preset=' + key + ']')
    assert.equal(await page.inputValue('#gpu-repo'), 'scasella91/' + repo)
    assert.equal(await page.inputValue('#gpu-source'), 'hf')
    assert.equal(await page.inputValue('#gpu-mode'), 'hot_lru')
    assert.equal(await page.inputValue('#gpu-kv'), 'gtkv_4bit_so4')
    assert.equal(await page.getAttribute('[data-gpu-preset=' + key + ']', 'aria-pressed'), 'true')
  }
  await click('[data-gpu-preset=toy]')
  assert.equal(await page.inputValue('#gpu-kv'), 'fp32_exact')
  assert.equal(await page.inputValue('#gpu-source'), 'toy')
  await page.check('#gpu-opfs')
  // Stall the worker after the embed shard has committed, with an open partial file.
  const context = page.context()
  const pattern = '**/dense_core.safetensors'
  let release
  const blocked = new Promise(resolve => (release = resolve))
  await context.route(pattern, async route => {
    await blocked
    await route.continue().catch(() => {})
  })
  const shards = () =>
    page.evaluate(async () => {
      const root = await navigator.storage.getDirectory()
      const files = []
      for await (const dir of (await root.getDirectoryHandle('inkling2_gt_vq4d')).values())
        for await (const entry of dir.values()) files.push(entry.name)
      return files
    })
  try {
    const request = context.waitForEvent('request', r => r.url().endsWith('dense_core.safetensors'))
    await click('#gpu-load')
    await request
    const during = await shards()
    assert.ok(during.some(k => k.startsWith('dense_core.')))
    await click('#gpu-cancel')
    await page.waitForFunction(() => document.querySelector('#gpu-status').textContent === 'Load canceled.')
    await page.waitForSelector('#gpu-load:enabled')
    const after = await shards()
    assert.deepEqual(after, ['embed_cpu.safetensors'])
    assert.equal(await text('#gpu-memory'), 'No WebGPU buffers')
    console.log('Canceled worker load', during, 'retained', after)
  } finally {
    release()
    await context.unroute(pattern)
  }
}

async function liveExperiments(hash) {
  await page.evaluate(hash => (location.hash = hash), hash)
  await page.waitForSelector('#edits.recipe-ready')
  await click('#engine')
  await click('[data-apply-recipe]')
  await page.waitForSelector('#modal', { state: 'hidden' })
  await settle()
  assert.equal(await page.inputValue('#prompt'), examples.nhop.prompt)
  assert.equal(await text('#edits'), '1 edit')
  await click('#edits')
  const [file] = await Promise.all([page.waitForEvent('download'), click('[data-delta]')])
  const delta = JSON.parse(await readFile(await file.path(), 'utf8'))
  assert.equal(delta.hooks.visits[23].msg_scale, 0)
  assert.ok(delta.baseline.choices.length && delta.edited.metrics.kl_vs_baseline > 0)
  await click('#modal [data-clear]')
  await settle()
  await close()
  await click('[data-chat-mode="1"]')
  await settle()
  const rec = await recording()
  assert.ok(rec.chat_mode && rec.prompt === examples.nhop.prompt)
  await click('[data-chat-mode="0"]')
  await settle()
  await guided('loop-depth')
  await page.waitForSelector('.jaccard')
  assert.equal(await page.locator('.lens-strip button').count(), 8)
  await close()
  await guided('neuron-dla')
  await page.waitForSelector('.neuron-editor')
  assert.equal(await page.inputValue('[data-neuron-sort]'), 'dla_abs')
  await click('[data-score-experts]')
  await page.waitForSelector('.routes .dla')
  assert.equal(await page.locator('.routes .dla').count(), 4)
  await close()
  await click('#inspector [data-action=loop]')
  await click('[data-open=patching]')
  await click('#patch-run')
  await click('#patch-cancel')
  await page.waitForFunction(() => document.querySelector('#patch-status').textContent === 'Sweep canceled.')
  await page.selectOption('#patch-sweep [name=component]', 'msg')
  await page.selectOption('#patch-sweep [name=stride]', '2')
  await click('#patch-run')
  await page.waitForSelector('[data-patch-visit]')
  assert.equal(await page.locator('[data-patch-visit]').count(), 12)
  await click('[data-patch-visit="24"]')
  assert.match(await text('#patch-detail'), /Visit 25.*Δlogit diff.*P\(target\).*Top-1/s)
  await click('#patch-detail [data-jump]')
  assert.equal(await page.inputValue('#inspector [data-select=layer]'), '25')
  await click('[data-view=model]')
  console.log('Shared recipe applied, delta exported, chat, live experiments, DLA and sweep UI passed')
}

async function ui(hash) {
  await compact('offline')
  await click('#engine')
  await page.waitForSelector('#gpu-load:enabled')
  await layout()
  await cancelLoad()
  await page.selectOption('#gpu-source', 'toy')
  await page.selectOption('#gpu-mode', 'hot_lru')
  await page.check('#gpu-opfs')
  await layout()
  await click('#gpu-load')
  await settle()
  assert.equal(await text('#engine'), 'WebGPU · Toy 48-pass')
  await page.waitForSelector('#gpu-parity:enabled')
  await click('#gpu-parity')
  await page.waitForFunction(() => /Passed|Mismatch/.test(document.querySelector('#gpu-status').textContent))
  assert.match(await text('#gpu-status'), /Passed.*16\/16/)
  console.log('UI', await text('#gpu-status'), await text('#gpu-cache-summary'))
  await layout()
  await close()
  await liveExperiments(hash)
  await page.fill('#prompt', 'The quick brown fox')
  await click('#inspector [data-run]')
  await settle()
  await page.waitForFunction(
    () =>
      document.querySelector('.focus-token').textContent === 'fox' &&
      document.querySelector('.token-meta').textContent !== 'ID 32329',
  )
  const clean = await recording()
  assert.equal(clean.layer_indices.length, 48)
  assert.ok(clean.metrics.elapsed_ms < 5000)
  console.log('Toy live trace', clean.metrics.elapsed_ms, 'ms')
  await compact('clean')
  for (const depth of [2, 3, 4, 3]) {
    const old = Number(await text('#inspector .stepper b'))
    await click('#inspector [data-depth="' + Math.sign(depth - old) + '"]')
    await settle()
    assert.equal(await page.locator('.lens-strip button').count(), depth + 2)
    assert.equal((await recording()).layer_indices.length, 12 * depth + 12)
  }
  await click('[data-view=layer]')
  await page.selectOption('#inspector [data-select=layer]', '24')
  await click('#inspector button[data-hook=msg_scale]')
  await settle()
  await click('#inspector [data-action=attention]')
  await page.locator('#modal input[data-hook=sink_bias]').evaluate(el => {
    el.value = '4'
    el.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await settle()
  await close()
  await page.locator('#inspector .routed').first().click()
  await page.waitForSelector('.neuron-editor')
  await click('#modal [data-hook=ban]')
  await settle()
  await close()
  await click('[data-view=model]')
  await click('[data-diff="1"]')
  assert.equal(await page.locator('#divergence-strip button').count(), 48)
  const altered = await recording()
  assert.ok(altered.metrics.kl_vs_baseline > 0)
  assert.ok(altered.metrics.visit_divergence.slice(24).some(x => x > 0))
  assert.deepEqual(altered.steps.at(-1).visit_meta[23].msg_norms, [0, 0, 0, 0])
  console.log('Causal Diff KL', altered.metrics.kl_vs_baseline)
  await compact('edited')
  await click('#inspector [data-clear]')
  await settle()
  await click('[data-view=layer]')
  await page.selectOption('#inspector [data-select=layer]', '24')
  await page.locator('#inspector .routed').first().click()
  await page.waitForSelector('.neuron-editor')
  await page.selectOption('[data-neuron-sort]', 'contrib')
  await page.waitForSelector('.neuron-editor')
  const n = await page.locator('tr[aria-selected]').getAttribute('data-neuron')
  assert.ok(Number(n) < 64)
  await click('[data-ablate="' + n + '"]')
  await settle()
  await page.waitForSelector('tr.edited [aria-pressed=true]')
  await page.fill('.neuron-editor [name=clamp]', '2.5')
  await click('.neuron-editor .run')
  await settle()
  assert.match(await text('tr.edited'), /2\.500/)
  await click('[data-reset-neurons]')
  await settle()
  await page.waitForSelector('.neuron-editor')
  assert.equal(await page.locator('tr.edited').count(), 0)
  const down = async () => Number(await text('.neuron-values span:nth-child(4) b'))
  const before = await down()
  assert.ok(before > 0)
  await click('.neuron-editor [data-region=col]')
  await page.waitForSelector('#weight-map[data-region=col]')
  assert.equal(await text('#patch [value=zero]'), 'Zero col ' + n)
  await click('#patch [value=zero]')
  await edited('zero_slice')
  await click('#modal [data-do=back]')
  assert.equal(await down(), 0)
  await click('.neuron-editor [data-region=col]')
  await revert()
  await click('#modal [data-do=back]')
  assert.equal(await down(), before)
  await close()
  const restored = await recording()
  assert.equal(restored.metrics.kl_vs_baseline, 0)
  assert.equal(restored.values === clean.values, true, 'Weight revert must restore every trace byte')
  console.log('Restored Down norm', before, 'KL', restored.metrics.kl_vs_baseline)
  await click('nav [data-action=matrices]')
  await page.waitForSelector('#weights')
  await page.selectOption('[name=region]', 'row')
  await click('#patch [value=zero]')
  await edited('zero_slice')
  assert.match(await text('#cell-address'), /0\.000/)
  await revert()
  await click('[data-weight-tab="1"]')
  await page.waitForSelector('#patch fieldset:enabled')
  await page.fill('#patch [name=cell]', '0.75')
  await click('#patch .run')
  await edited('set_cells')
  assert.match(await text('#cell-address'), /0\.750/)
  await close()
  await click('#edits')
  const [recipe] = await Promise.all([page.waitForEvent('download'), click('#modal [data-export]')])
  const json = JSON.parse(await readFile(await recipe.path(), 'utf8'))
  assert.equal(json.weight_edits[0].op, 'set_cells')
  await revert()
  await page.setInputFiles('#recipe-file', await recipe.path())
  await page.waitForFunction(() => document.querySelector('#edits').textContent.includes('1 edit'))
  await settle()
  await revert()
  await close()
  await click('nav [data-action=matrices]')
  await click('[data-weight-tab="2"]')
  await page.waitForSelector('#patch fieldset:enabled')
  await page.fill('[name=Positive]', 'yes\ntruth')
  await page.fill('[name=Negative]', 'no\nfalse')
  await click('#patch .run')
  await edited('max_cov_residual')
  const receipt = await text('#patch-result')
  assert.ok(Number(receipt.match(/= ([\d.e+-]+)/)[1]) < 1e-12)
  console.log(receipt)
  await revert()
  await close()
  await menu()
  await page.fill('#prefix', 'My own prompt')
  await page.selectOption('#length', '2')
  await click('#capture button')
  await page.waitForSelector('#modal', { state: 'hidden' })
  const rec = await recording()
  assert.equal(rec.steps.length, rec.count + 2)
  assert.equal(rec.prompt, 'My own prompt')
  await click('#engine')
  await click('#gpu-disconnect')
  await page.waitForSelector('#gpu-clear:enabled')
  assert.equal(await text('#engine'), 'Offline replay')
  await click('#gpu-clear')
  await page.waitForFunction(() =>
    document.querySelector('#gpu-cache-summary').textContent.startsWith('0 files'),
  )
  await close()
  console.log('WebGPU controls, recording, recipe, layout and disconnect passed')
}

async function projections() {
  const result = await page.evaluate(async () => {
    const a = new atlasTest.WebGPUAtlasBackend()
    try {
      await a.connect({ source: 'toy', runtimeMode: 'hot_lru', kvMode: 'fp32_exact', useOpfs: false })
      const e = a.engine,
        s = e.scratch,
        lab = e.weights
      const modes = new Set()
      let worst = 0
      const check = async (m, layer, expert) => {
        const dense = expert == null
        const t = lab.target(m.mp, expert)
        const x = Float32Array.from({ length: m.K }, (_, i) => Math.sin(i * 0.31) * 0.15)
        const w = await lab.rows(t)
        const y = Float64Array.from({ length: m.N }, (_, i) =>
          x.reduce((sum, v, j) => sum + v * w[i * m.K + j], 0),
        )
        e.device.queue.writeBuffer(s.x, 0, x)
        const encoder = e.device.createCommandEncoder()
        e.slab.reset()
        const pass = encoder.beginComputePass()
        e._encR128(pass, s.x, s.xRot, m.K)
        if (dense) e._encQuantDense(pass, m, s.xRot, s.logits, s.x)
        else {
          const slot = t.hot ? layer.hotSlotOfExpert[expert] : layer.coldIdxOfExpert[expert]
          if (!t.hot) await e._stageColdBatchIntoLRU(layer, [slot])
          const prefix = t.hot ? 'hot' : 'cold'
          e.device.queue.writeBuffer(s.hotSlots, 0, Int32Array.of(t.hot ? slot : layer.lruSlotOfCold[slot]))
          e._dispatch(
            pass,
            'vq4d_qmv_moe_lru:main',
            [m.K, m.N, m[prefix + 'ModeId'], m.blockSize, 0, 1, 0, 0],
            [
              s.xRot,
              m[prefix + 'W'],
              m[prefix + 'U8'],
              m[prefix + 'Rs'],
              e.codebooksGPU[t.mode],
              s.hotSlots,
              s.logits,
            ],
            Math.ceil(m.N / 8),
            1,
          )
        }
        pass.end()
        e.slab.flush()
        e.device.queue.submit([encoder.finish()])
        const [raw] = await e.readBuffers([[s.logits, 0, m.N * 4]])
        const actual = new Float32Array(raw.buffer)
        worst = Math.max(worst, ...actual.map((v, i) => Math.abs(v - y[i])))
        modes.add(t.mode)
      }
      for (const layer of e.layers) {
        for (const m of Object.values(layer.attn)) if (m?.mp && !modes.has(m.mode)) await check(m)
        for (const m of Object.values(layer.moe)) {
          for (const [i, id] of [layer.hotSlotOfExpert, layer.coldIdxOfExpert].entries()) {
            if (!layer.idx || !modes.has(i ? m.coldMode : m.hotMode))
              await check(
                m,
                layer,
                id.findIndex(slot => slot === 2),
              )
          }
        }
      }
      e.resetCaches()
      const clean = await e.forwardToken(7, { captureTrace: true, captureInputs: true })
      const base = clean.trace.visits[0]
      const banned = base.ids[0]
      const pinned = base.router.findIndex((_, i) => !base.ids.includes(i))
      const trace = async hooks => {
        e.resetCaches()
        return await e.forwardToken(7, { captureTrace: true, captureInputs: true, hooks: { visits: hooks } })
      }
      const test = await trace({
        0: {
          sink_bias: 4,
          head_scales: { 0: 0 },
          route_temp: 0.8,
          ban_experts: [banned],
          pin_experts: [banned, pinned],
          steering_coords: { 3: 2 },
        },
        1: { skip: true, steering_coords: { 0: 42 } },
        23: { msg_bank_mid_weight: 0.25, msg_channel_scales: { k: 0 }, forget_scale: 0, gain_scale: 0 },
      })
      const [v, skip] = test.trace.visits
      const message = test.trace.visits[23]
      if (v.ids.includes(banned) || !v.ids.includes(pinned) || !(v.sinks[0] > base.sinks[0]))
        throw Error('Routing or sink hook failed')
      if (!skip.state.every((x, i) => x === v.state[i])) throw Error('Skip failed')
      if (test.inputs['layers.0.self_attn.o_proj'][0].slice(0, 64).some(Boolean))
        throw Error('Head scale failed')
      if (
        message.msg_norms[1] !== 0 ||
        message.msg_bank_weights.some(([m]) => m !== 0.25) ||
        [...message.msg_forget, ...message.msg_gain, ...message.msg_overwrite].some(Boolean)
      )
        throw Error('Controller hooks failed')
      const neutral = await trace({
        0: {
          neuron_edits: { [banned]: { 0: { scale: 1 } } },
          attn_scale: 1,
          moe_scale: 1,
          expert_scales: { [banned]: 1 },
        },
      })
      if (!neutral.trace.output.every((x, i) => x === clean.trace.output[i]))
        throw Error('Identity changed output')
      for (const [hook, value] of Object.entries({
        moe_scale: 0,
        attn_scale: 0,
        neuron_edits: { [banned]: { 0: { clamp: 20 } } },
        expert_scales: { [banned]: 0 },
      })) {
        const edited = await trace({ 0: { [hook]: value } })
        if (edited.trace.visits[0].state.every((x, i) => x === base.state[i]))
          throw Error(hook + ' did not change state')
      }
      const native = await a.request('run', { prompt: 'abc', loop_passes: 9 })
      if (native.recording.layer_indices.length !== 120) throw Error('Loop depth')
      // Verify full_gpu also runs L=9 (120 visits) with hooks without overflowing UniformSlab.
      const fg = new atlasTest.WebGPUAtlasBackend()
      try {
        await fg.connect({ source: 'toy', runtimeMode: 'full_gpu', kvMode: 'fp32_exact', useOpfs: false })
        const fgRun = await fg.request('run', {
          prompt: 'abc',
          loop_passes: 9,
          hooks: { visits: { 0: { head_scales: { 0: 0.5 }, sink_bias: 1 }, 23: { msg_scale: 0 } } },
        })
        if (fgRun.recording.layer_indices.length !== 120) throw Error('full_gpu L=9 loop depth')
      } finally {
        await fg.dispose()
      }
      const inspect = (expert_id, sort_by) =>
        a.request('neurons/inspect', { visit: 0, token_idx: 0, expert_id, sort_by, query: 63, top_k: 3 })
      const active = a.lastTrace.neurons[0][0].ids
      for (const sort of ['abs_hidden', 'hidden', 'neg_hidden', 'contrib', 'index']) {
        const [hot, idle] = await Promise.all([
          inspect(active[0], sort),
          inspect(
            base.router.findIndex((_, i) => !active.includes(i)),
            sort,
          ),
        ])
        if (!hot.is_routed || idle.is_routed || !idle.neurons.some(n => n.index === 63))
          throw Error('Idle expert inspection')
      }
      const editedKeys = [
        'message_queries',
        'layers.0.self_attn.sink_proj',
        'layers.0.mlp.gate_weight',
        'embed_tokens',
        'lm_head',
      ]
      for (const key of editedKeys) {
        const before = await a.request('tensor/inspect', { key })
        await a.request('weight/edit', { key, op: 'set_cells', cells: [[0, 0, 1]] })
        const after = await a.request('tensor/inspect', { key })
        if (!after.is_edited || after.values[0][0] !== 1) throw Error(key + ' cell edit')
        await a.request('weight/revert', { key })
        const reverted = await a.request('tensor/inspect', { key })
        if (JSON.stringify(before) !== JSON.stringify(reverted)) throw Error(key + ' incomplete rollback')
      }
      return { worst, modes: [...modes].sort(), errors: e.shaderErrors }
    } finally {
      await a.dispose()
    }
  })
  console.log('CPU vs GPU projections', result)
  assert.ok(result.worst < 1e-5)
  assert.deepEqual(result.modes, ['sc3', 'sc4', 'vq5', 'vq6', 'vq8'])
  assert.deepEqual(result.errors, [])
}

// Executed only in the browser test harness, alongside the shipped adapter.
async function verifyInterpretability(backend) {
  const e = backend.engine
  const toy = backend.toy
  const prompt = toy ? 'A B C D' : 'Hello'
  const { recording } = await backend.request('run', { prompt, chat_mode: true })
  const encoded = backend.tokenize(prompt, true).ids
  const raw = backend.tokenize(prompt).ids
  if (
    !recording.chat_mode ||
    recording.prompt !== prompt ||
    recording.count !== encoded.length ||
    (toy ? encoded.length !== raw.length : encoded.length <= raw.length)
  )
    throw Error('Chat template')
  const trace = backend.lastTrace
  const token_idx = encoded.length - 1,
    visit = 47
  const expert_id = trace.neurons[token_idx][visit].ids[0]
  const choices = recording.steps.at(-1).choices
  const query = {
    visit,
    token_idx,
    expert_id,
    top_k: e.textCfg.intermediate_size,
    sort_by: 'dla_abs',
    foil_id: choices[1][0],
    include_experts: true,
  }
  const scores = await backend.request('neurons/inspect', query)
  const neuron = scores.neurons[0]
  const sum = scores.neurons.reduce((n, x) => n + x.dla, 0)
  const sumError = Math.abs(sum - scores.expert_dla)
  if (
    !(
      sumError < 1e-8 &&
      scores.neurons.length === query.top_k &&
      scores.target_id === choices[0][0] &&
      scores.expert_dla_all.length === e.textCfg.num_experts_per_tok &&
      scores.expert_dla_all[0].dla === scores.expert_dla
    )
  )
    throw Error('DLA total mismatch')

  // Independently ablate the neuron in the last GPU MoE. Read the combined
  // vector on each side, undo route_scale and apply the frozen linear readout.
  const D = e.textCfg.hidden_size,
    lab = e.weights
  const combined = async () => {
    const [buf] = await e.readBuffers([[e.scratch.mlpCombined, 0, D * 4]])
    return new Float32Array(buf.buffer)
  }
  const before = await combined()
  const head = lab.target('lm_head')
  const row = id => lab.rows(head, id, id + 1)
  const pos = await row(scores.target_id),
    neg = await row(scores.foil_id),
    gamma = await lab.rows(lab.target('norm'))
  const forward = async (ids, hooks = {}) => {
    e.resetCaches()
    for (const id of ids.slice(0, -1)) await e.forwardToken(id, { computeLogits: false })
    return (await e.forwardToken(ids.at(-1), { returnFullLogits: true, hooks })).fullLogits
  }
  await forward(encoded, {
    visits: { [visit]: { neuron_edits: { [expert_id]: { [neuron.index]: { scale: 0 } } } } },
  })
  const after = await combined()
  let directShift = 0
  for (let i = 0; i < D; i++) directShift += (before[i] - after[i]) * (pos[i] - neg[i]) * gamma[i]
  directShift /= e.textCfg.route_scale * trace.preNormRms[token_idx]
  const ablationError = Math.abs(directShift - neuron.dla)
  if (!(Math.abs(neuron.dla) > 1e-9 && ablationError < 1e-5))
    throw Error('Direct ablation ' + JSON.stringify({ neuron, directShift, ablationError }))

  const params = {
    clean_prompt: 'The Eiffel Tower is in',
    corrupt_prompt: 'The Colosseum is in',
    stride: toy ? 1 : 2,
  }
  const ids = backend.tokenize(params.corrupt_prompt).ids
  const fresh = await forward(ids)
  e.resetCaches()
  for (const id of ids.slice(0, -1)) await e.forwardToken(id, { computeLogits: false })
  const snapshot = e.snapshotPrefix(e._getScheduleForPasses(3))
  await e.forwardToken(ids.at(-1), { hooks: { visits: { 0: { skip: true } } } })
  snapshot.restore()
  const restored = (await e.forwardToken(ids.at(-1), { returnFullLogits: true })).fullLogits
  snapshot.dispose()
  const prefixError = fresh.reduce((n, x, i) => Math.max(n, Math.abs(x - restored[i])), 0)
  if (!(prefixError <= 1e-5)) throw Error('Prefix restore mismatch ' + prefixError)
  const sweeps = []
  for (const component of toy ? ['resid', 'msg', 'attn', 'mlp'] : ['resid']) {
    const progress = []
    const t = performance.now()
    let forwards = 0
    const fn = e.forwardToken
    e.forwardToken = function (...args) {
      forwards++
      return fn.apply(this, args)
    }
    const r = await backend.request('patch/sweep', { ...params, component }, (done, total) =>
      progress.push([done, total]),
    )
    e.forwardToken = fn
    const expected = (component === 'msg' ? 24 : 48) / params.stride
    if (
      r.visits.length !== expected ||
      progress.length !== expected + 1 ||
      progress.some(([n, m], i) => n !== i || m !== expected) ||
      forwards !== backend.tokenize(params.clean_prompt).ids.length + ids.length + expected
    )
      throw Error('Sweep progress or repeated prefix')
    const base = fresh[r.target_id] - fresh[r.foil_id]
    if (Math.abs(base - r.corrupt_logit_diff) > 1e-5) throw Error('Corrupt reference')
    const denom = r.clean_logit_diff - base
    for (const item of r.visits) {
      const recovery = Math.abs(denom) > 1e-6 ? (item.logit_diff - base) / denom : 0
      if (
        !(Math.abs(recovery - item.recovery) < 1e-5 && item.prob_target >= 0 && item.top1_prob <= 1) ||
        item.visit % params.stride ||
        (component === 'msg' && (item.visit < 18 || item.visit >= 42))
      )
        throw Error('Recovery mismatch')
    }
    const best = r.visits.reduce((a, b) => (a.recovery > b.recovery ? a : b))
    if (!(best.recovery > 0)) throw Error('No recovery for ' + component + ' ' + JSON.stringify(best))
    sweeps.push({
      component,
      count: r.visits.length,
      forwards,
      elapsedMs: performance.now() - t,
      clean: r.clean_logit_diff,
      corrupt: base,
      target: r.target_text,
      foil: r.foil_text,
      best,
    })
  }
  if (toy) {
    const cancel = new AbortController()
    const bytes = e.gpuBytes.total
    try {
      await backend.request(
        'patch/sweep',
        params,
        n => {
          if (n === 2) cancel.abort()
        },
        cancel.signal,
      )
      throw Error('Sweep ignored cancel')
    } catch (err) {
      if (err.name !== 'AbortError') throw err
    }
    if (e.gpuBytes.total !== bytes || backend.lastTrace !== trace)
      throw Error('Sweep leaked buffers or replaced trace')
  }
  return {
    adapter: e.adapter.info.vendor,
    architecture: e.adapter.info.architecture,
    rawTokens: raw.length,
    chatTokens: encoded.length,
    expert_id,
    expertDla: scores.expert_dla,
    experts: scores.expert_dla_all.length,
    neuron: neuron.index,
    dla: neuron.dla,
    sumError,
    directShift,
    ablationError,
    prefixError,
    sweeps,
  }
}

async function toyInterpretability() {
  const report = await page.evaluate(async () => {
    const backend = new atlasTest.WebGPUAtlasBackend()
    try {
      await backend.connect({ source: 'toy', runtimeMode: 'hot_lru', kvMode: 'fp32_exact', useOpfs: false })
      return await window.verifyInterpretability(backend)
    } finally {
      await backend.dispose()
    }
  })
  console.log('Toy interpretability', JSON.stringify(report))
  if (process.platform === 'darwin' && process.arch === 'arm64') assert.equal(report.adapter, 'apple')
}

async function fullSmoke() {
  const report = await page.evaluate(async () => {
    const backend = new atlasTest.WebGPUAtlasBackend()
    try {
      const status = await backend.connect({
        source: 'local',
        runtimeMode: 'hot_lru',
        kvMode: 'gtkv_4bit_so4',
        useOpfs: false,
      })
      const prompt = 'The quick brown fox jumps over the lazy'
      const run = hooks => backend.request('run', { prompt, tokens: 0, loop_passes: 3, hooks })
      const a = await run({})
      const visit = 23,
        token_idx = a.recording.count - 1
      const route = backend.lastTrace.neurons[token_idx][visit]
      const expert_id = route.ids[0]
      const query = { visit, token_idx, expert_id, top_k: 5, sort_by: 'contrib' }
      const inspect = await backend.request('neurons/inspect', query)
      const neuron = inspect.neurons[0]
      const key = 'layers.11.mlp.switch_mlp.down_proj'
      await backend.request('weight/edit', {
        op: 'zero_slice',
        key,
        expert_id,
        col_start: neuron.index,
        col_end: neuron.index + 1,
      })
      const zero = await backend.request('neurons/inspect', { ...query, query: neuron.index })
      const edited = await run({})
      const hooked = await run({ visits: { 23: { msg_scale: 0, ban_experts: [expert_id] } } })
      await backend.request('weight/revert', { all: true })
      const reverted = await run({ visits: { 0: { attn_scale: 1 } } })
      const interpretation = await window.verifyInterpretability(backend)
      const current = await backend.request('status')
      const vocab = await backend.request('tensor/inspect', { key: 'lm_head', rows: 2, cols: 8 })
      return {
        interpretation,
        toy: status.toy,
        shards: status.memory.total_shards_loaded,
        loadedGiB: status.memory.active_webgpu_buffer_gib,
        activeGiB: current.memory.active_webgpu_buffer_gib,
        prediction: a.recording.steps.at(-1).choices[0],
        width: inspect.width,
        expert_id,
        neuron: neuron.index,
        down: neuron.down_norm,
        after: zero.neurons.find(n => n.index === neuron.index).down_norm,
        editKL: edited.metrics.kl_vs_baseline,
        hookKL: hooked.metrics.kl_vs_baseline,
        restored: reverted.recording.values === a.recording.values,
        revertKL: reverted.metrics.kl_vs_baseline,
        vocabNorm: vocab.stats.l2_norm,
        shaderErrors: current.memory.shader_errors,
      }
    } finally {
      await backend.dispose()
    }
  })
  console.log('26.4B smoke', JSON.stringify(report))
  assert.ok(!report.toy && report.shards === 35 && report.activeGiB <= 2.85 && report.shaderErrors === 0)
  assert.equal(report.prediction[1].trim(), 'dog')
  if (process.platform === 'darwin' && process.arch === 'arm64')
    assert.equal(report.interpretation.adapter, 'apple')
  assert.ok(
    report.width === 1152 && report.down > 0 && report.after === 0 && report.editKL > 0 && report.hookKL > 0,
  )
  assert.ok(
    report.restored && report.revertKL === 0 && report.vocabNorm > 0 && Number.isFinite(report.vocabNorm),
  )
}

async function backendTests() {
  // Load a separate test entry using the same inlined worker and WGSL as the
  // shipped artifact. No test surface or global engine is exposed in Atlas.
  const common = { bundle: true, write: false, format: 'iife', minify: true }
  const worker = await build({ ...common, entryPoints: ['src/webgpu/opfs_worker.js'] })
  const harness = await build({
    ...common,
    entryPoints: ['src/webgpu/adapter.js'],
    globalName: 'atlasTest',
    loader: { '.wgsl': 'text' },
    define: { OPFS_WORKER_CODE: JSON.stringify(worker.outputFiles[0].text) },
  })
  await page.addScriptTag({ content: harness.outputFiles[0].text })
  await page.addScriptTag({ content: 'window.verifyInterpretability=' + verifyInterpretability.toString() })
  let gtkvTokens
  for (const runtimeMode of ['hot_lru', 'full_gpu'])
    for (const config of [
      { kvMode: 'fp32_exact' },
      { kvMode: 'gtkv_4bit_so4' },
      ...(runtimeMode === 'full_gpu' ? [{ kvMode: 'fp32_exact', useSubgroups: false }] : []),
    ]) {
      const reports = await page.evaluate(
        async ({ runtimeMode, config }) => {
          const backend = new atlasTest.WebGPUAtlasBackend()
          try {
            const status = await backend.connect({
              source: 'toy',
              runtimeMode,
              ...config,
              useOpfs: runtimeMode === 'hot_lru',
            })
            if (
              runtimeMode === 'hot_lru' &&
              (!status.memory.opfs_worker_active || status.memory.opfs_persisted_shards !== 4)
            )
              throw Error('OPFS worker failed')
            const e = backend.engine
            const forward = e.forwardToken.bind(e)
            const reference = [],
              tokens = []
            let compared = 0
            e.forwardToken = async (token, opts) => {
              const result = await forward(token, opts)
              if (result.fullLogits) {
                if (!opts.captureTrace) {
                  reference.push(result.fullLogits)
                  tokens.push(result.nextToken)
                } else {
                  const row = reference[compared++]
                  if (!result.fullLogits.every((x, i) => Number.isFinite(x) && x === row[i]))
                    throw Error('Instrumentation changed logits')
                }
              }
              if (opts.captureTrace) {
                const { visits, pass_lens } = result.trace
                if (visits.length !== 48 || pass_lens.length !== 5) throw Error('Incomplete telemetry')
                for (const v of visits) {
                  if (Math.abs(v.scores.reduce((a, b) => a + b, 0) - 1) > 1e-5)
                    throw Error('Unnormalized router')
                  const t = v.attn_weights.length / v.sinks.length
                  for (let h = 0; h < v.sinks.length; h++) {
                    const mass = v.attn_weights.slice(h * t, h * t + t).reduce((a, b) => a + b, v.sinks[h])
                    if (!(Math.abs(1 - mass) < 1e-5)) throw Error('Attention mass ' + mass)
                  }
                }
              }
              return result
            }
            const normal = await backend.runToyParityTest()
            const traced = await backend.runToyParityTest(null, { captureTrace: true })
            if (compared !== 16) throw Error('Missing instrumented steps')
            const errors = [...e.shaderErrors]
            return { normal, traced, errors, subgroups: e.useSubgroups, tokens }
          } finally {
            await backend.dispose()
          }
        },
        { runtimeMode, config },
      )
      console.log(JSON.stringify(reports))
      assert.deepEqual(reports.errors, [])
      if (config.kvMode === 'gtkv_4bit_so4') {
        // Golden logits in toy_parity_model pair only with fp32_exact (same as Wave 20 Studio).
        // Verify 0 WGSL errors, exact clean === traced logits, and 16/16 hot_lru === full_gpu match.
        assert.equal(reports.normal.matched, reports.traced.matched)
        gtkvTokens ??= reports.tokens
        assert.deepEqual(reports.tokens, gtkvTokens)
      } else {
        for (const r of [reports.normal, reports.traced])
          assert.ok(r.passed && r.matched === 16 && r.maxLogitDiff != null && r.maxLogitDiff < 0.015)
      }
    }
}

try {
  const started = await Promise.race([
    once(lines, 'line').then(([line]) => line),
    once(child, 'exit').then(() => {
      throw Error('Range server failed')
    }),
  ])
  const origin = new URL(started.match(/http:\/\/127\.0\.0\.1:\d+/)[0]).origin
  browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist'],
  })
  page = await browser.newPage({ reducedMotion: 'reduce', viewport: { width: 1440, height: 900 } })
  page.setDefaultTimeout(15000)
  page.on('console', msg => {
    if (msg.type() === 'error') errors.push(msg.text())
  })
  page.on('pageerror', err => errors.push(err.message))
  const requests = []
  page.on('request', r => {
    if (r.url().startsWith('http')) requests.push(r.url())
  })
  await page.addInitScript(() => {
    window.probes = 0
    window.validation = []
    if (navigator.gpu) {
      const orig = GPU.prototype.requestAdapter
      GPU.prototype.requestAdapter = function (...args) {
        window.probes++
        return orig.apply(this, args)
      }
      const device = GPUAdapter.prototype.requestDevice
      GPUAdapter.prototype.requestDevice = async function (...args) {
        const d = await device.apply(this, args)
        d.addEventListener('uncapturederror', e => window.validation.push(e.error.message))
        return d
      }
    }
  })
  await page.goto(pathToFileURL('index.html').href)
  assert.equal(await page.evaluate(() => window.probes), 0)
  await click('#engine')
  await layout()
  await close()
  const hash = await offlineRecipe()
  assert.deepEqual(requests, [])
  await page.goto(origin)
  await page.evaluate(() => document.fonts.ready)
  assert.equal(await page.evaluate(() => window.probes), 0)
  assert.deepEqual(requests, [origin + '/'])
  await ui(hash)
  await backendTests()
  await projections()
  await toyInterpretability()
  const mobile = await page.evaluate(async () => {
    const a = new atlasTest.WebGPUAtlasBackend()
    try {
      const s = await a.connect({
        source: 'toy',
        runtimeMode: 'iphone_8gb',
        kvMode: 'fp32_exact',
        useOpfs: true,
      })
      const { recording } = await a.request('run', { prompt: 'one two three', loop_passes: 1 })
      const lab = a.engine.weights
      const t = lab.target('layers.0.mlp.switch_mlp.down_proj', 0)
      const slice = await lab.rows(t, 0, 1)
      const memory = (await a.request('status')).memory
      return [
        s.memory.opfs_shard_hits,
        recording.layer_indices.length,
        slice.every(Number.isFinite),
        memory.worker_batch_reads > 0,
      ]
    } finally {
      await a.dispose()
    }
  })
  assert.deepEqual(mobile, [4, 24, true, true])
  if (full) await fullSmoke()
  assert.ok(requests.every(r => r.startsWith(origin + '/') && !r.endsWith('.wgsl') && !r.endsWith('.js')))
  assert.deepEqual(await page.evaluate(() => window.validation), [])
  assert.deepEqual(errors, [])
} catch (error) {
  console.error(
    errors,
    await page
      ?.evaluate(() => [
        document.querySelector('#engine')?.textContent,
        ...Array.from(
          document.querySelectorAll('#error,#dialog-error,#gpu-status,#record-status,#patch-result'),
          el => el.textContent,
        ),
        window.validation,
      ])
      .catch(() => {}),
  )
  await page?.screenshot({ path: '/tmp/inkling-webgpu-failure.png' }).catch(() => {})
  throw error
} finally {
  await browser?.close()
  lines.close()
  child.kill()
}
