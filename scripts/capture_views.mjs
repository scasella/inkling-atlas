import { parseArgs } from 'node:util'
import { mkdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import { launchChrome } from './chrome.mjs'
import assert from 'node:assert/strict'

const {
  values: { url, out },
} = parseArgs({
  options: {
    url: { type: 'string', default: 'http://127.0.0.1:4174' },
    out: { type: 'string', default: 'artifacts/inkling' },
  },
})
const origin = new URL(url)
if (origin.hostname !== '127.0.0.1' || origin.protocol !== 'http:')
  throw Error('Use the local Inkling Atlas server.')
await mkdir(out, { recursive: true })
const browser = await launchChrome()
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 1,
    reducedMotion: 'reduce',
  })
  const errors = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('response', res => {
    if (res.status() >= 400) errors.push(res.status() + ' ' + res.url())
  })
  page.setDefaultTimeout(90000)
  const click = selector => page.locator(selector).click()
  const close = () => click('#modal [data-do=close]')
  const ready = async () => {
    await page.waitForSelector('#engine.connected[data-pending=false]')
    await page.waitForFunction(() => document.querySelector('#engine').textContent !== 'Running…')
  }
  async function clearCaptureEdits() {
    if (await page.locator('#modal[open]').count()) await close()
    if (await page.locator('#edits.warm').count()) {
      await click('#edits')
      await click('#modal [data-clear]')
      await ready()
      await close()
    }
  }
  async function shot(name) {
    await page.mouse.move(2, 2)
    await page.evaluate(() => document.fonts.ready)
    await page.waitForTimeout(400)
    const layout = await page.evaluate(() => {
      const el =
        document.querySelector('#modal[open] .dialog-body') ??
        document.querySelector('#explorer:not([hidden]) #inspector') ??
        document.querySelector('#parameters')
      const inspector = document.querySelector('#inspector')
      return {
        inspectorOverflow: inspector.scrollHeight - inspector.clientHeight,
        inspectorHeight: inspector.getBoundingClientRect().height,
        page: document.documentElement.scrollWidth - innerWidth,
        overflow: el.scrollWidth - el.clientWidth,
        scroll: el.scrollHeight - el.clientHeight,
      }
    })
    console.log(name, layout)
    await page.screenshot({ path: resolve(out, name + '.png'), animations: 'disabled' })
    assert.ok(layout.page <= 2 && layout.overflow <= 2, 'Unexpected horizontal overflow in ' + name)
    assert.equal(layout.inspectorOverflow, 0, 'Inspector overflow in ' + name)
    if (name === '11_neuron_inspector') assert.equal(layout.scroll, 0, 'Expert modal overflow')
    if (name === '10_laptop_1280') assert.ok(layout.inspectorHeight <= 540)
    assert.deepEqual(errors, [])
  }
  await page.goto(origin.href)
  await ready()
  const session = await page.locator('meta[name=local-recorder]').getAttribute('content')
  const status = await (
    await page.request.get(origin.origin + '/api/status', { headers: { 'X-Atlas-Session': session } })
  ).json()
  assert.ok(
    !status.active_weight_edits.length &&
      status.loop_passes === 3 &&
      Object.values(status.hooks).every(g => !Object.keys(g).length),
    'Use a clean server for capture. Existing edits have been preserved.',
  )
  // Use the runtime's own tokenization for the edits, including in mock mode.
  await click('#inspector [data-run]')
  await ready()
  await shot('01_model_overview')
  await click('[data-view=layer]')
  await page.locator('#inspector [data-select=layer]').selectOption('24')
  await page.waitForSelector('#viewport[data-state=layer][data-layer="24"]')
  assert.match(await page.locator('#layer-name').innerText(), /Pass 2 · L12 · Global Sink/)
  await shot('02_layer_unfolded')
  try {
    await click('#inspector button[data-hook=msg_scale]')
    await ready()
    await click('#inspector .routed >> nth=0')
    await click('#modal [data-hook=ban]')
    await ready()
    await close()
    await click('[data-view=model]')
    await click('[data-diff="1"]')
    await page.waitForSelector('.diff-row')
    await page.waitForSelector('#divergence-strip [aria-current][data-visit="24"]')
    assert.equal(await page.locator('#divergence-strip button').count(), 48)
    assert.equal(await page.locator('#divergence-strip .incision[data-visit="24"]').count(), 1)
    assert.ok(
      await page
        .locator('#divergence-strip button')
        .evaluateAll(bars => bars.slice(24).some(b => parseFloat(b.style.getPropertyValue('--height')) > 3)),
      'No downstream divergence',
    )
    await shot('03_surgery_diff')
  } finally {
    await clearCaptureEdits()
  }
  await click('nav [data-action=loop]')
  await shot('04_loop_lab')
  await close()
  await click('[data-view=layer]')
  await click('#inspector [data-action=attention]')
  await shot('05_attention_sinks')
  await close()
  await click('nav [data-action=matrices]')
  await page.waitForSelector('#weights')
  await shot('06_weight_editor')
  await close()
  await click('[data-view=scale]')
  await click('[data-log="1"]')
  await shot('07_parameters')
  await click('[data-weight="layers.11.self_attn.q_proj"]')
  await click('[data-weight-tab="2"]')
  await page.waitForSelector('#weights')
  await click('#preset')
  assert.ok(await page.locator('[name=Positive]').inputValue())
  await shot('08_leace_tab')
  await close()
  await click('[data-view=layer]')
  await page.locator('#inspector [data-select=layer]').selectOption('24')
  await page.waitForSelector('#viewport[data-state=layer][data-layer="24"]')
  await click('#inspector [data-action=experts]')
  assert.equal(await page.locator('#modal .expert-map button').count(), 128)
  await page.waitForSelector('.neuron-editor')
  await shot('09_experts_modal')
  await close()
  await page.setViewportSize({ width: 1280, height: 800 })
  assert.equal(await page.locator('#inspector .adjust').count(), 4)
  await shot('10_laptop_1280')
  await page.setViewportSize({ width: 1440, height: 900 })
  try {
    await click('#inspector [data-expert="95"]')
    if (!(await page.locator('#modal .expert-map [data-expert="95"].routed').count())) {
      await click('#modal [data-hook=pin]')
      await ready()
    }
    await page.fill('[data-neuron-jump]', '412')
    await page.press('[data-neuron-jump]', 'Enter')
    await click('[data-ablate="412"]')
    await ready()
    await page.waitForSelector('tr.edited [data-ablate="412"][aria-pressed=true]')
    await shot('11_neuron_inspector')
    await click('.neuron-editor [data-region=col]')
    await page.waitForSelector('#weight-map[data-region=col]')
    assert.equal(await page.inputValue('#expert-id'), '95')
    assert.match(await page.innerText('#scope-preview'), /Neuron #412 output vector/)
    await shot('12_weight_down_col')
  } finally {
    await clearCaptureEdits()
  }
} finally {
  await browser.close()
}
