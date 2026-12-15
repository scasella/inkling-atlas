// Exercise the final file:// document, including offline interaction.
import { launchChrome } from '../scripts/chrome.mjs'
import { webkit } from 'playwright'
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { mkdir, readFile } from 'node:fs/promises'

const isWebkit = process.argv.includes('--webkit')
const fallback = process.argv.includes('--fallback')
const browser = isWebkit
  ? await webkit.launch({ executablePath: process.env.WEBKIT_PATH, timeout: 15000 })
  : await launchChrome(fallback)
const errors = [],
  requests = []
const filename = pathToFileURL('index.html').href
await mkdir('artifacts', { recursive: true })
const context = await browser.newContext({
  viewport: { width: 1366, height: 768 },
  reducedMotion: 'reduce',
  offline: !isWebkit,
})
// WebKit 26.5 treats file:// navigation and File.text() as offline failures.
// Block network transport and keep the zero-request assertion on every browser.
if (isWebkit) await context.route(/^https?:/, route => route.abort('internetdisconnected'))
const page = await context.newPage()
page.setDefaultTimeout(5500)
page.on('pageerror', err => errors.push(err.message))
page.on('console', m => {
  if (m.type() === 'error') errors.push(m.text())
})
page.on('request', r => {
  if (!/^(file|data|blob):/.test(r.url())) requests.push(r.url())
})
const find = s => page.locator(s).first()
const click = async s => find(s).click()
const text = async s => (await find(s).innerText()).trim()
const action = name => click('[data-action="' + name + '"]:visible')
const dismiss = () => click('#modal [data-do=close]')
const popup = async (selector, value) => {
  await click(selector)
  await click('#popover button[data-val="' + value + '"]')
}
const select = (key, value) => find('#modal [data-select="' + key + '"]').selectOption(String(value))
const grab = async name => page.screenshot({ path: 'artifacts/' + name + '.png' })
const problems = []
async function checkLayout(label) {
  const result = await page.evaluate(() => {
    const overflow = []
    for (const s of [
      'html',
      'body',
      '#app',
      '.stage',
      '#explorer',
      '#inspector',
      '#player',
      '.navbar',
      '#parameters',
      '#modal[open] .dialog-body',
      '#popover:not([hidden])',
      '.scale-inner',
    ]) {
      const el = document.querySelector(s)
      if (!el?.clientWidth) continue
      if (el.scrollWidth > el.clientWidth + 2) overflow.push([s, 'width', el.clientWidth, el.scrollWidth])
      if (s === '#inspector' && el.scrollHeight > el.clientHeight + 3)
        overflow.push([s, 'height', el.clientHeight, el.scrollHeight])
    }
    const h = document.querySelector('#inspector').getBoundingClientRect().height
    const budget = innerHeight === 768 ? 505 : innerHeight === 800 ? 540 : Infinity
    if (h > budget) overflow.push(['#inspector', 'height budget', budget, h])
    return overflow
  })
  if (result.length) problems.push({ label, result })
}
try {
  console.log('Testing offline file in', browser.version())
  await page.goto(filename, { timeout: 22000 })
  await page.evaluate(() => document.fonts.ready)
  await find('#network[data-backend]').waitFor()
  assert.equal(await text('.focus-token'), 'fox')
  assert.equal(await text('#engine'), 'Offline replay')
  assert.equal(await find('#inspector [data-run]').isDisabled(), true)
  assert.equal(await page.locator('.lens-strip button').count(), 5)
  if (fallback) assert.equal(await find('#network').getAttribute('data-backend'), 'canvas2d')
  await checkLayout('model1366')
  await action('grid')
  assert.equal(await find('.wave canvas').getAttribute('width'), '48')
  await action('next')
  assert.equal(await text('.focus-token'), 'jump')
  await action('back')
  await action('vector')
  assert.equal(await find('#heat').getAttribute('aria-valuemax'), '2303')
  await select('stage', 97)
  await find('#dim').fill('2303')
  await page.keyboard.press('Tab')
  assert.equal(await text('#coordinate'), '2303')
  await dismiss()
  await action('probs')
  await click('[data-temp="2"]')
  assert.equal(await page.locator('.score-row:not(.score-header,.other)').count(), 10)
  await dismiss()
  await click('.lens-strip [data-visit="30"]')
  await find('#inspector [data-select=layer]').selectOption('24')
  assert.match(await text('#layer-name'), /Pass 2 · L12 · Global Sink/)
  await click('#inspector [data-visit="12"]')
  assert.equal(await page.locator('#inspector [data-hook=msg_scale]').count(), 0)
  await click('#inspector [data-visit="24"]')
  await click('#inspector [data-expert="127"]')
  assert.match(await text('#modal'), /Expert #127/)
  await dismiss()
  for (const [key, selector, count] of [
    ['attention', '[data-head]', 24],
    ['loop', '.jaccard b', 9],
    ['matrices', '#weights', 1],
    ['flow', '.flow-path section', 8],
    ['residual', '.mix-row', 2],
    ['guide', '.tour section', 3],
    ['settings', '[data-toggle]', 2],
  ]) {
    await action(key)
    await find('#modal ' + selector).waitFor()
    assert.equal(await page.locator('#modal ' + selector).count(), count)
    if (key === 'attention') {
      await click('#modal [data-head="23"]')
      await click('#modal [data-open=matrices]')
      await find('#weights').waitFor()
      assert.equal(await find('[name=Head]').inputValue(), '24')
      assert.match(await text('#head-range'), /Head 24 · rows 2944–3071/)
      await click('#modal [data-do=back]')
    }
    if (key === 'matrices') {
      assert.match(await text('#scope-preview'), /7,077,888 weights · affects all 3 visits of L12/)
      for (const region of ['row', 'window', 'head', 'cell', 'matrix']) {
        await find('[name=region]').selectOption(region)
        assert.equal(await find('#weight-map').getAttribute('data-region'), region)
      }
      await find('#tensor').selectOption('layers.11.mlp.switch_mlp.up_proj')
      assert.ok(await find('#expert-id').isDisabled())
      await click('[data-weight-tab="2"]')
      await click('#preset')
      assert.ok(await find('[name=Positive]').inputValue())
    }
    await checkLayout(key)
    await dismiss()
  }
  await click('[data-view=scale]')
  assert.equal(await page.locator('.bits [data-weight]').count(), 192)
  await click('[data-phys="11"]')
  assert.equal(await page.locator('.bits .selected-layer').count(), 8)
  await click('[data-log="1"]')
  assert.equal(await find('[data-log="1"]').getAttribute('aria-pressed'), 'true')
  await click('[data-weight="layers.11.self_attn.q_proj"]')
  await find('#weights').waitFor()
  await dismiss()
  await click('[data-view=model]')
  for (const id of ['nhop', 'math', 'drift', 'fox']) await popup('[data-popup=examples]', id)
  await popup('[data-popup=examples]', 'local-record')
  await find('#record-file').setInputFiles({
    name: 'test.inkling.json',
    mimeType: 'application/json',
    buffer: Buffer.from(
      JSON.stringify({
        ...JSON.parse(await readFile('data/fox.json')),
        values: (await readFile('data/fox.bin')).toString('base64'),
      }),
    ),
  })
  await find('#modal').waitFor({ state: 'hidden' })
  await action('play')
  for (const [width, height] of [
    [1440, 900],
    [1280, 800],
    [1024, 768],
    [768, 920],
    [390, 844],
    [320, 680],
  ]) {
    await page.setViewportSize({ width, height })
    for (const view of ['model', 'layer', 'scale']) {
      await click('[data-view=' + view + ']')
      if (view === 'layer') await find('#inspector [data-select=layer]').selectOption('24')
      await page.waitForTimeout(150)
      await checkLayout(view + width)
      if (view === 'layer') {
        assert.equal(await page.locator('#inspector .adjust').count(), 4)
        await action('loop')
        await checkLayout('loop over layer ' + width)
        await dismiss()
      }
      if (view === 'scale' && width >= 1024)
        assert.deepEqual(
          await page
            .locator('.bits button')
            .evaluateAll(buttons => buttons.filter(b => b.scrollWidth > b.clientWidth + 1).map(b => b.title)),
          [],
        )
    }
    await action('loop')
    await checkLayout('loop' + width)
    await dismiss()
  }
  assert.deepEqual(errors, [])
  assert.deepEqual(requests, [])
  assert.deepEqual(problems, [])
  console.log('Offline explorer passed')
} catch (error) {
  await grab('browser-failure')
  throw error
} finally {
  await browser.close()
}
