// Test the actual offline file, with all motion enabled. The observer records
// the progress that drove the rendered frame without reaching into the app.
import { launchChrome } from '../scripts/chrome.mjs'
import { webkit } from 'playwright'
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { readFileSync, mkdirSync } from 'node:fs'
import { makeNetwork } from '../src/network.js'
import { fitScale, arrange, prepare } from '../src/unfold.js'
import { readPass, decodeHalf, N, pct, two } from '../src/model.js'

const isWK = process.argv.includes('--webkit')
const fallback = process.argv.includes('--fallback')
const base = pathToFileURL('index.html').href
const browser = isWK
  ? await webkit.launch({ executablePath: process.env.WEBKIT_PATH })
  : await launchChrome(fallback)
const problems = []
const initial = readPass('fox', 4, decodeHalf(readFileSync(new URL('../data/fox.bin', import.meta.url))))
const model = prepare(makeNetwork('model'))
mkdirSync('artifacts', { recursive: true })
let current
async function launch(width, height, mobile = false, reduce = false) {
  const context = await browser.newContext({
    viewport: { width, height },
    hasTouch: mobile,
    isMobile: mobile,
    offline: true,
    reducedMotion: reduce ? 'reduce' : 'no-preference',
  })
  const page = (current = await context.newPage())
  page.on('pageerror', e => problems.push(e.message))
  page.on('console', m => {
    if (m.type() === 'error') problems.push(m.text())
  })
  page.on('request', r => {
    if (!/^(file|data|blob):/.test(r.url())) problems.push(r.url())
  })
  page.setDefaultTimeout(9500)
  await page.goto(base, { timeout: 30000 })
  await page.evaluate(() => document.fonts.ready)
  await page.locator('#viewport[data-unfold="0.0000"]').waitFor()
  await page.evaluate(() => {
    const view = document.querySelector('#viewport')
    window.samples = []
    new MutationObserver(() => {
      const { unfold, layer, context } = view.dataset
      window.samples.push({ distance: +unfold, layer: +layer, context })
    }).observe(view, { attributes: true, attributeFilter: ['data-unfold'] })
  })
  const el = s => page.locator(s)
  const phase = async (name, n) =>
    el('#viewport[data-state="' + name + '"]' + (n ? '[data-layer="' + n + '"]' : '')).waitFor()
  const samples = () => page.evaluate(() => window.samples.splice(0))
  const tip = () => el('#network-hint')
  const canvas = () => el('#network').boundingBox()
  const point = async (n, expanded = 0, zoom = 1, dx = 0, dy = 0) => {
    const rect = await canvas()
    const inner = expanded ? prepare(makeNetwork('layer', expanded)) : null
    arrange(model, inner, expanded || 1, expanded ? 1 : 0, 0)
    const yaw = (expanded ? 0.52 : 0.5) - dx * 0.007,
      pitch = (expanded ? 0.19 : 0.265) + dy * 0.006
    const scale = fitScale(rect.width, rect.height, expanded ? 1 : 0, 0) * zoom
    const { x, y, z } = model.byId.get('layer-' + n).pose
    return [
      rect.x + rect.width / 2 + scale * (Math.cos(yaw) * x - Math.sin(yaw) * z),
      rect.y +
        rect.height / 2 +
        scale * (Math.sin(pitch) * (Math.sin(yaw) * x + Math.cos(yaw) * z) - y * Math.cos(pitch)),
    ]
  }
  async function hover(n, expanded = 0) {
    const [x, y] = await point(n, expanded)
    await page.mouse.move(x, y)
    const id = await tip().getAttribute('data-part')
    assert.equal(id, 'layer-' + n, 'Expected hover on layer ' + n + ' at ' + [x, y] + ' instead saw ' + id)
    const contents = await tip().textContent()
    assert.ok(contents.includes('Visit ' + n + ' / 48'))
    const info = initial.layers[n - 1]
    const rank = info.scores.indexOf(Math.max(...info.scores))
    assert.ok(contents.includes('#' + info.ids[rank] + ' · ' + pct(info.scores[rank])))
  }
  return { page, context, el, point, phase, samples, tip, hover, canvas }
}
function checkMotion(samples, direction = 1) {
  const list = samples.map(o => o.distance)
  const middle = new Set(list.filter(x => x > 0 && x < 1))
  assert.ok(middle.size >= 4, 'Missing intermediate positions ' + JSON.stringify(list))
  assert.ok(
    list.every((x, i) => !i || (x - list[i - 1]) * direction >= 0),
    'Unexpected reversal ' + JSON.stringify(list),
  )
  assert.equal(list.at(-1), direction === 1 ? 1 : 0)
  return middle.size
}
async function cardFits(tip) {
  await tip.evaluate(async el => {
    await Promise.allSettled(el.getAnimations({ subtree: true }).map(a => a.finished))
  })
  const result = await tip.evaluate(el => {
    const view = el.getBoundingClientRect()
    const card = el.querySelector('.tip-card').getBoundingClientRect()
    const pin = el.querySelector('.pin').getBoundingClientRect()
    return {
      fit:
        card.top >= view.top &&
        card.left >= view.left &&
        card.right <= view.right + 1 &&
        card.bottom <= view.bottom + 1,
      clear: pin.bottom < card.top || pin.top > card.bottom || pin.right < card.left || pin.left > card.right,
    }
  })
  assert.ok(
    result.fit && result.clear,
    'The card covers its pin or extends beyond the stage. ' + JSON.stringify(result),
  )
}

async function desktop() {
  const { page, el, phase, hover, samples, tip, point, context } = await launch(1440, 900)
  console.log('Exploring', await el('#network').getAttribute('data-backend'), browser.version())
  const visibleBanks = () => el('.bank-label:visible').allTextContents()
  const key = key => page.keyboard.press(key)
  const click = selector => el(selector).click()
  const wheel = dy => page.mouse.wheel(0, dy)
  await hover(2)
  assert.equal(
    await el('#network-hint .tip-card').evaluate(c => getComputedStyle(c).animationName),
    'tip-fly',
  )
  await cardFits(tip())
  for (let n = 1; n <= N; n++) await hover(n)
  await cardFits(tip())
  console.log('48 of 48 decoder sheets hover with matching trace data')
  // Pin a callout to a sheet that is partially cropped and viewed from the
  // opposite side. The nearest visible spot still has to belong to that sheet.
  await el('[data-action=plus]').click({ clickCount: 7 })
  await page.mouse.move(450, 400)
  await page.mouse.down()
  await page.mouse.move(644, 484, { steps: 5 })
  await page.mouse.up()
  await page.waitForTimeout(750)
  await page.mouse.move(...(await point(20, 0, 1.23 ** 7, 194, 84)))
  assert.equal(await tip().getAttribute('data-part'), 'layer-20')
  await cardFits(tip())
  const cy = +(await el('#network-hint .pin').getAttribute('cy'))
  assert.ok(cy >= 12, 'Pin above the visible portion of the sheet')
  await click('[data-action=resetView]')
  await page.waitForTimeout(800)
  console.log('Rotated, cropped and magnified label passed')
  await hover(20)
  await samples()
  await wheel(-110)
  await phase('opening', 20)
  await wheel(-60)
  await wheel(-30)
  await phase('layer', 20)
  const frames = checkMotion(await samples())
  assert.equal(await el('#layer-alone').getAttribute('aria-checked'), 'false')
  assert.deepEqual(await visibleBanks(), ['01–19', '21–48'])
  assert.equal(await el('#layer-name').textContent(), 'Pass 2 · L08 · Local SWA')
  assert.equal(await tip().isVisible(), false)
  console.log('Wheel in passed through', frames, 'distinct intermediate positions')
  // Every neighboring sheet should remain individually discoverable.
  for (let n = 1; n <= N; n++) if (n !== 20) await hover(n, 20)
  console.log('47 of 47 surrounding sheets remain pickable')
  await hover(32, 20)
  await samples()
  await wheel(-120)
  await phase('layer', 32)
  const transfer = await samples()
  assert.ok(transfer.some(s => s.distance < 0.08))
  assert.ok(transfer.some(s => s.layer === 32 && s.distance > 0.1 && s.distance < 0.9))
  assert.deepEqual(await visibleBanks(), ['01–31', '33–48'])
  await click('#layer-alone')
  await el('#viewport[data-context=single]').waitFor()
  assert.equal(await el('#layer-alone').getAttribute('aria-checked'), 'true')
  assert.equal((await visibleBanks()).length, 0)
  await key('o')
  await el('.bank-label:visible').first().waitFor()
  assert.equal(await el('#layer-alone').getAttribute('aria-checked'), 'false')
  await click('.bank-label[data-part="layer-31"]')
  await phase('layer', 31)
  assert.match(await el('#layer-name').textContent(), /Local SWA/)
  await samples()
  await page.mouse.move(550, 422)
  await wheel(120)
  await phase('model')
  console.log(
    'Retargeting, isolation and zooming back through',
    checkMotion(await samples(), -1),
    'positions passed',
  )
  // Small trackpad events accumulate. A quick reversal folds the same layer
  // back from an intermediate position. It never opens a different sheet.
  await hover(7)
  await samples()
  await el('#network').evaluate(
    (target, [x, y]) => {
      for (let i = 0; i < 7; i++)
        target.dispatchEvent(
          new WheelEvent('wheel', { deltaY: -6, clientX: x, clientY: y, bubbles: true, cancelable: true }),
        )
    },
    await point(7),
  )
  await phase('opening', 7)
  await page.waitForFunction(() => +document.querySelector('#viewport').dataset.unfold > 0.1)
  await wheel(120)
  await phase('model')
  const reversed = await samples()
  assert.ok(reversed.some(s => s.distance > 0.05) && reversed.every(s => s.distance < 1))
  await hover(2)
  await page.mouse.click(...(await point(2)))
  await phase('layer', 2)
  await click('#inspector [data-action=experts]')
  await el('#modal[open]').waitFor()
  assert.equal(await el('#modal .expert-map button').count(), 128)
  await key('Escape')
  await page.mouse.move(45, 200)
  await key('Escape')
  await phase('model')
  await click('[data-action=plus]')
  await phase('layer', 2)
  await click('[data-action=minus]')
  await phase('model')
  await el('#model-title button').focus()
  await key('Tab')
  assert.ok(await el('#network').evaluate(c => document.activeElement === c))
  await key('ArrowRight')
  assert.equal(await tip().getAttribute('data-part'), 'layer-3')
  await key('Enter')
  await phase('layer', 3)
  await key('Escape')
  await phase('model')
  console.log('Trackpad, interrupted motion, layer 2, zoom buttons and keyboard passed')
  await context.close()
}

async function phone() {
  const { page, el, phase, tip, point, context } = await launch(390, 844, true)
  const session = await context.newCDPSession(page)
  const dispatch = (type, points) => session.send('Input.dispatchTouchEvent', { type, touchPoints: points })
  let [x, y] = await point(20)
  const fingers = r => [
    { id: 1, x: x - r, y },
    { id: 2, x: x + r, y },
  ]
  await dispatch('touchStart', [{ x, y }])
  await tip().waitFor()
  await dispatch('touchEnd', [])
  assert.equal(await tip().getAttribute('data-part'), 'layer-20')
  await cardFits(tip())
  await dispatch('touchStart', fingers(31))
  await dispatch('touchMove', fingers(42))
  await dispatch('touchMove', fingers(72))
  await dispatch('touchEnd', [])
  await phase('layer', 20)
  assert.deepEqual(await el('.bank-label:visible').allTextContents(), ['01–19', '21–48'])
  await el('#layer-alone').tap()
  await el('#viewport[data-context=single]').waitFor()
  await el('#layer-alone').tap()
  await el('.bank-label:visible').first().waitFor()
  await dispatch('touchStart', fingers(74))
  await dispatch('touchMove', fingers(41))
  await dispatch('touchEnd', [])
  await phase('model')
  await page.setViewportSize({ width: 320, height: 660 })
  await page.waitForTimeout(140)
  ;[x, y] = await point(9)
  await dispatch('touchStart', [{ x, y }])
  await tip().waitFor()
  await dispatch('touchEnd', [])
  await cardFits(tip())
  await page.touchscreen.tap(x, y)
  await phase('layer', 9)
  for (const width of [320, 375, 390, 568, 768, 1024, 1366, 1920]) {
    await page.setViewportSize({ width, height: width < 400 ? 690 : 840 })
    await page.waitForTimeout(140)
    const valid = await page.evaluate(() => {
      const scope = document.querySelector('#layer-alone').getBoundingClientRect()
      const camera = document.querySelector('.camera').getBoundingClientRect()
      return scope.right <= camera.left && document.documentElement.scrollWidth <= innerWidth + 2
    })
    assert.ok(valid, 'Overlapping zoom controls at ' + width)
  }
  await context.close()
  console.log('Long press, pinch in and out, touch isolation and responsive controls passed')
}

async function reduced() {
  const { page, el, phase, hover, samples, tip, context } = await launch(1280, 800, false, true)
  await hover(48)
  assert.equal(await tip().evaluate(t => t.getAnimations({ subtree: true }).length), 0)
  await samples()
  await page.mouse.wheel(0, -120)
  await phase('layer', 48)
  assert.ok((await samples()).every(s => s.distance === 1))
  assert.deepEqual(await el('.bank-label:visible').allTextContents(), ['01–47'])
  await page.keyboard.press('Escape')
  await phase('model')
  await hover(1)
  await page.mouse.wheel(0, -120)
  await phase('layer', 1)
  assert.deepEqual(await el('.bank-label:visible').allTextContents(), ['02–48'])
  console.log('Reduced motion and endpoint layers passed')
  await context.close()
}

try {
  await desktop()
  if (!isWK && !fallback) await phone()
  await reduced()
  assert.deepEqual(problems, [])
  console.log('All offline zoom interactions passed')
} catch (error) {
  if (current && !current.isClosed()) {
    console.log(
      'View at failure',
      await current.evaluate(() => ({
        ...document.querySelector('#viewport').dataset,
        part: document.querySelector('#network-hint').dataset.part,
      })),
    )
    await current.screenshot({ path: 'artifacts/zoom-failure.png' })
  }
  if (problems.length) console.log('Browser reports', problems)
  throw error
} finally {
  await browser.close()
}
