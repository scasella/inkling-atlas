import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { createInterface } from 'node:readline'
import { pathToFileURL } from 'node:url'
import { launchChrome } from '../scripts/chrome.mjs'
import { readFile } from 'node:fs/promises'

const args = ['scripts/live.py', '--port', '0']
if (process.argv.includes('--mock')) args.push('--mock')
else if (process.env.INKLING_MODEL) args.push('--model', process.env.INKLING_MODEL)
const child = spawn('python3', args, { stdio: ['ignore', 'pipe', 'inherit'] })
const lines = createInterface(child.stdout)
let browser
try {
  const started = await Promise.race([
    once(lines, 'line').then(([s]) => s),
    once(child, 'exit').then(() => {
      throw new Error('The optional recorder failed to start')
    }),
  ])
  const url = new URL(started.match(/http:\/\/127\.0\.0\.1:\d+/)[0])
  const errors = []
  const origin = url.origin
  browser = await launchChrome()
  const page = await browser.newPage({ reducedMotion: 'reduce' })
  page.on('pageerror', e => errors.push(e.message))
  page.on('console', m => {
    if (m.type() === 'error') errors.push(m.text())
  })
  page.on('request', r => {
    if (r.url().startsWith('http') && new URL(r.url()).origin !== origin) errors.push(r.url())
  })
  page.setDefaultTimeout(10000)
  const menu = async () => {
    await page.click('[data-popup=examples]')
    await page.click('[data-val=local-record]')
  }
  await page.goto(url.href)
  const settled = () =>
    page.waitForFunction(
      () =>
        document.querySelector('#engine.connected[data-pending=false]')?.textContent &&
        document.querySelector('#engine').textContent !== 'Running…',
      null,
      { timeout: 90000 },
    )
  await settled()
  const compact = async view => {
    for (const [width, height, budget] of [
      [1366, 768, 505],
      [1280, 800, 540],
      [1024, 768, 505],
    ]) {
      await page.setViewportSize({ width, height })
      const size = await page.locator('#inspector').evaluate(el => ({
        height: el.getBoundingClientRect().height,
        overflow: el.scrollHeight - el.clientHeight,
        width: el.scrollWidth - el.clientWidth,
      }))
      console.log('Inspector', view, width, height, JSON.stringify(size))
      assert.ok(
        size.height > 0 && size.height <= budget && !size.overflow && !size.width,
        `${view} ${width} ${JSON.stringify(size)}`,
      )
    }
  }
  await page.evaluate(() => document.fonts.ready)
  await compact('clean model')
  if (process.argv.includes('--mock')) {
    await page.click('[data-chat-mode="1"]')
    await settled()
    assert.equal(await page.inputValue('#prompt'), 'The quick brown fox')
    await page.click('[data-chat-mode="0"]')
    await settled()
    await page.click('#edits')
    await page.click('[data-open=patching]')
    await page.selectOption('[name=pair]', '2')
    assert.equal(await page.inputValue('[name=clean_prompt]'), '17 + 25 =')
    await page.click('#patch-run')
    await page.waitForSelector('[data-patch-visit]')
    assert.equal(await page.locator('.patch-row').count(), 5)
    assert.equal(await page.locator('[data-patch-visit]').count(), 48)
    assert.equal(await page.innerText('#patch-status'), '48 / 48 visits')
    await page.click('#modal .close')
  }
  await page.click('[data-view=layer]')
  await page.selectOption('#inspector [data-select=layer]', '24')
  await compact('layer')
  await page.click('#inspector button[data-hook=msg_scale]')
  await settled()
  await page.locator('#inspector .routed').first().click()
  await page.waitForSelector('.neuron-editor')
  for (const [width, height] of [
    [1440, 900],
    [1280, 800],
  ]) {
    await page.setViewportSize({ width, height })
    const overflow = await page
      .locator('#modal .dialog-body')
      .evaluate(el => [
        el.scrollWidth - el.clientWidth,
        el.scrollHeight - el.clientHeight,
        document.documentElement.scrollWidth - innerWidth,
        document.documentElement.scrollHeight - innerHeight,
      ])
    assert.deepEqual(overflow, [0, 0, 0, 0], `Expert modal overflow at ${width}×${height}`)
  }
  const expert = await page.locator('.expert-map:not(.mini) [aria-pressed=true]').getAttribute('data-expert')
  await page.selectOption('[data-neuron-sort]', 'dla_abs')
  await page.waitForSelector('[data-dla-target]')
  const foil = await page.locator('[data-dla-target] option').nth(1).getAttribute('value')
  await page.selectOption('[data-dla-foil]', foil)
  await page.waitForSelector('.neuron-editor')
  await page.selectOption('[data-dla-target]', foil)
  await page.waitForSelector('[data-expert-dla] .dla')
  assert.match(await page.innerText('[data-expert-dla]'), /0\.0000/)
  await page.selectOption('[data-dla-foil]', '')
  await page.click('[data-score-experts]')
  await page.waitForSelector('.routes .dla')
  assert.equal(await page.locator('.routes .dla').count(), 8)
  assert.equal(await page.locator('.neuron-values b').count(), 5)
  const overflow = await page
    .locator('.dialog-body')
    .evaluate(el => [el.scrollWidth - el.clientWidth, el.scrollHeight - el.clientHeight])
  assert.deepEqual(overflow, [0, 0])
  await page.selectOption('[data-neuron-sort]', 'contrib')
  await page.fill('[data-neuron-jump]', '412')
  await page.press('[data-neuron-jump]', 'Enter')
  await page.waitForSelector('tr[data-neuron="412"][aria-selected]')
  await page.click('[data-ablate="412"]')
  await settled()
  await page.waitForSelector('tr.edited [data-ablate="412"][aria-pressed=true]')
  assert.match(await page.innerText('tr[data-neuron="412"]'), /→.*0\.000/)
  await page.click('.neuron-editor [data-region=col]')
  await page.waitForSelector('#weight-map[data-region=col]')
  assert.equal(await page.inputValue('#tensor'), 'layers.11.mlp.switch_mlp.down_proj')
  assert.equal(await page.inputValue('#expert-id'), expert)
  assert.equal(await page.inputValue('[name=region]'), 'col')
  assert.match(await page.innerText('#scope-preview'), /2,304 weights · Neuron #412 output vector/)
  assert.equal(await page.innerText('#patch [value=zero]'), 'Zero col 412')
  assert.equal(await page.innerText('#patch [type=submit]'), 'Scale col 412')
  const band = await page.locator('#weight-map .heat-wrap').evaluate(el => {
    const style = getComputedStyle(el, '::before')
    return [parseFloat(style.width) / el.clientWidth, parseFloat(style.height) / el.clientHeight]
  })
  assert.ok(Math.abs(band[0] - 1 / 16) < 0.001 && Math.abs(band[1] - 1) < 0.001)
  const patch = page.waitForRequest(r => r.url().endsWith('/api/weight/edit'))
  await page.click('#patch [value=zero]')
  assert.deepEqual((await patch).postDataJSON(), {
    key: 'layers.11.mlp.switch_mlp.down_proj',
    expert_id: +expert,
    op: 'zero_slice',
    col_start: 412,
    col_end: 413,
  })
  await page.waitForSelector('#modal [data-revert="0"]')
  await settled()
  await page.click('#modal [data-revert="0"]')
  await page.waitForSelector('#modal [data-revert="0"]', { state: 'detached' })
  await settled()
  await page.click('#modal [data-do=back]')
  await page.fill('.neuron-editor [name=clamp]', '2.5')
  await page.click('.neuron-editor .run')
  await settled()
  await page.waitForSelector('tr.edited [data-ablate="412"][aria-pressed=false]')
  assert.match(await page.innerText('tr[data-neuron="412"]'), /→.*2\.500/)
  await page.click('.neuron-editor [data-region=row]')
  await page.waitForSelector('#weight-map[data-region=row]')
  assert.match(await page.innerText('#scope-preview'), /Neuron #412 input row/)
  await page.click('#modal [data-do=back]')
  await page.click('[data-reset-neurons]')
  await settled()
  await page.waitForSelector('.neuron-editor')
  assert.equal(await page.locator('tr.edited').count(), 0)
  await page.click('#modal [data-hook=ban]')
  await settled()
  await page.click('#modal [data-do=close]')
  await page.click('[data-view=model]')
  await page.click('[data-diff="1"]')
  assert.equal(await page.locator('.diff-row').count(), 4)
  assert.match(await page.innerText('#edits'), /2 edits/)
  await compact('edited model')
  assert.equal(await page.locator('#divergence-strip button').count(), 48)
  await page.click('#divergence-strip [data-visit="25"]')
  assert.equal(await page.locator('#inspector [data-select=layer]').inputValue(), '25')
  await page.click('#divergence-strip [data-visit="24"]')
  await compact('edited layer')
  await page.click('nav [data-action=matrices]')
  await page.waitForSelector('#weights')
  await compact('layer under weight lab')
  await page.selectOption('[name=region]', 'head')
  await page.selectOption('[name=Head]', '24')
  assert.match(await page.innerText('#head-range'), /Head 24 · rows 2944–3071/)
  assert.match(await page.innerText('#scope-preview'), /294,912 weights/)
  await page.selectOption('[name=region]', 'row')
  await page.click('#patch [value=zero]')
  await page.waitForFunction(() =>
    document.querySelector('#patch-result')?.textContent.includes('zero_slice'),
  )
  await settled()
  assert.match(await page.innerText('#weight-prediction'), /Final KL/)
  await page.click('#modal [data-revert="0"]')
  await page.waitForFunction(() => document.querySelector('#edits').textContent === '2 edits')
  await settled()
  await page.click('#modal [data-do=close]')
  await page.click('#edits')
  await page.click('#modal [data-clear]')
  await page.waitForFunction(() => document.querySelector('#edits').textContent === '0 edits')
  await settled()
  await page.click('#modal [data-do=close]')
  assert.equal(await page.innerText('#edits'), '0 edits')
  await menu()
  assert.ok(await page.isVisible('#capture'))
  await page.fill('#prefix', 'The capital of Japan is')
  await page.selectOption('#length', '2')
  await page.click('#capture button')
  await page.waitForFunction(
    () => !document.querySelector('#modal').open || document.querySelector('#record-status.failure'),
    null,
    { timeout: 90000 },
  )
  if (await page.isVisible('#record-status.failure'))
    throw new Error(await page.innerText('#record-status.failure'))
  await page.click('#player .play')
  await page.keyboard.press('End')
  const completion = await page.innerText('#announce')
  console.log('Recorded locally:', completion)
  assert.ok(completion.startsWith('The capital of Japan is') && completion.length > 23)
  await menu()
  const [file] = await Promise.all([page.waitForEvent('download'), page.click('#export-record')])
  const copy = await readFile(await file.path())
  assert.equal(JSON.parse(copy.toString()).format, 'inkling-atlas-v1')
  await page.goto(pathToFileURL('index.html').href)
  await menu()
  assert.ok(!(await page.isVisible('#capture')))
  await page.setInputFiles('#record-file', {
    name: file.suggestedFilename(),
    mimeType: 'application/json',
    buffer: copy,
  })
  await page.waitForSelector('#modal', { state: 'hidden' })
  await page.keyboard.press('End')
  assert.equal(await page.innerText('#announce'), completion)
  console.log('Offline replay matched after export and import.')
  await menu()
  await page.setInputFiles('#record-file', {
    name: 'bad.json',
    mimeType: 'application/json',
    buffer: Buffer.from('{"steps":[]}'),
  })
  await page.waitForSelector('#record-status.failure')
  assert.match(await page.innerText('#record-status'), /compatible/)
  assert.deepEqual(errors, [])
} finally {
  if (browser) await browser.close()
  lines.close()
  if (child.exitCode === null) {
    const stopped = once(child, 'exit')
    child.kill('SIGTERM')
    await stopped
  }
}
