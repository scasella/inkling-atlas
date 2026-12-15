import { icon } from './icons.js'
import { clean, esc, matrixCrop, num, pct, projectionKeys, visitInfo, two } from './model.js'
import { attachHeat, csv, download, go, heatmap, miniStat, signed, tokenSelect } from './probes.js'

// A complete dot product, including every partial sum, uses the same rounded
// inputs a reader can inspect and export. No fitted or invented numbers.
export function measureRow(pass, layer, kind, data) {
  const info = pass.layers[layer - 1]
  const isHead = kind === 'output'
  const key = projectionKeys(layer)[kind]
  const row = isHead ? pass.winningRow : matrixCrop(key + '[0]', visitInfo(layer, pass), data).values
  const input = isHead ? pass.output : kind === 'query' ? info.attention : info.moe
  const terms = Float64Array.from(row, (w, i) => w * input[i])
  const sums = new Float64Array(terms.length)
  let largest = 0,
    total = 0,
    positive = 0,
    negative = 0
  terms.forEach((value, i) => {
    sums[i] = total += value
    if (value > 0) positive += value
    else negative += value
    if (Math.abs(value) > Math.abs(terms[largest])) largest = i
  })
  return { input, row, terms, sums, total, positive, negative, largest }
}

export function mathPanel({ pass, frame, ex, layer }, opt) {
  const kind = opt.product || 'output'
  const { input, row, terms, sums, largest, total, positive, negative } = measureRow(pass, layer, kind)
  const [id, txt, , actual] = pass.choices[0]
  const info = pass.layers[layer - 1]
  const descriptions = {
    output: {
      title: 'Next-token logit',
      input: 'Final vector',
      label: '“' + esc(clean(txt)) + '”',
      score: actual.toFixed(4),
      text: `Multiply each of the 2,304 values in the final vector for <b>${esc(clean(pass.text))}</b> by the matching weight in the output row for <b>${esc(clean(txt))}</b>, sum every product, and apply the softcap 30 tanh(sum / 30). The model repeats this dot product for every vocabulary slot.`,
      reference: miniStat('Original logit', actual.toFixed(4), 'var(--gold)'),
      note: `The replayed capped logit is ${(30 * Math.tanh(total / 30)).toFixed(4)} (small differences come from 16-bit rounding).`,
    },
    query: {
      title: 'Query · L' + two(visitInfo(layer, pass).phys + 1),
      input: 'Attention input',
      label: 'Query 0',
      score: total.toFixed(4),
      text: 'Row 0 of q_proj multiplies the attention input to produce a single query coordinate before QK normalization.',
      reference: miniStat('Largest term', signed(terms[largest], 4), 'var(--gold)'),
      note: 'Recomputed directly from the bundled weight row; full attention repeats this across all query coordinates.',
    },
    router: {
      title: 'Router · L' + two(visitInfo(layer, pass).phys + 1),
      input: 'Expert input',
      label: 'Expert #0',
      score: info.router[0].toFixed(4),
      text: `Each router row scores one of the 128 experts. Row 0 scores Expert #0, ranking ${1 + info.router.filter(v => v > info.router[0]).length} of 128 by sigmoid score—so the router ${info.ids.includes(0) ? 'selected' : 'skipped'} it for this token.`,
      reference: miniStat('Router sigmoid', info.router[0].toFixed(4), 'var(--gold)'),
      note: 'Applying sigmoid to the sum gives the router score (expert selection also adds a load-balancing bias).',
    },
  }
  const spec = descriptions[kind]
  const isHead = kind === 'output'
  const number = isHead ? id : 0
  const lo = Math.min(0, ...sums)
  const hi = Math.max(0, ...sums)
  const y = n => 51 - (48 * (n - lo)) / (hi - lo || 1)
  const line = Array.from(sums, (n, i) => `${((i * 600) / 2303).toFixed(2)},${y(n).toFixed(2)}`).join(' ')
  let request
  return {
    kicker: 'Matrix multiplication',
    title: 'One row, one score',
    body: `<div class="dialog-tools math-tools">${tokenSelect(ex, frame.index)}
      <label class="select-label">Projection<select data-select="product">
        ${Object.entries(descriptions)
          .map(([key, d]) => `<option value="${key}" ${kind === key ? 'selected' : ''}>${d.title}</option>`)
          .join('')}
      </select></label>${csv('CSV')}</div>
    <div class="equation"><span>${spec.input}<b>2,304</b></span>×<span>Row ${num(number)}<b>2,304</b></span>→<span>${spec.label}<b>${spec.score}</b></span></div>
    <p>${spec.text}</p>
    <div class="heat-header"><span class="ins-title">All 2,304 products</span><button class="inline-button" data-do="largest">Largest term ${icon('Crosshair', 14)}</button></div>
    ${heatmap(terms, 48, 'Dot product terms')}
    <div class="math-probe" id="expression"></div>
    <div class="running">
      <div class="ins-line"><button data-do="animate-sum" type="button" class="inline-button">${icon('Play', 14)}Run sum</button>
      <span id="running-value"></span></div>
      <svg viewBox="0 0 600 54" aria-hidden="true" preserveAspectRatio="none">
        <line x1="0" x2="600" y1="${y(0)}" y2="${y(0)}" stroke="#38495e"/>
        <polyline points="${line}" fill="none" stroke="#607596" stroke-width="1.25"/>
        <polyline points="${line}" fill="none" stroke="var(--teal)" stroke-width="1.5" id="trail"/>
        <line y1="0" y2="54" stroke="var(--gold)" id="trace-cursor"/>
      </svg>
      <input type="range" min="0" max="2303" step="1" aria-label="Include products through this index" id="sum-scrub">
    </div>
    <div class="stat-grid">${miniStat('Positive sum', signed(positive, 3), 'var(--teal)')}${miniStat('Negative sum', signed(negative, 3), 'var(--violet)')}${miniStat('Replayed sum', total.toFixed(4))}${spec.reference}</div>
    <p class="fine">Press Run sum or drag the slider to watch the running total build coordinate by coordinate. Both inputs and weights are stored as 16-bit floats. ${spec.note} ${isHead ? '' : 'This row comes from the bundled checkpoint, before any live patches.'}</p>
    <div class="sub-actions">${go(isHead ? 'probs' : kind === 'query' ? 'attention' : 'experts', isHead ? 'See probabilities' : kind === 'query' ? 'See attention heads' : 'Inspect routing')}${go('flow', 'Trace matrix flow')}</div>`,
    mount(root) {
      const slider = root.querySelector('#sum-scrub')
      const run = root.querySelector('[data-do=animate-sum]')
      const expression = root.querySelector('#expression')
      const counter = root.querySelector('#running-value')
      const cursor = root.querySelector('#trace-cursor')
      const trail = root.querySelector('#trail')
      const set = attachHeat(root, terms, opt.dim ?? largest, i => {
        opt.dim = i
        expression.innerHTML = `<span>Index ${i}</span><code>${signed(input[i], 5)} × ${signed(row[i], 5)} = <b>${signed(terms[i], 6)}</b></code>`
        counter.textContent = `Σ ${num(i + 1)} / 2,304 = ${signed(sums[i], 5)}`
        cursor.setAttribute('transform', `translate(${(600 * i) / 2303} 0)`)
        trail.style.clipPath = `inset(0 ${100 * (1 - i / 2303)}% 0 0)`
        slider.value = i
        slider.setAttribute('aria-valuetext', counter.textContent)
      })
      let paused = false
      function stop() {
        cancelAnimationFrame(request)
        request = undefined
        run.innerHTML = icon('Play', 14) + (paused ? 'Resume' : 'Run sum')
      }
      function manual() {
        paused = false
        stop()
      }
      slider.oninput = () => {
        manual()
        set(+slider.value)
      }
      const heat = root.querySelector('#heat')
      heat.addEventListener('pointermove', manual, { passive: true })
      heat.addEventListener('pointerdown', manual)
      heat.addEventListener('keydown', manual)
      root.querySelector('[data-do=largest]').onclick = () => {
        manual()
        set(largest)
      }
      run.onclick = () => {
        if (request != null) {
          paused = true
          stop()
          return
        }
        const start = paused ? opt.dim : 0
        const clock = performance.now()
        paused = false
        run.innerHTML = icon('Pause', 14) + 'Pause'
        function play(now) {
          const i = Math.min(2303, start + Math.floor(Math.max(0, now - clock) * 0.16))
          set(i)
          if (i < 2303) request = requestAnimationFrame(play)
          else stop()
        }
        request = requestAnimationFrame(play)
      }
    },
    dispose() {
      cancelAnimationFrame(request)
    },
    csv() {
      download(
        `Inkling-${pass.id}-${kind}-${isHead ? '' : 'L' + two(visitInfo(layer, pass).phys + 1) + '-'}row-${number}`,
        [
          'dimension,input,weight,product,running_sum',
          ...Array.from(terms, (v, i) => [i, input[i], row[i], v, sums[i]].join(',')),
        ],
      )
    },
  }
}
