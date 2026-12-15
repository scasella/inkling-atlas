import { Vector3 } from 'three'
import {
  clamp,
  clean,
  count,
  H_Q,
  num,
  pct,
  short,
  stats,
  sum,
  two,
  visitInfo,
  visitCount,
  UNPADDED_VOCAB,
} from './model.js'
import { mix, windowed } from './unfold.js'
import { titleFor } from './network.js'
import { icon } from './icons.js'

function labelButton(item) {
  const btn = document.createElement('button')
  btn.className = 'annotation ' + (item.side > 0 ? 'above' : 'below') + (item.token ? ' word' : '')
  btn.style.setProperty('--tint', item.color)
  btn.style.whiteSpace = 'nowrap'
  btn.style.width = 'max-content'
  btn.dataset.part = item.id || item.target.id
  btn.innerHTML = `<span class="callout">${item.token ? '' : '<i></i>'}${item.title}${item.subtitle ? ' <b>' + item.subtitle + '</b>' : ''}</span>${item.token ? '<strong></strong>' : ''}<span class="leader"></span>`
  return btn
}

export class Labels {
  constructor(el, view) {
    this.el = el
    this.view = view
    this.banks = []
    this.dimensions = new WeakMap()
    document.fonts?.ready.then(() => {
      this.dimensions = new WeakMap()
      view.cameraDirty = view.dirty = true
    })
  }
  mount(graph) {
    if (graph?.mode === 'model') {
      this.el.replaceChildren()
      this.banks = []
      this.detail = this.active = null
      this.boxes = []
      this.model = graph
      for (const item of graph.labels) {
        this.el.append((item.element = labelButton(item)))
        if (item.id === 'stack') this.stack = item
      }
      for (const side of [-1, 1]) {
        const element = labelButton({
          id: 'bank',
          side: 1,
          title: '',
          color: side < 0 ? '#73c9fa' : '#bb9bff',
        })
        element.classList.add('bank-label')
        element.hidden = true
        this.banks.push({ element, side })
        this.el.append(element)
      }
      return
    }
    if (this.detail) for (const item of this.detail.labels) item.element.remove()
    this.detail = graph
    if (graph)
      for (const item of graph.labels) {
        if (!item.element) item.element = labelButton(item)
        this.el.append(item.element)
      }
  }
  token(pass) {
    for (const label of this.model.labels) {
      if (!label.token) continue
      const t = label.token === 'input' ? pass.text : pass.choices[0][1]
      this.dimensions.delete(label.element)
      label.element.querySelector('strong').textContent = clean(t)
      label.element.setAttribute('aria-label', label.title + ' ' + clean(t))
    }
  }
  mark(layer) {
    const btn = this.stack.element
    if (btn.dataset.active === String(layer)) return
    this.dimensions.delete(btn)
    btn.dataset.active = layer
    this.active = layer ? this.model.byId.get('layer-' + layer) : null
    btn.style.setProperty('--tint', this.active?.color ?? '#a999ff')
    btn.querySelector('.callout').innerHTML = this.active
      ? `<i></i>${this.active.phaseLabel} · ${this.active.physLabel} <b>${layer}/${this.model.visitCount}</b>`
      : `<i></i>Looped Core <b>×${this.model.loopPasses}</b>`
    this.view.cameraDirty = true
  }
  avoid(card) {
    for (const { el, left, right, top, bottom } of this.boxes || []) {
      const blocked =
        card &&
        left < card.right + 8 &&
        right > card.left - 8 &&
        bottom > card.top - 3 &&
        top < card.bottom + 3
      el.classList.toggle('obscured', !!blocked && !el.matches(':hover,:focus-visible'))
    }
  }
  position() {
    const view = this.view
    if (!view.showLabels || !view.plan) return
    const { w, h, focus, plan, open, solo } = view
    const narrow = w < 650,
      micro = w < 490
    const boxes = (this.boxes = [])
    const helpers = [
      [this.model, 1 - windowed(open, 0.018, 0.25)],
      [this.detail, windowed(open, 0.53, 0.94)],
    ]
    const place = (el, point, side, width, size, length, opacity, bank = false) => {
      // Cache measurements across camera frames. Content, font and viewport
      // changes invalidate them without forcing a layout for every label.
      const prior = this.dimensions.get(el)
      if (prior?.w === w && prior.h === h) {
        width = prior.width
        size = prior.size
      } else {
        el.hidden = false
        width = el.offsetWidth || width
        size = el.offsetHeight || size
        this.dimensions.set(el, { w, h, width, size })
      }
      const { x, y } = point
      const px = clamp(x, width / 2 + 2, w - width / 2 - 2)
      const left = px - width / 2,
        right = px + width / 2
      const hits = py =>
        boxes.some(
          b =>
            left < b.right + 4 &&
            right > b.left - 4 &&
            py - size / 2 < b.bottom + 5 &&
            py + size / 2 > b.top - 5,
        )
      let py = clamp(y - side * length, size / 2 + 5, h - size / 2 - 5)
      if (!bank && hits(py)) {
        // Try both sides of the existing rows, keeping the leader on its
        // own side of the sheet and preferring the shortest displacement.
        const alternatives = boxes.flatMap(b => [b.top - size / 2 - 6, b.bottom + size / 2 + 6])
        py =
          alternatives
            .filter(
              y2 =>
                y2 >= size / 2 + 5 && y2 <= h - size / 2 - 5 && (y - y2) * side >= size / 2 + 6 && !hits(y2),
            )
            .sort((a, b) => Math.abs(a - py) - Math.abs(b - py))[0] ?? py
      }
      if (bank && hits(py)) {
        // Tiny banks can sit directly beneath the projections on a phone.
        // Switch the leader to the lower face if its first choice is crowded.
        side = -1
        py = clamp(point.bottom + length, size / 2 + 5, h - size / 2 - 5)
      }
      const anchor = bank && side < 0 ? point.bottom : y
      if (bank) {
        el.classList.toggle('below', side < 0)
        el.classList.toggle('above', side > 0)
      }
      el.hidden = hits(py) || Math.abs(x - px) > 50 || (anchor - py) * side < size / 2
      if (el.hidden) return
      boxes.push({ el, left, top: py - size / 2, right, bottom: py + size / 2 })
      el.classList.remove('obscured')
      el.style.opacity = String(opacity)
      el.style.transform = `translate3d(${px.toFixed(1)}px,${py.toFixed(1)}px,0) translate(-50%,-50%)`
      el.style.setProperty('--stem', Math.max(0, Math.abs(anchor - py) - size / 2 - 2) + 'px')
    }
    for (const [graph, opacity] of helpers) {
      if (!graph) continue
      const inner = graph === this.detail
      const priority = item => (item === this.stack && this.active ? 2 : Number(!!item.token))
      const items = [...graph.labels].sort((a, b) => priority(b) - priority(a))
      for (const item of items) {
        const { target, element: el, side } = item
        const omit = inner && narrow && ['mix', 'moeMix', 'attnOut', 'collect'].includes(target.id)
        if (opacity < 0.015 || omit) {
          el.hidden = true
          continue
        }
        const active = !narrow && item === this.stack && this.active
        const p = (active || target).pose
        let x = p.x
        if (item.x != null && !active) {
          x = inner ? mix(this.model.byId.get('layer-' + focus).x, plan.x(item.x), open) : item.x
        }
        const point = view.screen(x, p.y + (side * p.h) / 2, p.z)
        const length = item.token && narrow ? 47 : (item.length || 32) * (micro ? 0.76 : narrow ? 0.84 : 1)
        const width = item.token ? (micro ? 72 : 112) : item.title.length * 7 + (item.subtitle ? 52 : 23)
        const size = (item.token ? 58 : 24) * (micro ? 0.82 : 1)
        place(el, point, side, width, size, length, opacity)
      }
    }
    const show = windowed(open, 0.6, 1) * (1 - windowed(solo, 0, 0.57))
    for (const { element: el, side } of this.banks) {
      const start = side < 0 ? 1 : focus + 1,
        end = side < 0 ? focus - 1 : this.model.visitCount
      const neighbor = focus + side
      if (start > end || show < 0.02) {
        el.hidden = true
        continue
      }
      const a = this.model.byId.get('layer-' + start).pose
      const b = this.model.byId.get('layer-' + end).pose
      const slug = start === end ? two(start) : two(start) + '–' + two(end)
      if (el.dataset.part !== 'layer-' + neighbor) {
        this.dimensions.delete(el)
        el.dataset.part = 'layer-' + neighbor
        el.querySelector('.callout').innerHTML = icon('Layers', 13) + slug
        el.setAttribute('aria-label', `${start === end ? 'Visit' : 'Visits'} ${slug}. Open visit ${neighbor}`)
      }
      const center = (a.x + b.x) / 2,
        radius = Math.max(a.h, b.h) * 0.5
      const point = view.screen(center, radius, 0)
      point.bottom = view.screen(center, -radius, 0).y
      place(el, point, 1, micro ? 47 : 66, 21, micro ? 23 : 32, show, true)
    }
  }
}

const nameOf = text => {
  const label = clean(text)
  return label.length > 21 ? label.slice(0, 20) + '…' : label
}
// Average across heads, including their probability mass on the learned sink.
// The router records slots in kernel order, which need not be share order.
function attentionSummary(info, example) {
  const seen = info.attn_weights.length / H_Q
  const weights = new Float64Array(seen)
  for (let i = 0; i < info.attn_weights.length; i++) weights[i % seen] += info.attn_weights[i] / H_Q
  const best = weights.indexOf(Math.max(...weights))
  const text = example?.steps?.[best]?.text
  const lead = text == null ? 'Token ' + (best + 1) : '“' + nameOf(text) + '”'
  return `Focuses most on ${lead} (${pct(weights[best])}), with ${pct(sum(info.sinks) / H_Q)} parked in the sink.`
}
function bankSummary(meta) {
  const bank = meta?.msg_bank_weights
  if (!bank) return ''
  const mean = i => sum(bank.map(pair => pair[i])) / bank.length
  return `Message mix: Mid ${pct(mean(0))} · End ${pct(mean(1))}`
}
export function explain(id, pass, layer, example = pass) {
  const sheet = id.startsWith('layer-')
  const visit = sheet ? +id.slice(6) : layer
  const v = visitInfo(visit, example)
  const info = pass.layers[v.idx]
  const meta = pass.visit_meta[v.idx]
  const slot = info.scores.indexOf(Math.max(...info.scores))
  const leader = `Top expert #${info.ids[slot]} · ${pct(info.scores[slot])}`
  const bank = bankSummary(meta)
  const title = titleFor(id, visit, pass)
  const eyebrow = v.phaseLabel + ' · ' + v.physLabel
  if (sheet) {
    const weights = count('layers.' + v.phys + '.')
    const attention = attentionSummary(info, example)
    return {
      eyebrow: `Visit ${visit} / ${visitCount(example)}`,
      meta: short(weights) + ' weights',
      title,
      body: bank ? attention + ' ' + bank : attention,
      stat: leader,
      weights,
    }
  }
  if (id.startsWith('expert-')) {
    const rank = Number(id.slice(7))
    return {
      eyebrow,
      meta: short(stats.expert) + ' weights',
      title,
      body: 'Gate and up projections expand the token into 1,152 SwiGLU features; the down projection writes this expert’s share back to the residual stream.',
      stat: `Slot ${rank + 1} of 8 · ${pct(info.scores[rank])} of the routed mix`,
    }
  }
  const global = ['token', 'next', 'embed', 'output', 'stack'].includes(id)
  const descriptions = {
    token: [
      'The tokenizer mapped this text fragment to a single vocabulary entry.',
      'Token ID ' + num(pass.id),
    ],
    next: ['The model’s leading prediction for what comes next.', 'Probability · ' + pct(pass.choices[0][2])],
    embed: ['Looks up this token’s starting vector from the embedding table.', '1 token ID → 2,304 values'],
    output: [
      'Scores the final normalized state against every active token in the vocabulary.',
      num(UNPADDED_VOCAB) + ' active vocabulary slots',
    ],
    stack: [
      'Each new core pass restarts from the prelude and reads the prior pass’s L12 midpoint and L18 endpoint via the message bank.',
      `24 physical layers · ${visitCount(example)} visits`,
    ],
    mix: [
      'Blends the running hidden state with saved checkpoints from earlier six-layer blocks.',
      v.isGlobal ? 'Separate Q, K, and V queries' : 'One shared query',
    ],
    msggate: [
      'Four rank-64 controllers blend the previous pass’s saved states into attention, keys, values, and the MLP.',
      bank,
    ],
    bank: ['Holds the normalized midpoint (L12) and endpoint (L18) snapshots from the previous pass.', bank],
    'projection-0': [
      'Builds queries to search earlier context, with a learned sigmoid gate scaling the response.',
      '24 heads × 128 values',
    ],
    'projection-1': [
      'Projects keys and blends four neighboring positions with SConv4 before caching them.',
      (v.isGlobal ? 'Dynamic' : 'Static') + ' SConv4 · 8 KV heads',
    ],
    'projection-2': [
      'Projects values carrying the content attention retrieves, smoothed across four positions.',
      (v.isGlobal ? 'Dynamic' : 'Static') + ' SConv4 · 8 KV heads',
    ],
    'projection-3': [
      'Adds relative distance scores, plus a learned sink that absorbs extra attention mass.',
      'Sink ' + pct(sum(info.sinks) / H_Q),
    ],
    attention: [
      v.isGlobal
        ? 'A global layer—every head can attend all the way back to the first token.'
        : 'A sliding-window layer—each head looks back across the last 1,024 tokens.',
      attentionSummary(info, example),
    ],
    attnOut: [
      'Recombines all 24 heads back to 2,304 dimensions before a four-position convolution.',
      '3,072 → 2,304 values',
    ],
    moeMix: [
      'Blends the post-attention state with earlier block checkpoints before routing to experts.',
      bank || '2,304 values',
    ],
    router: ['Scores all 128 experts with a sigmoid gate and picks the top eight for this token.', leader],
    collect: [
      'Combines the eight weighted expert outputs through SConv4 and adds them back to the residual stream.',
      visit === visitCount(example)
        ? 'Next · Final readout'
        : 'Next · ' + titleFor('layer-' + (visit + 1), visit + 1, example),
    ],
  }
  const [body, stat] = descriptions[id] ?? ['Click this stage to inspect its internals.', '']
  return { title, body, stat, eyebrow: global ? 'Model view' : eyebrow, meta: '' }
}

export class HoverLabel {
  constructor(el, view) {
    this.el = el
    this.view = view
    this.screenPoint = new Vector3()
  }
  hide() {
    this.id = null
    this.el.hidden = true
    this.el.removeAttribute('data-part')
    this.view.labels.avoid(null)
  }
  show(id) {
    const now = performance.now()
    // Let a settled card fly out, while a quick sweep through neighboring
    // sheets keeps the text readable without restarting at zero opacity.
    const fresh = !this.id || now - this.shownAt > 180
    this.id = id
    this.shownAt = now
    this.refresh(fresh)
  }
  refresh(fresh = false) {
    if (!this.id) return
    const v = this.view
    const id = this.id === 'stack' && v.current ? 'layer-' + v.current : this.id
    const expanded = v.detail && id === 'layer-' + v.focus
    const primary = expanded ? v.detail.byId.get('mix') : v.model.byId.get(id)
    const part = primary || (id === 'stack' ? v.labels.stack.target : v.detail?.byId.get(id))
    if (!part) return this.hide()
    this.target = part
    const detail = explain(id, v.pass, v.focus, v.example)
    const card = this.el
    card.dataset.part = id
    card.style.setProperty('--tone', part.color)
    card.classList.toggle('instant', v.reduce)
    if (fresh || !this.panel) {
      card.innerHTML = `<svg class="tether" aria-hidden="true">
          <path pathLength="1"></path><circle r="7" class="pin-halo"></circle><circle r="3" class="pin"></circle>
        </svg>
        <div class="tip-card">
          <div class="tip-meta"><span></span><span></span></div>
          <strong></strong><p></p>
          <span class="surgery-pill" style="display:inline-block;margin-top:8px;padding:3px 8px;border:1px solid #ffac6366;border-radius:12px;background:#ff94551a;color:#ffbd78;font:11px var(--mono)"></span>
          <div class="tip-fact"></div>
        </div>`
      this.panel = card.querySelector('.tip-card')
      this.path = card.querySelector('path')
      this.pins = card.querySelectorAll('circle')
    }
    // Keep the same animated box when sweeping across a stack of thin faces.
    // Updating its content in place preserves the progress of the transition.
    const field = s => this.panel.querySelector(s)
    field('.tip-meta span:first-child').textContent = detail.eyebrow
    field('.tip-meta span:last-child').textContent = detail.meta
    field('strong').textContent = detail.title
    field('p').textContent = detail.body
    const pill = field('.surgery-pill')
    const badges = []
    if (id !== 'stack' && part.messagesBlocked) badges.push('Messages cut')
    else if (id !== 'stack' && part.edited) badges.push('Edited')
    if (id !== 'stack' && part.relativeL2 > 0) badges.push('Δ L2 ' + pct(part.relativeL2))
    pill.hidden = !badges.length
    pill.textContent = badges.join(' · ')
    const stat = field('.tip-fact')
    stat.innerHTML = icon(detail.weights ? 'Grid2x2' : 'Activity', 14)
    stat.append(detail.stat)
    card.hidden = false
    this.position()
  }
  position() {
    if (!this.id || !this.panel) return
    const { w, h, scale, camera, labels } = this.view
    const pose = this.target.pose
    // The pin is a point on the actual animated sheet. Extend a camera-facing
    // label from it in world space, then project both to the overlay. Clamp
    // the readable text independently at the edge of a small screen.
    const center = this.view.screen(pose.x, pose.y, pose.z)
    const card = this.panel
    const width = card.offsetWidth,
      height = card.offsetHeight
    const side = center.x >= w / 2 ? -1 : 1
    const sideRoom = (side > 0 ? w - center.x : center.x) - width
    const horizontal = sideRoom >= 40
    const below = !horizontal && center.y < h / 2
    const up = horizontal || below ? 1 : -1
    const anchor = new Vector3(pose.x, pose.y + up * pose.h * 0.43, pose.z)
    // At high magnification the nominal pin may be off screen. Move it along
    // the face's own depth and height axes to a visible point on that sheet.
    const pxPerDepth = this.view.screen(pose.x, pose.y, pose.z + 1).x - center.x
    if (Math.abs(pxPerDepth) > 0.001) {
      const dz = (clamp(center.x, 14, w - 14) - center.x) / pxPerDepth
      anchor.z += clamp(dz, -pose.d * 0.49, pose.d * 0.49)
    }
    const topY = this.view.screen(anchor.x, anchor.y, anchor.z).y
    const pxPerHeight = this.view.screen(pose.x, pose.y + 1, pose.z).y - center.y
    const dy = (clamp(topY, 16, h - 16) - topY) / pxPerHeight
    anchor.y = clamp(anchor.y + dy, pose.y - pose.h * 0.49, pose.y + pose.h * 0.49)
    const pin = this.view.screen(anchor.x, anchor.y, anchor.z)
    const reach = horizontal ? Math.min(74, Math.max(26, sideRoom * 0.53)) : 0
    const endpoint = anchor
      .clone()
      .addScaledVector(
        this.screenPoint.setFromMatrixColumn(camera.matrixWorld, 0),
        horizontal ? (side * (reach + width / 2)) / scale : 0,
      )
    const lift = horizontal ? 44 : (below ? -1 : 1) * (height / 2 + 40)
    endpoint.addScaledVector(this.screenPoint.setFromMatrixColumn(camera.matrixWorld, 1), lift / scale)
    const pos = this.view.screen(endpoint.x, endpoint.y, endpoint.z)
    const x = clamp(pos.x - width / 2, 7, w - width - 7)
    const y = clamp(pos.y - height / 2, 7, h - height - 7)
    const endX = horizontal ? (side > 0 ? x : x + width) : clamp(pin.x, x + 16, x + width - 16)
    const endY = horizontal ? y + height * 0.54 : below ? y : y + height
    const midX = horizontal ? mix(pin.x, endX, 0.48) : endX
    const midY = horizontal ? endY : mix(pin.y, endY, 0.5)
    this.path.setAttribute('d', `M ${pin.x} ${pin.y} L ${midX} ${midY} L ${endX} ${endY}`)
    for (const c of this.pins) {
      c.setAttribute('cx', pin.x)
      c.setAttribute('cy', pin.y)
    }
    card.style.left = x + 'px'
    card.style.top = y + 'px'
    card.style.transformOrigin = `${endX - x}px ${endY - y}px`
    card.style.setProperty('--fly', pin.x - endX + 'px')
    card.style.setProperty('--rise', pin.y - endY + 'px')
    card.style.setProperty('--tilt', side * 19 + 'deg')
    labels.avoid({ left: x, right: x + width, top: y, bottom: y + height })
  }
}
