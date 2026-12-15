import { decodeRecipe } from './share.js'
import { surgery as s, surgeryVisuals } from './surgery.js'
import {
  activeSize,
  modeToggle,
  stepper,
  editRack,
  editAction,
  hookInput,
  hookChange,
  runButton,
  disabled,
} from './controls.js'
import { diffStops } from './divergence.js'
import { scaleView } from './scale.js'
import { fillIcons, icon } from './icons.js'
import { SceneView } from './scene.js'
import {
  clean,
  esc,
  parts,
  clamp,
  examples,
  hasBinary,
  ensureBinary,
  readPass,
  vectorFor,
  stageName,
  position,
  advance,
  maxTick,
  stagesCount,
  finalStage,
  visitCount,
  visitInfo,
  pct,
  A,
  layerName,
} from './model.js'
import { wave, drawGrid, chanceRows, comparison, comparisonRows, badges, divergenceStrip } from './charts.js'

import { attachMenus } from './menus.js'
import { makeDialog } from './dialog.js'
import { layerInspector } from './inspect.js'

const $ = s => document.querySelector(s)
const $$ = s => [...document.querySelectorAll(s)]
fillIcons()
const state = {
  example: 'fox',
  view: 'model',
  playing: false,
  tick: (examples.fox.count - 1) * stagesCount(examples.fox),
  speed: 1,
  step: 'token',
  collapsed: false,
  plain: false,
  grid: false,
  scope: 'visits',
  cursor: 1,
}
const trace = () => examples[state.example]
const scene = new SceneView($('#viewport'), selectPart)
let pass, frame, stamp, lastInspectorLayer
const read = () => ({ pass, frame, ex: trace(), layer: state.cursor, scene })
const menus = attachMenus({
  state,
  playing,
  read,
  choose,
  seek,
  record: () => dialog.open('record'),
  experiments: () => dialog.open('experiments'),
  join: () => {
    if (!state.plain) act('format')
  },
})
const dialog = makeDialog({ scene, playing, seek, read, navigate: changeView, choose })
const inspector = $('#inspector')

const visitLabel = loops => `${12 + 12 * loops} visits · ${loops} core pass${loops === 1 ? '' : 'es'}`
const strip = $('#divergence-strip')
$('#diff-legend i').style.background =
  'linear-gradient(90deg,' + diffStops.map(({ hex, at }) => hex + ' ' + at * 100 + '%').join(',') + ')'
function markVisit() {
  strip.querySelector('[aria-current]')?.removeAttribute('aria-current')
  strip.querySelector(`[data-visit="${state.cursor}"]`)?.setAttribute('aria-current', 'step')
}

function tokenInspector() {
  const ex = trace(),
    diff = comparison(pass)
  const peak = Math.max(...pass.visit_meta.map(m => m.divergence))
  return `<div class="ins-head"><h2>${icon('ScanSearch', 17)}Token inspector</h2><button class="square" data-action="panel" aria-label="Hide inspector">${icon('PanelRightClose', 16)}</button></div>
 <div class="ins-block live-block"><div class="row"><input id="prompt" aria-label="Prompt" value="${esc(s.prompt)}" ${disabled()}>${runButton()}</div>
 <div class="row">${stepper()}<span class="note loop-badge" title="${activeSize(s.loopPasses)} active parameters">${12 + 12 * s.loopPasses} visits</span>${modeToggle()}<label class="note">Tokens <select aria-label="New tokens" id="tokens" ${disabled()}>${Array.from({ length: 17 }, (_, i) => `<option ${s.tokens === i ? 'selected' : ''}>${i}</option>`).join('')}</select></label></div>
 ${s.live ? '' : s.count ? '<span class="note">Preview only · load WebGPU to measure edits</span>' : '<span class="note">Load WebGPU or run <code>npm run live</code></span>'}</div>
 <div class="ins-block"><div class="ins-line"><span class="eyebrow">Current token</span><span class="note">${frame.index < ex.count ? 'Prompt' : 'Generated'}</span></div>
 <div class="current-row"><strong class="focus-token ${clean(pass.text).length > 9 ? 'long' : ''}" title="${esc(parts(pass.text))}">${esc(clean(pass.text))}</strong><span class="token-meta">ID ${pass.id}</span>${diff ? `<span class="warm" title="Largest relative hidden-state shift (L2)">Peak Δh ${pct(peak)}</span>` : ''}</div>
 <button class="vector-preview" data-action="vector" aria-label="Inspect all 2,304 dimensions of this token vector">
 <span class="ins-line"><span class="ins-title">Token vector</span><span class="mini-link">2,304 dims ${icon('Maximize2', 13)}</span></span>
 <span class="wave">${state.grid ? '<canvas width="48" height="48" role="img" aria-label="48 × 48 activation grid"></canvas>' : wave(vectorFor(pass, frame.stage))}</span></button>
 <div class="vec-legend"><span><i class="key"></i>Positive</span><span><i class="key negative"></i>Negative</span><button data-action="grid" aria-pressed="${state.grid}">${state.grid ? icon('AudioLines', 14) + 'Peaks' : icon('Grid2x2', 13) + '48×48 grid'}</button></div></div>
 <div class="ins-block"><div class="ins-line"><button class="ins-title" data-action="probs">Next-token probabilities ${icon('ArrowUpRight', 15)}</button></div>
 ${diff ? `<div class="ins-line"><span class="prob-key"><i></i>Baseline / <i></i>Edited</span>${badges(pass, ex)}</div>` : ''}
 <div class="predictions">${diff ? comparisonRows(pass) : chanceRows(pass.choices.slice(0, 4))}</div></div>
 <div class="ins-block"><div class="ins-line"><span class="ins-title">Pass logit lens</span><button class="quiet" data-action="loop">Loop Lab ↗</button></div>
 <div class="lens-strip">${pass.pass_lens
   .map((a, i) => {
     const [, t, p] = a.choices[0]
     return `<button data-visit="${Number(a.visit) + 1}" title="${esc(t)} · ${pct(p)}"><small>${i === 0 ? 'Prelude' : i === ex.loop_passes + 1 ? 'Coda' : 'P' + i}</small><b>${esc(clean(t))}</b><small>${pct(p)}</small></button>`
   })
   .join('')}</div></div>
 ${s.count ? `<div class="ins-block">${editRack()}</div>` : ''}`
}
function updateSentence() {
  const ex = trace()
  const n = Math.max(ex.count, frame.index + 1)
  let content = ''
  for (let i = 0; i < n; i++) {
    const s = ex.steps[i],
      active = i === frame.index
    if (!state.plain && i === ex.count) content += icon('ArrowRight', 18)
    content += `<button class="token ${i >= ex.count ? 'gen' : ''} ${i > frame.index ? 'after' : ''}" data-token="${i}" ${active ? 'aria-current="true"' : ''} title="${esc(parts(s.text))} · ID ${s.id}">${esc(state.plain ? s.text.replaceAll('\n', '↵') : clean(s.text))}</button>`
  }
  if (!state.plain && n === ex.count && n < ex.steps.length) content += icon('ArrowRight', 18)
  if (n < ex.steps.length) content += '<i class="caret"></i>'
  const sentence = $('#sentence')
  sentence.classList.toggle('plain', state.plain)
  sentence.innerHTML = content
  revealToken()
  $('#token-count').textContent = `${frame.index + 1} / ${ex.steps.length}`
  $('#marks').innerHTML = ex.steps
    .map(
      (_, i) =>
        `<i style="left:${(100 * i * stagesCount(trace())) / maxTick(ex)}%" class="${i <= frame.index ? 'before' : ''}"></i>`,
    )
    .join('')
  $('#announce').textContent = ex.steps
    .slice(0, n)
    .map(s => s.text)
    .join('')
}

function revealToken() {
  const sentence = $('#sentence')
  const current = sentence.querySelector('button[aria-current]')
  if (!current || !sentence.offsetWidth) return
  const container = sentence.getBoundingClientRect(),
    cell = current.getBoundingClientRect()
  if (cell.right > container.right - 16) sentence.scrollLeft += cell.right - container.right + 40
  if (cell.left < container.left + 8) sentence.scrollLeft -= container.left - cell.left + 20
}
new ResizeObserver(revealToken).observe($('#sentence'))

function update(force = false) {
  const ex = trace()
  const next = position(state.tick, ex)
  const changed = !frame || next.index !== frame.index || stamp !== state.example
  const newStage = force || changed || next.stage !== frame.stage
  frame = next
  if (changed) {
    pass = readPass(state.example, frame.index)
    stamp = state.example
    updateSentence()
  }
  const atLayer = frame.stage > 0 && frame.stage < finalStage(trace())
  state.cursor = frame.layer
  const scrub = $('#scrub')
  scrub.max = maxTick(ex)
  scrub.value = Math.floor(state.tick)
  $('.timeline').style.setProperty('--pct', (state.tick / maxTick(ex)) * 100 + '%')
  if (newStage) {
    scrub.setAttribute(
      'aria-valuetext',
      `Token ${frame.index + 1}, ${clean(pass.text)}, ${stageName(frame.stage, ex)}`,
    )
    const ended = state.tick >= maxTick(ex)
    $('#now-text').textContent = ended ? 'End of trace' : stageName(frame.stage, ex)
    if (!state.playing) reflectPlayback()
    $('#now-dot').style.background = ['var(--teal)', 'var(--sky)', 'var(--violet)', 'var(--gold)'][
      ['embed', 'attention', 'moe', 'output'].indexOf(frame.kind)
    ]
    if (state.view !== 'scale') {
      scene.set(state.view, pass, state.cursor, frame.kind === 'moe', state.playing, ex)
      if (!state.collapsed) {
        if (force || changed || (state.view === 'layer' && state.cursor !== lastInspectorLayer)) {
          const control = inspector.contains(document.activeElement) ? document.activeElement : null
          inspector.innerHTML =
            state.view === 'layer' ? layerInspector(pass, frame, state.cursor, state.scope) : tokenInspector()
          lastInspectorLayer = state.cursor
          if (control?.dataset.hook)
            inspector
              .querySelector('input[data-hook="' + control.dataset.hook + '"]')
              ?.focus({ preventScroll: true })
          else if (control?.id === 'prompt') {
            const input = inspector.querySelector('#prompt')
            input?.focus({ preventScroll: true })
            input?.setSelectionRange(control.selectionStart, control.selectionEnd)
          }
        } else if (state.view === 'model' && !state.grid)
          inspector.querySelector('.wave').innerHTML = wave(vectorFor(pass, frame.stage))
        if (state.grid && state.view === 'model')
          drawGrid(inspector.querySelector('.wave canvas'), vectorFor(pass, frame.stage))
      }
    }
    const v = visitInfo(state.cursor, ex)
    $('#layer-name').textContent = [v.phaseLabel, v.physLabel, layerName(state.cursor, ex)].join(' · ')
    $('#layer-stats').innerHTML =
      '<span>24Q / 8KV heads</span><i></i><span>8/128 experts</span>' +
      (v.hasMessages ? '<i></i><span>MsgGate active</span>' : '')
    $('#model-stats').innerHTML =
      `<span><b>26.4B</b> total</span><i></i><span><b>${activeSize(ex.loop_passes)}</b> active</span><i></i><span>24 layers → ${visitLabel(ex.loop_passes)}</span><i></i><span>128 experts</span>`
    if (force || changed) reflectEdits()
    else if (!strip.hidden) markVisit()
    $('[data-action=back]').disabled = state.tick <= 0
    $('[data-action=next]').disabled = state.tick >= maxTick(ex)
    scene.dirty = true
  }
  scene.current = atLayer ? frame.layer : 0
  if (newStage && state.view === 'model') scene.mark(atLayer ? frame.layer : 0)
  const local = ((state.tick % 1) + (frame.kind === 'moe' ? 1 : 0)) * 0.5
  scene.phase =
    state.view === 'model'
      ? frame.stage === 0
        ? 0.02
        : frame.stage === finalStage(trace())
          ? 0.98
          : 0.08 + ((frame.layer - 1 + local) * 0.84) / visitCount(ex)
      : frame.stage === 0
        ? 0
        : frame.stage === finalStage(trace())
          ? 1
          : local
}
function reflectPlayback() {
  const label = state.playing ? 'Pause' : state.tick >= maxTick(trace()) ? 'Replay' : 'Play'
  const node = $('.play')
  if (node.getAttribute('aria-label') === label) return
  node.innerHTML = icon(label === 'Replay' ? 'RefreshCw' : label, 20)
  node.setAttribute('aria-label', label)
  node.title = label + ' (Space)'
}
function playing(flag) {
  state.playing = flag
  reflectPlayback()
  scene.dirty = true
}
function seek(tick) {
  playing(false)
  state.tick = clamp(tick, 0, maxTick(trace()))
  update(true)
}
let chooseSeq = 0
function choose(key) {
  const seq = ++chooseSeq
  if (!hasBinary(key)) {
    ensureBinary(key)
      .then(() => {
        if (seq === chooseSeq) choose(key)
      })
      .catch(error => s.onError(error))
    return
  }
  if (key === 'custom') stamp = null
  s.cancel()
  state.example = key
  s.prompt = trace().prompt
  if (key === 'custom') s.chatMode = !!trace().chat_mode
  s.pending = s.live && s.active && key !== 'custom'
  if (!s.live) {
    s.loopPasses = trace().loop_passes
    if (key !== 'custom') s.chatMode = false
    if (s.count) s.restore({ loop_passes: s.loopPasses, hooks: {}, active_weight_edits: [] })
  }
  if (!s.active) s.diffMode = false
  state.cursor = 1
  seek((trace().count - 1) * stagesCount(trace()) + (state.view === 'layer' ? 1 : 0))
}
function stepBy(dir, unit = state.step) {
  const dest = advance(state.tick, trace(), unit, dir)
  if (
    ['token', 'word'].includes(unit) &&
    state.view === 'layer' &&
    dest < maxTick(trace()) &&
    Math.floor(dest / stagesCount(trace())) !== frame.index
  )
    return seek(dest + frame.stage)
  seek(dest)
}
function selectPart(id) {
  playing(false)
  if (id === 'overview') {
    changeView('model')
  } else if (id.startsWith('layer-')) {
    const n = +id.slice(6)
    if (frame.layer !== n || frame.stage === 0 || frame.stage === finalStage(trace()))
      seek(frame.index * stagesCount(trace()) + A(n))
    if (state.view !== 'layer') changeView('layer')
  } else if (id === 'token') {
    seek(frame.index * stagesCount(trace()))
    dialog.open('vector')
  } else if (id === 'stack') {
    changeView('layer')
  } else if (id.startsWith('expert-')) {
    dialog.open('experts', { rank: +id.slice(7), scope: state.scope })
  } else if (id.startsWith('projection-')) {
    const i = +id.slice(-1)
    dialog.open('matrices', { key: 'self_attn.' + ['q_proj', 'k_proj', 'v_proj', 'r_proj'][i] })
  } else if (id === 'attnOut') {
    dialog.open('matrices', { key: 'self_attn.o_proj' })
  } else {
    dialog.open(id)
  }
}
function changeView(view) {
  const previous = state.view
  state.view = view
  playing(false)
  for (const button of $$('[data-view]')) {
    if (button.dataset.view === view) button.setAttribute('aria-current', 'page')
    else button.removeAttribute('aria-current')
  }
  const scale = view === 'scale',
    layer = view === 'layer'
  $('#explorer').hidden = scale
  $('#parameters').hidden = !scale
  $('#player').hidden = scale
  $('#app').classList.toggle('scale-view', scale)
  $('#explorer').classList.toggle('is-layer', layer)
  if (scale) renderScale()
  $('#model-title').hidden = layer
  $('#layer-title').hidden = !layer
  $('#layers-menu').hidden = !layer
  $('#layer-alone').hidden = !layer
  scene.clearHover()
  if (state.view !== 'scale') revealToken()
  inspector.scrollTop = 0
  if (layer && (frame.stage === 0 || frame.stage === finalStage(trace())))
    state.tick = frame.index * stagesCount(trace()) + A(state.cursor)
  update(true)
  scene.resize()
  if (!scene.reduce && previous !== view && previous !== 'scale' && !scale) {
    for (const target of [layer ? $('#layer-title') : $('#model-title'), inspector]) {
      target.animate(
        [
          { opacity: 0.48, transform: 'translateY(5px)' },
          { opacity: 1, transform: 'translateY(0)' },
        ],
        { duration: 290, easing: 'cubic-bezier(.2,.75,.24,1)' },
      )
    }
  }
}

const renderScale = scaleView($('#parameters'), { read, seek, navigate: changeView, open: dialog.open })
function fullscreenState() {
  const full = !!document.fullscreenElement || document.body.classList.contains('focus-mode')
  const btn = $('[data-action=fullscreen]')
  btn.title = full ? 'Exit full screen (F)' : 'Full screen (F)'
  btn.setAttribute('aria-label', full ? 'Exit full screen' : 'Full screen')
  btn.innerHTML = icon(full ? 'Minimize' : 'Maximize', 17)
  scene.resize()
}
document.addEventListener('fullscreenchange', fullscreenState)
async function fullscreen() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen()
    else if (document.body.classList.contains('focus-mode')) document.body.classList.remove('focus-mode')
    else await document.documentElement.requestFullscreen()
  } catch {
    document.body.classList.toggle('focus-mode')
  }
  fullscreenState()
}
function act(action) {
  switch (action) {
    case 'isolate':
      scene.isolate(!scene.isolated)
      $('#layer-alone').setAttribute('aria-checked', scene.isolated)
      break
    case 'plus':
      scene.zoom(1.23)
      break
    case 'minus':
      scene.zoom(0.812)
      break
    case 'resetView':
      scene.reset()
      break
    case 'play':
      if (state.tick >= maxTick(trace())) seek(0)
      playing(!state.playing)
      break
    case 'grid': {
      state.grid = !state.grid
      update(true)
      inspector.querySelector('[data-action=grid]').focus({ preventScroll: true })
      break
    }
    case 'format': {
      state.plain = !state.plain
      const format = $('[data-action=format]')
      format.innerHTML = icon(state.plain ? 'Braces' : 'Type', 16)
      format.title = state.plain ? 'Show separate tokens' : 'View as continuous text'
      format.setAttribute('aria-label', format.title)
      format.setAttribute('aria-pressed', state.plain)
      updateSentence()
      break
    }
    case 'restart':
      seek(0)
      break
    case 'back':
    case 'next':
      stepBy(action === 'next' ? 1 : -1)
      break
    case 'prevLayer':
    case 'nextLayer':
      seek(frame.index * stagesCount(trace()) + A(state.cursor + (action === 'nextLayer' ? 1 : -1)))
      break
    case 'fullscreen':
      fullscreen()
      break
    case 'guide':
    case 'settings':
    case 'about':
    case 'attention':
    case 'experts':
    case 'flow':
    case 'layerHelp':
    case 'vector':
    case 'probs':
    case 'matrices':
    case 'loop':
    case 'residual':
    case 'backend':
    case 'stack':
      dialog.open(action, ['attention', 'experts', 'residual'].includes(action) ? { scope: state.scope } : {})
      break
    case 'panel':
      state.collapsed = !state.collapsed
      $('#show-panel').hidden = !state.collapsed
      inspector.hidden = state.collapsed
      $('#explorer').classList.toggle('wide', state.collapsed)
      update(true)
      break
  }
}
document.addEventListener('click', e => {
  const button = e.target.closest('button')
  if (!button) return
  const { action, view, token, popup } = button.dataset
  const d = button.dataset
  if (d.chatMode != null) {
    if (s.chatMode !== !!+d.chatMode) {
      s.chatMode = !!+d.chatMode
      s.changed()
    }
    return
  }
  if (d.visit) {
    selectPart('layer-' + d.visit)
    return
  }
  if (d.expert != null) return dialog.open('experts', { expert: +d.expert, scope: state.scope })
  if (d.diff != null) {
    s.diffMode = !!+d.diff
    reflectEdits()
    return
  }
  if (d.scope) {
    state.scope = d.scope
    update(true)
    return
  }
  if (!view && !popup && !action && token == null) editAction(button).catch(s.onError)
  if (popup) return menus.open(button)
  if (action) act(action)
  if (view) changeView(view)
  if (token != null) seek(+token * stagesCount(trace()) + (state.view === 'layer' ? frame.stage : 0))
})
$('#scrub').addEventListener('input', e => seek(+e.target.value))

document.addEventListener('keydown', e => {
  if (dialog.isOpen() || !$('#popover').hidden || e.metaKey || e.altKey || e.ctrlKey) return
  if (e.target.matches('select,textarea,input:not(#scrub),[contenteditable]')) return
  if (e.key === '?' && !e.repeat) {
    e.preventDefault()
    return dialog.open('guide')
  }
  if (state.view === 'scale') return
  if (
    e.key === ' ' &&
    e.target.closest('button') &&
    e.target.matches(':focus-visible') &&
    e.target !== $('.play')
  )
    return
  const key = e.key.toLowerCase()
  const action = {
    ' ': 'play',
    home: 'restart',
    '+': 'plus',
    '=': 'plus',
    '-': 'minus',
    r: 'resetView',
    i: 'panel',
    f: 'fullscreen',
  }[key]
  if (action) {
    if (!e.repeat || ['plus', 'minus'].includes(action)) act(action)
  } else if (key === 'arrowleft' || key === 'arrowright') {
    stepBy(key === 'arrowleft' ? -1 : 1, e.shiftKey ? 'layer' : state.step)
  } else if (key === 'o' && state.view === 'layer') act('isolate')
  else if (
    key === 'escape' &&
    state.view === 'layer' &&
    !document.body.classList.contains('focus-mode') &&
    !document.fullscreenElement
  )
    changeView('model')
  else if (key === 'l') scene.setLabels(!scene.showLabels)
  else if (key === 'escape' && document.body.classList.contains('focus-mode')) fullscreen()
  else if (key === 'end') seek(maxTick(trace()))
  else return
  e.preventDefault()
})
let prev = performance.now()
function loop(now) {
  const dt = Math.min(0.12, (now - prev) / 1000)
  prev = now
  if (state.view !== 'scale' && !dialog.isOpen()) {
    if (state.playing) {
      state.tick = Math.min(maxTick(trace()), state.tick + (dt * state.speed * stagesCount(trace())) / 4.6)
      if (state.tick >= maxTick(trace())) playing(false)
      update()
    }
    scene.tick(dt, now, state.playing, state.speed)
  }
  requestAnimationFrame(loop)
}
function reflectEdits() {
  $('#edits').textContent = s.count + (s.count === 1 ? ' edit' : ' edits')
  $('#edits').classList.toggle('warm', s.count > 0)
  const active = s.active || comparison(pass)
  $('#visual-mode').hidden = !active
  for (const btn of $$('[data-diff]')) btn.setAttribute('aria-pressed', !!+btn.dataset.diff === s.diffMode)
  const recorded = pass.edits_applied
  const visuals =
    !s.live && comparison(pass)
      ? surgeryVisuals(pass, recorded?.hooks ?? {}, recorded?.weight_edits ?? [])
      : s.visuals(trace())
  strip.hidden = $('#diff-legend').hidden = !(active && s.diffMode)
  if (!strip.hidden) {
    strip.innerHTML = divergenceStrip(pass, visuals.editedVisits)
    markVisit()
  }
  scene.setSurgeryVisuals({
    ...visuals,
    diffMode: active && s.diffMode,
    visitDivergence: pass.visit_meta.map(m => m.divergence),
  })
  s.onBusy()
}
s.onBusy = () => {
  const status = $('#engine')
  status.textContent = s.busy ? 'Running…' : s.label
  status.classList.toggle('connected', s.live)
  status.dataset.pending = String(s.pending)
  $('.recording button').lastChild.textContent = s.busy
    ? 'Running…'
    : s.pending
      ? 'Edits pending · click Run'
      : state.example === 'custom' && s.live
        ? s.webgpu
          ? 'Live on WebGPU'
          : 'Live on local GPU'
        : 'Recorded inference'
}
s.onError = error => {
  const node = dialog.isOpen() ? $('#dialog-error') : $('#error')
  node.textContent = error.message
  node.hidden = false
  clearTimeout(node.timer)
  node.timer = setTimeout(() => (node.hidden = true), 7000)
}
s.onChange = edit => {
  playing(false)
  update(true)
  dialog.refresh(false, edit)
}
s.onResult = ex => {
  const old = visitInfo(frame.layer, pass)
  const visit =
    old.phys +
    1 +
    (old.isCore
      ? Math.min(old.passIdx - 1, ex.loop_passes - 1) * 12
      : old.phase === 'coda'
        ? (ex.loop_passes - 1) * 12
        : 0)
  const stage =
    frame.kind === 'embed'
      ? 0
      : frame.kind === 'output'
        ? finalStage(ex)
        : A(visit) + (frame.kind === 'moe' ? 1 : 0)
  state.example = 'custom'
  stamp = null
  const token = dialog.inspectingExpert() ? Math.min(frame.index, ex.steps.length - 1) : ex.steps.length - 1
  seek(token * stagesCount(ex) + stage)
  if (state.view === 'scale') renderScale()
  dialog.refresh(true)
}
inspector.addEventListener('input', e => {
  if (e.target.id === 'prompt') {
    s.prompt = e.target.value
    s.cancel()
    playing(false)
  } else hookInput(e.target)
})
inspector.addEventListener('change', e => {
  const el = e.target
  if (el.id === 'tokens') s.tokens = +el.value
  else if (el.dataset.select === 'layer') selectPart('layer-' + el.value)
  else if (el.dataset.hook) hookChange(el)
})
inspector.addEventListener('keydown', e => {
  if (e.target.id === 'prompt' && e.key === 'Enter') s.runLive().catch(s.onError)
})
function readHash() {
  s.sharedRecipe = decodeRecipe(location.hash)
  if (location.hash.startsWith('#recipe=') && !s.sharedRecipe)
    s.onError(Error('That shared recipe link is invalid or too large to decode.'))
  $('#edits').classList.toggle('recipe-ready', !!s.sharedRecipe)
  $('#edits').title = s.sharedRecipe
    ? 'Shared recipe ready'
    : 'Inspect active edits, undo changes, or share a recipe'
}
readHash()
window.addEventListener('hashchange', () => {
  readHash()
  dialog.refresh()
})
update()
requestAnimationFrame(loop)
s.connect().catch(s.onError)
