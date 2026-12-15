import { patchingPanel } from './patching.js'
import { runExperiment } from './experiments.js'
import { backendPanel } from './webgpu/panel.js'
import { surgery as s } from './surgery.js'
import { hookInput, hookChange, editAction } from './controls.js'
import { recordingPanel } from './recordings.js'
import { icon } from './icons.js'
import { A, M, stagesCount, finalStage } from './model.js'
import { flowPanel } from './flow.js'
import { matrixPanel, stackPanel, prediction } from './matrices.js'
import { mathPanel } from './math.js'
import { vectorPanel, probabilitiesPanel } from './probes.js'
import { attentionPanel, expertPanel, residualPanel, loopPanel } from './layers.js'
import { aboutPanel, guidePanel, settingsPanel } from './guide.js'

const pages = {
  backend: backendPanel,
  patching: patchingPanel,
  flow: flowPanel,
  record: recordingPanel,
  guide: guidePanel,
  settings: settingsPanel,
  about: aboutPanel,
  vector: vectorPanel,
  probs: probabilitiesPanel,
  math: mathPanel,
  matrices: matrixPanel,
  attention: attentionPanel,
  experts: expertPanel,
  residual: residualPanel,
  loop: loopPanel,
  stack: stackPanel,
}
const aliases = {
  experiments: ['guide', { page: 3 }],
  token: ['vector', {}],
  next: ['probs', {}],
  output: ['matrices', { key: 'lm_head' }],
  embed: ['matrices', { key: 'embed_tokens' }],
  layerHelp: ['guide', { page: 1 }],
  router: ['experts', {}],
  mix: ['residual', {}],
  moeMix: ['residual', {}],
  collect: ['residual', {}],
  bank: ['loop', {}],
  msggate: ['loop', {}],
}
export function makeDialog({ scene, playing, seek, read, navigate, choose }) {
  const el = document.querySelector('#modal')
  let route,
    page,
    opt,
    history = [],
    before
  const jump = stage => seek(read().frame.index * stagesCount(read().ex) + stage)
  function render(keep = false) {
    const scroller = el.querySelector('.dialog-body')
    const lastScroll = keep && scroller ? scroller.scrollTop : 0
    const active = document.activeElement
    const selector = Object.entries(active?.dataset || {}).find(([attr]) =>
      [
        'select',
        'tab',
        'rank',
        'stream',
        'coordinate',
        'head',
        'temp',
        'toggle',
        'hook',
        'expert',
        'depth',
        'scope',
      ].includes(attr),
    )
    page?.dispose?.()
    page = pages[route](read(), opt)
    el.className = 'dialog-' + route
    el.innerHTML = `<div class="dialog-shell">
      <div class="dialog-top">
        ${history.length ? `<button class="square back-page" data-do="back" aria-label="Back">${icon('ArrowLeft', 18)}</button>` : ''}
        <div><span class="eyebrow">${page.kicker}</span><h2 id="dialog-title">${page.title}</h2></div>
        <button data-do="close" class="square close" aria-label="Close" title="Close (Esc)" autofocus>${icon('X', 20)}</button>
      </div>
      <div id="dialog-error" role="alert" hidden></div><div class="dialog-body">${page.body}</div></div>`
    page.mount?.(
      el,
      () => {
        el.close()
        choose('custom')
        playing(true)
      },
      render,
    )
    if (!el.open) el.showModal()
    const focus =
      keep && selector ? el.querySelector(`${active.tagName}[data-${selector[0]}="${selector[1]}"]`) : null
    ;(focus || el.querySelector('.close')).focus({ preventScroll: true })
    el.querySelector('.dialog-body').scrollTop = lastScroll
  }
  function open(name, options = {}, replace = false) {
    if (!el.open) {
      playing(false)
      before = document.activeElement
      history = []
    } else if (!replace) {
      history.push({ route, opt, scroll: el.querySelector('.dialog-body').scrollTop })
    }
    const [key, defaults] = aliases[name] ?? [name, {}]
    route = key
    opt = { ...defaults, ...options }
    render()
  }
  function back() {
    const previous = history.pop()
    if (!previous) return el.close()
    route = previous.route
    opt = previous.opt
    render()
    el.querySelector('.dialog-body').scrollTop = previous.scroll
  }
  el.addEventListener('close', () => {
    page?.dispose?.()
    if (before && before.isConnected) before.focus({ preventScroll: true })
  })
  el.addEventListener('click', event => {
    event.stopPropagation()
    if (event.target === el) {
      el.close()
      return
    }
    const button = event.target.closest('[data-jump]') ?? event.target.closest('button')
    if (!button) return
    const data = button.dataset
    if (data.experiment) {
      button.disabled = true
      runExperiment(data.experiment, { choose, open, jump, navigate, close: () => el.close() })
        .catch(s.onError)
        .finally(() => (button.disabled = false))
      return
    }
    if (data.applyRecipe != null) {
      button.disabled = true
      s.applySharedRecipe()
        .then(result => {
          if (!result) return
          if (location.hash.startsWith('#recipe='))
            window.history.replaceState(null, '', location.pathname + location.search)
          document.querySelector('#edits').classList.remove('recipe-ready')
          document.querySelector('#edits').title = 'Surgery stack and recipes'
          el.close()
          navigate('model')
        })
        .catch(err => {
          button.disabled = false
          s.onError(err)
        })
      return
    }
    if (data.product) return open('math', { product: data.product })
    if (data.matrix)
      return open('matrices', {
        key: data.matrix,
        expert: data.bank != null ? +data.bank : undefined,
        phys: data.phys != null ? +data.phys : undefined,
        row: data.row != null ? +data.row : undefined,
        col: data.col != null ? +data.col : undefined,
        region: data.region,
      })
    if (data.jump) {
      el.close()
      jump(A(+data.jump))
      navigate('layer')
      return
    }
    if (data.scope) {
      opt.scope = data.scope
      return render(true)
    }
    if (data.expert != null) {
      delete opt.neuron
      opt.expert = +data.expert
      return render(true)
    }
    if (data.pass) {
      opt.pass = +data.pass
      return render(true)
    }
    if (data.auto != null) {
      s.autoApply = !s.autoApply
      button.setAttribute('aria-checked', s.autoApply)
      if (!s.autoApply) clearTimeout(s.timer)
      if (s.pending && s.autoApply) s.changed()
      return
    }
    if (
      button.matches(
        '[data-group],[data-depth],[data-clear],[data-undo],[data-remove],[data-revert],[data-run]',
      )
    ) {
      editAction(button).catch(s.onError)
      return
    }
    if (data.follow) {
      jump(A(+data.follow))
      return render()
    }
    if (data.open === 'embedVector') {
      jump(0)
      return open('vector')
    }
    if (route === 'attention' && data.open === 'matrices')
      return open('matrices', { key: 'self_attn.q_proj', region: 'head', head: (opt.head ?? 0) + 1 })
    if (data.open) return open(data.open)
    if (data.replace) return open(data.replace, {}, true)
    if (data.navigate) {
      el.close()
      navigate(data.navigate)
      return
    }
    if (data.toggle) {
      if (data.toggle === 'labels') scene.setLabels(!scene.showLabels)
      if (data.toggle === 'reduce') {
        scene.reduce = !scene.reduce
        scene.dirty = true
      }
      button.setAttribute('aria-checked', data.toggle === 'labels' ? scene.showLabels : scene.reduce)
      return
    }
    for (const [attr, field] of Object.entries({
      tab: 'page',
      temp: 'temp',
      head: 'head',
      stream: 'stream',
      rank: 'rank',
      coordinate: 'channel',
    })) {
      if (data[attr] != null) {
        opt[field] = +data[attr]
        render(true)
        return
      }
    }
    switch (data.do) {
      case 'close':
        el.close()
        break
      case 'back':
        back()
        break
      case 'earlier':
        jump(Math.max(0, read().frame.stage - 1))
        render(true)
        break
      case 'later':
        jump(Math.min(finalStage(read().ex), read().frame.stage + 1))
        render(true)
        break
      case 'csv':
        page.csv?.()
        break
    }
  })
  el.addEventListener('input', event => hookInput(event.target))
  el.addEventListener('submit', event => {
    const form = event.target
    if (form.id !== 'steer') return
    event.preventDefault()
    const { group, id } = form.dataset
    const map = { ...s.hooks[group][id]?.steering_coords }
    const dim = +form.elements.dim.value,
      delta = +form.elements.delta.value
    if (delta) map[dim] = delta
    else delete map[dim]
    s.setVisitHook(group, id, { steering_coords: map })
  })
  el.addEventListener('change', event => {
    const { value, dataset } = event.target
    const { frame } = read()
    if (dataset.hook) return hookChange(event.target)
    if (dataset.option) {
      opt[dataset.option] = +value
      return render(true)
    }
    if (dataset.select === 'token' || dataset.select === 'layer') {
      delete opt.target
      delete opt.foil
      delete opt.neuron
    }
    if (dataset.select === 'token') seek(+value * stagesCount(read().ex) + frame.stage)
    else if (dataset.select === 'stage') jump(+value)
    else if (dataset.select === 'layer') {
      delete opt.visit
      jump(route === 'experts' ? M(+value) : A(+value))
    } else if (dataset.select === 'product') {
      opt.product = value
      opt.dim = undefined
    } else if (dataset.select === 'matrix') {
      opt.key = value
      opt.cell = 0
    } else return
    render(true)
  })
  function refresh(result = false, edit) {
    if (!el.open || ['record', 'backend', 'patching'].includes(route)) return
    if (edit && route === 'matrices') opt.receipt = edit.edit_id
    if (result && route === 'matrices') {
      el.querySelector('#weight-prediction').innerHTML = prediction(read().pass)
      return
    }
    render(true)
  }
  return { open, refresh, isOpen: () => el.open, inspectingExpert: () => el.open && route === 'experts' }
}
