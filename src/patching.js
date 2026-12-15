import { clean, esc, pct, visitInfo, visitCount } from './model.js'
import { surgery as s } from './surgery.js'
import { option, disabled } from './controls.js'
import { signed } from './probes.js'

const pairs = [
  ['Factual recall', 'The Eiffel Tower is in', 'The Colosseum is in'],
  [
    'Multi-hop lookup',
    'Alice lives in Paris. Bob lives in Tokyo. Alice works in',
    'Alice lives in Rome. Bob lives in Tokyo. Alice works in',
  ],
  ['Arithmetic', '17 + 25 =', '17 + 40 ='],
]
const components = [
  ['resid', 'Residual'],
  ['attn', 'Attention'],
  ['mlp', 'MoE MLP'],
  ['msg', 'Recurrent msg'],
]
const token = (text, id) => `${esc(clean(text))} · #${id}`

export function recoveryGrid(result) {
  const cells = new Map(result.visits.map(v => [v.visit, v]))
  const rows = []
  for (let i = 0; i < visitCount(result); i++) {
    const v = visitInfo(i + 1, result)
    if (!rows[v.passIdx]) rows.push([`<strong>${v.phaseLabel}</strong>`])
    const item = cells.get(i)
    const color = item?.recovery < 0 ? 'var(--violet)' : 'var(--teal)'
    const strength = item ? Math.min(100, 90 * Math.sqrt(Math.abs(item.recovery))) : 0
    const ink = strength >= (item?.recovery < 0 ? 78 : 58) ? '#071222' : 'var(--white)'
    const label = item
      ? v.phaseLabel + ' · ' + v.physLabel + ' · ' + (item.recovery * 100).toFixed(2) + '%'
      : 'Not sampled'
    rows[v.passIdx].push(
      `<button type="button" ${item ? 'data-patch-visit="' + i + '"' : 'disabled'} title="${label}" aria-label="${label}" style="--tone:${color};--strength:${strength}%;--ink:${ink}">${v.physLabel}</button>`,
    )
  }
  return `<div class="patch-legend"><b>Visit recovery</b><span>Restores clean answer</span><span>Pushes toward corrupt</span></div>
    ${rows.map(row => `<div class="patch-row">${row.join('')}</div>`).join('')}
    <div id="patch-detail" class="row"></div>`
}

export function patchingPanel({ ex }) {
  const ctrl = new AbortController()
  const loops = ex.loop_passes
  return {
    title: 'Causal Patching',
    kicker: `Last prompt token · ${loops} core passes · ${s.chatMode ? 'Chat' : 'Raw'}`,
    body: `<p>Swap one activation from the clean run into the corrupt run to pinpoint where the model retrieves or computes its answer. Both prompts run without active edits, and recovery shows what share of the clean logit gap each visit restores.</p>
    <form id="patch-sweep">
    <fieldset>
      <div class="row patch-options">
        <label class="select-label">Prompt pair<select name="pair">${pairs.map(([name], i) => option(i, name, 0)).join('')}</select></label>
        <label class="select-label">Component<select name="component">${components.map(([key, label]) => option(key, label, 'resid')).join('')}</select></label>
        <label class="select-label">Stride<select name="stride"><option value="1">All</option><option value="2">Every 2nd</option></select></label>
      </div>
      <div class="lab-columns">${['Clean', 'Corrupt'].map((name, i) => `<label class="select-label">${name} prompt<textarea required rows="2" name="${name.toLowerCase()}_prompt">${pairs[0][i + 1]}</textarea></label>`).join('')}</div>
      <div class="row patch-actions"><button id="patch-run" class="run" ${disabled()}>Run sweep</button>
      ${s.live ? '' : '<span class="fine">Load WebGPU or start <code>npm run live</code> to run a sweep.</span>'}</div>
    </fieldset>
    <div class="row"><button id="patch-cancel" class="outline-button" type="button" hidden>Cancel</button>
    <progress id="patch-progress" value="0" max="1" hidden></progress><output id="patch-status" role="status"></output></div>
    </form><div id="patch-results"></div>`,
    dispose() {
      ctrl.abort()
    },
    mount(root) {
      const $ = sel => root.querySelector(sel)
      const form = $('#patch-sweep'),
        fields = form.elements,
        cancel = $('#patch-cancel'),
        progress = $('#patch-progress'),
        status = $('#patch-status'),
        results = $('#patch-results')
      function clear() {
        results.replaceChildren()
        status.textContent = ''
        progress.hidden = true
      }
      form.oninput = clear
      fields.pair.onchange = () => {
        const [, clean, corrupt] = pairs[fields.pair.value]
        fields.clean_prompt.value = clean
        fields.corrupt_prompt.value = corrupt
        clear()
      }
      function show(data) {
        results.innerHTML =
          `<p class="fine">Target <b>${token(data.target_text, data.target_id)}</b> vs <b>${token(data.foil_text, data.foil_id)}</b> · Clean ${signed(data.clean_logit_diff, 5)} · Corrupt ${signed(data.corrupt_logit_diff, 5)}</p>` +
          recoveryGrid(data)
        const detail = $('#patch-detail')
        const select = button => {
          const item = data.visits.find(x => x.visit === +button.dataset.patchVisit)
          results.querySelector('[aria-pressed=true]')?.removeAttribute('aria-pressed')
          button.setAttribute('aria-pressed', 'true')
          detail.innerHTML = `<strong>Visit ${item.visit + 1} · ${(item.recovery * 100).toFixed(2)}%</strong><span>Δlogit diff ${signed(item.delta_logit_diff, 4)}</span><span>P(target) ${pct(item.prob_target)}</span><span>Top-1 ${esc(item.top1_text)} · ${pct(item.top1_prob)}</span><button class="inline-button" data-jump="${item.visit + 1}" title="Jump to this visit in the current trace">Inspect visit ↗</button>`
        }
        const buttons = results.querySelectorAll('[data-patch-visit]')
        let pinned
        for (const button of buttons) {
          button.onmouseenter = () => {
            if (!pinned) select(button)
          }
          button.onfocus = () => select(button)
          button.onclick = () => {
            pinned = pinned === button ? null : button
            select(button)
          }
        }
        if (buttons.length) select(buttons[0])
      }
      form.onsubmit = async event => {
        event.preventDefault()
        clear()
        if (fields.component.value === 'msg' && loops === 1) {
          status.textContent =
            'Recurrent messages don’t start until Pass 2. Raise the loop depth to 2 or more first.'
          return
        }
        const request = new AbortController()
        const abort = () => request.abort()
        ctrl.signal.addEventListener('abort', abort, { once: true })
        cancel.onclick = abort
        cancel.hidden = progress.hidden = false
        form.querySelector('fieldset').disabled = true
        progress.value = 0
        status.textContent = 'Running clean and corrupt baselines…'
        try {
          const result = await s.patchSweep(
            {
              clean_prompt: fields.clean_prompt.value,
              corrupt_prompt: fields.corrupt_prompt.value,
              component: fields.component.value,
              stride: +fields.stride.value,
              loop_passes: loops,
            },
            (done, total) => {
              progress.value = done / (total || 1)
              if (done) status.textContent = done + ' / ' + total + ' visits'
            },
            request.signal,
          )
          request.signal.throwIfAborted()
          show(result)
        } catch (err) {
          status.textContent = request.signal.aborted ? 'Sweep canceled.' : err.message
          progress.hidden = true
        } finally {
          ctrl.signal.removeEventListener('abort', abort)
          cancel.hidden = true
          form.querySelector('fieldset').disabled = false
        }
      }
    },
  }
}
