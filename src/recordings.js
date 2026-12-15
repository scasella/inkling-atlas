import { icon } from './icons.js'
import { esc, installRecording, examples } from './model.js'

import { liveKey, surgery } from './surgery.js'
export { liveKey }

export function recordingPanel() {
  const local = surgery.live
  const ctrl = new AbortController()
  return {
    title: local ? 'Record your own prompt' : 'Local recordings',
    kicker: surgery.webgpu ? surgery.label : 'Inkling-2-Mini · 3-bit',
    body: `${
      local
        ? `<p>Run a short completion on your local Inkling-2-Mini engine. Enter a brief plain-text prompt—the recorder uses greedy decoding and captures the same activations as the bundled examples.</p>
      <form id="capture">
        <label for="prefix">Prompt</label>
        <textarea id="prefix" rows="3" maxlength="320" required placeholder="A rainbow appears when"></textarea>
        <div class="dialog-tools">
          <label class="select-label">New tokens<select id="length">${[0, 1, 2, 4, 6, 8, 12].map(n => `<option ${n === 0 ? 'selected' : ''}>${n}</option>`).join('')}</select></label>
          <button class="wide-action" type="submit">${icon('Activity', 16)}Record & play</button>
        </div>
      </form>`
        : `<p>Load a <b>.inkling.json</b> recording exported from Inkling Atlas. Everything stays on your device and temporarily replaces the custom slot for this session.</p>`
    }
      <div id="record-status" role="status"></div>
      <div class="record-tools">
        <button class="outline-button" id="import-record">${icon('FileText', 16)}Open recording</button>
        <input type="file" accept=".json,application/json" hidden id="record-file">
        ${examples.custom ? `<button class="outline-button" id="export-record">${icon('Download', 16)}Save recording</button>` : ''}
      </div>
      ${examples.custom ? `<p class="fine">Custom example · ${esc(examples.custom.prompt)}</p>` : ''}
      ${
        local
          ? '<p class="fine">Closing this dialog cancels an active recording. Inference runs locally on your machine—save your trace here before closing the page if you want to keep it.</p>'
          : `<details><summary>How do I record my own prompt?</summary><p>The standalone viewer replays saved traces without downloading model weights. Click <b>Offline replay</b> in the top bar to load a live WebGPU checkpoint, or start the local Metal server from the repository with <code>npm run live</code>, open its local URL, and pick <b>Example → Record a prompt</b>. See the README for setup details.</p></details>`
      }`,
    mount(root, onReady) {
      const status = root.querySelector('#record-status')
      const file = root.querySelector('#record-file')
      const save = root.querySelector('#export-record')
      const form = root.querySelector('#capture')
      const load = root.querySelector('#import-record')
      const report = (message, error = false) => {
        status.textContent = message
        status.classList.toggle('failure', error)
      }
      const busy = flag => {
        for (const control of root.querySelectorAll(
          '#capture button,#capture textarea,#capture select,#import-record,#export-record',
        ))
          control.disabled = flag
      }
      function accept(data, live = false) {
        if (ctrl.signal.aborted) return
        const ex = installRecording(data)
        surgery.liveRecording = live ? ex : null
        if (live) surgery.lastTokens = surgery.tokens = ex.steps.length - ex.count
        onReady()
      }
      load.onclick = () => file.click()
      file.onchange = async () => {
        const chosen = file.files[0]
        if (!chosen) return
        busy(true)
        report('Validating recording…')
        try {
          if (chosen.size > 200e6) throw new Error('This file is over the 200 MB recording size limit.')
          const value = JSON.parse(await chosen.text())
          accept(value)
        } catch (err) {
          report(
            err instanceof SyntaxError
              ? 'That file isn’t valid JSON. Choose a compatible Inkling Atlas (.inkling.json) recording.'
              : err.message,
            true,
          )
          file.value = ''
        } finally {
          busy(false)
        }
      }
      if (save)
        save.onclick = () => {
          const url = URL.createObjectURL(
            new Blob([JSON.stringify(examples.custom)], { type: 'application/json' }),
          )
          const link = document.createElement('a')
          link.download = 'recording.inkling.json'
          link.href = url
          link.click()
          setTimeout(() => URL.revokeObjectURL(url), 5000)
        }
      if (form)
        form.onsubmit = async e => {
          e.preventDefault()
          const prompt = root.querySelector('#prefix').value
          if (!prompt.trim()) return report('Enter a prompt before recording.', true)
          report('Starting inference…')
          busy(true)
          try {
            const recorded = await surgery.recordLive(
              prompt,
              +root.querySelector('#length').value,
              (done, total) => report(`Recording forward pass · ${done} of ${total} tokens`),
              ctrl.signal,
            )
            accept(recorded, true)
          } catch (err) {
            if (!ctrl.signal.aborted) report(err.message, true)
          } finally {
            busy(false)
          }
        }
    },
    dispose() {
      ctrl.abort()
    },
  }
}
