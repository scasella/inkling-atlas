import { experimentCards } from './experiments.js'
import { go } from './probes.js'
import { surgery as s } from './surgery.js'

export function aboutPanel() {
  return {
    title: 'Inkling-2-Mini',
    kicker: 'Inkling Atlas · Thinking Machines Lab',
    body: `<p>Four bundled recordings follow individual tokens through the GT-MLX 3-bit checkpoint. Each sheet represents a visit. The paths show how data moves, and brightness samples the recorded values.</p>
 <p>Offline replay includes half-precision activations and small tensor crops. Choose <b>Offline replay</b> in the top bar to load a GT-VQ4D checkpoint with WebGPU, or start <code>npm run live</code> for local Metal. Both engines can rerun prompts and apply reversible edits in memory. Mock mode generates synthetic traces for testing.</p>
 <div class="sub-actions">${go('guide', 'Field guide')}${go('experiments', 'Guided experiments…')}${go('record', 'Open or save a recording')}<button class="inline-button" data-navigate="scale">Parameter map</button></div>
 <section class="sub-section"><h3>Model & licenses</h3><p><a href="https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit" target="_blank" rel="noopener noreferrer">Inkling-2-Mini-GT-MLX-3bit</a></p><details><summary>Bundled licenses</summary><pre class="licenses"></pre></details></section>`,
    mount(root) {
      root.querySelector('.licenses').textContent = document.querySelector('#licenses').textContent
    },
  }
}

const lessons = [
  [
    [
      'Start with a token',
      'Select a piece of text on the bottom strip. Its ID picks a row of 2,304 values. Open the vector to follow any coordinate across the model.',
      'vector',
    ],
    [
      'Follow the loop',
      'Six prelude layers prepare the state. The same twelve core layers run three times by default. Six coda layers finish the prediction. Click a prediction in the pass strip to open its final layer.',
      'loop',
    ],
    [
      'Read the prediction',
      'The LM head scores 201,024 vocabulary slots. The model softcaps the logits at 30 and turns them into probabilities. The gold token is the leading guess.',
      'probs',
    ],
  ],
  [
    [
      'Global sinks',
      'Every sixth sheet is taller. These layers read the entire prefix with dynamic four-position convolutions. Other layers look back up to 1,024 tokens. A sink lets a head spend probability without reading a token.',
      'attention',
    ],
    [
      'Message bank',
      'Each new core pass starts again from the prelude. Gold arcs carry the previous midpoint at L12 and endpoint at L18. Four controllers mix them into attention, keys, values and the MLP. Negative forget can amplify the input.',
      'loop',
    ],
    [
      'Expert routing',
      'Eight of 128 experts work on each token. Select a purple tile to see its share or inspect an idle expert. IDs belong to a physical layer.',
      'experts',
    ],
    [
      'Residual blocks',
      'Each six-layer block saves a state. The next layers learn how much of each state to mix with the partial block.',
      'residual',
    ],
  ],
  [
    [
      'Run one experiment',
      'Load WebGPU or start npm run live, enter a prompt and keep new tokens at zero for quick feedback. Select This visit for one pass or All L12 to change every use of that physical layer. A visit hook takes precedence.',
      'stack',
    ],
    [
      'Compare predictions',
      'Amber outlines mark edits. Causal Diff shows relative changes in the hidden state against a clean three-pass run. The probability changes are percentage points. KL summarizes the final distribution. Generated continuations can diverge.',
      'probs',
    ],
    [
      'Change weights carefully',
      'Weight Lab changes the running model in memory. A patch to a reused layer affects every pass. LEACE fits a direction from contrast prompts. Its residual checks the projector, while the next-token scores show the actual effect.',
      'matrices',
    ],
    [
      'Keep or clear',
      'Use the edits badge to undo, revert, or export a recipe. Import replaces the current stack. Reset all restores three passes and clears the patches.',
      'stack',
    ],
  ],
]
export function guidePanel(ctx, { page = 0 }) {
  return {
    title: 'Field guide',
    kicker: 'Inkling Atlas',
    body: `<div class="segmented guide-tabs">${['Token journey', 'Layers & loops', 'Surgery', 'Experiments'].map((name, i) => `<button data-tab="${i}" aria-pressed="${i === page}">${name}</button>`).join('')}</div><div class="tour">${page === 3 ? experimentCards() : lessons[page].map(([title, body, key], i) => `<section><b>${i + 1}</b><div><h3>${title}</h3><p>${body}</p>${go(key, 'Explore')}</div></section>`).join('')}</div>`,
  }
}
export function settingsPanel({ scene }) {
  const keys = [
    ['Play or pause', 'Space'],
    ['Step backward or forward', '← →'],
    ['Move one layer', 'Shift + ← →'],
    ['Replay from first prompt token', 'Home'],
    ['Zoom in or out', '+ −'],
    ['Explore layers after tabbing to the canvas', '← →'],
    ['Open the highlighted layer', 'Enter'],
    ['Show only this layer or restore neighbors', 'O'],
    ['Reset camera', 'R'],
    ['Hide or show the inspector', 'I'],
    ['Toggle labels', 'L'],
    ['Full screen', 'F'],
    ['Field guide', '?'],
    ['Close details or fold the layer back', 'Esc'],
  ]
  return {
    title: 'Display & shortcuts',
    kicker: 'Inkling Atlas',
    body: `<div class="switches">${s.live ? `<button role="switch" data-auto aria-checked="${s.autoApply}"><span>Auto-apply edits<small>Rerun the prompt after 160 ms</small></span><i></i></button>` : ''}
      <button role="switch" data-toggle="labels" aria-checked="${scene.showLabels}"><span>3D labels<small>Show names and callouts</small></span><i></i></button>
      <button role="switch" data-toggle="reduce" aria-checked="${scene.reduce}"><span>Reduce motion<small>Freeze ambient flow and skip view animations</small></span><i></i></button>
      </div>
      <section class="sub-section"><h3>Keyboard shortcuts</h3><div class="shortcuts">${keys.map(([feature, key]) => `<div><span>${feature}</span><kbd>${key}</kbd></div>`).join('')}</div></section>
      <p class="fine">Hover or touch and hold for a quick explanation. Pinch or scroll on a sheet to open it. Drag to rotate. Shift-drag or right-drag to pan. ${scene.lowPower ? 'The browser is using the Canvas fallback because WebGL2 is unavailable.' : 'The 3D view uses Three.js and WebGL2.'}</p>
      ${go('about', 'About this recording')}`,
  }
}
