import { experimentCards } from './experiments.js'
import { go } from './probes.js'
import { surgery as s } from './surgery.js'

export function aboutPanel() {
  return {
    title: 'Inkling-2-Mini',
    kicker: 'Inkling Atlas · Thinking Machines Lab',
    body: `<p>Inkling Atlas ships with four recorded prompts from Thinking Machines Lab’s 3-bit GT-MLX checkpoint of Inkling-2-Mini. Each vertical sheet is a single layer visit: glowing cables trace how signals move forward and loop back, while surface brightness samples the actual recorded activations.</p>
 <p>Offline replay bundles half-precision activations and compact weight crops so you can explore right away with zero setup. Click <b>Offline replay</b> in the top bar to load a live GT-VQ4D checkpoint in WebGPU (~2.8 GiB VRAM), or start <code>npm run live</code> for a local Metal GPU session. Both live engines let you run your own prompts and test reversible edits in memory, while mock mode generates synthetic traces for quick testing.</p>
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
      'Pick any token along the bottom strip to follow it through the network. Its vocabulary ID looks up a starting row of 2,304 numbers from the embedding table. Open the vector view to watch any single coordinate evolve from start to finish.',
      'vector',
    ],
    [
      'Follow the loop',
      'Inkling-2-Mini has 24 physical layers unrolled into 48 visits by default: six prelude layers prepare the token, twelve core layers loop three times to refine it (L = 1–9), and six coda layers finish the prediction. Click any guess in the pass strip to jump straight to the end of that pass.',
      'loop',
    ],
    [
      'Read the prediction',
      'At the end, the language model head scores all 201,024 vocabulary slots. Those raw logits are softcapped at 30 and turned into probabilities with softmax, with the leading next-token guess highlighted in gold.',
      'probs',
    ],
  ],
  [
    [
      'Global sinks',
      'Every sixth sheet stands taller than the rest. Those global layers can read the entire prompt using dynamic four-position convolutions, while the local layers between them look back across a 1,024-token sliding window. Every head also has a learned attention sink where it can park extra probability mass without pulling in another token.',
      'attention',
    ],
    [
      'Message bank',
      'Each new pass through the core starts again from the prelude instead of simply stacking on top. Gold overhead arcs carry two snapshots from the previous pass—its midpoint at L12 and endpoint at L18—while four rank-64 controllers mix them into attention, keys, values, and the MLP. A negative forget value can even amplify the incoming signal.',
      'loop',
    ],
    [
      'Expert routing',
      'Every layer holds 128 routed experts, and the router picks just eight for each token—each one containing 1,152 Softcapped SwiGLU neurons. Click any purple tile to inspect its share of the mix, or pick a dim tile to check an expert the router left idle. Expert IDs stay tied to their physical layer.',
      'experts',
    ],
    [
      'Residual blocks',
      'Rather than relying on one flat residual sum, the network checkpoints its hidden state at the end of every six-layer block. Later layers use learned queries to decide how much of each earlier block to blend with the current partial state.',
      'residual',
    ],
  ],
  [
    [
      'Run a live intervention',
      'Load WebGPU or start npm run live, enter a prompt, and leave new tokens at zero for quick feedback. Pick This visit to intervene on one pass, or All L12 to affect every pass that reuses that physical layer. When both are set, the visit-level hook takes precedence.',
      'stack',
    ],
    [
      'Compare against the clean run',
      'Amber outlines mark every visit your edits touch. Switch to Causal Diff to color the network by how far the hidden state drifts from a clean three-pass baseline. Probability changes appear in percentage points, KL divergence summarizes the shift across the full vocabulary, and multi-token continuations can branch off.',
      'probs',
    ],
    [
      'Edit weights carefully',
      'Weight Lab patches the running model in memory without touching disk. Because core layers are reused, patching one changes every pass through it. For concept erasure, LEACE fits a direction from your contrast prompts: the covariance residual checks the projector math, while the next-token scores show whether the prediction actually moved.',
      'matrices',
    ],
    [
      'Undo, export, or reset',
      'Click the edits badge in the top bar anytime to undo a step, revert weight patches, or save your setup as a portable recipe. Importing a recipe replaces your active stack, and Reset all restores a clean three-pass run.',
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
    ['Step back or forward', '← →'],
    ['Step one layer visit', 'Shift + ← →'],
    ['Jump to the first prompt token', 'Home'],
    ['Zoom in or out', '+ −'],
    ['Step through sheets (with canvas focused)', '← →'],
    ['Unfold the highlighted layer', 'Enter'],
    ['Isolate this layer or restore neighbors', 'O'],
    ['Reset camera', 'R'],
    ['Hide or show the inspector', 'I'],
    ['Show or hide 3D labels', 'L'],
    ['Toggle full screen', 'F'],
    ['Open Field guide', '?'],
    ['Close dialog or fold layer back', 'Esc'],
  ]
  return {
    title: 'Display & shortcuts',
    kicker: 'Inkling Atlas',
    body: `<div class="switches">${s.live ? `<button role="switch" data-auto aria-checked="${s.autoApply}"><span>Auto-apply edits<small>Re-run the prompt 160 ms after a change</small></span><i></i></button>` : ''}
      <button role="switch" data-toggle="labels" aria-checked="${scene.showLabels}"><span>3D labels<small>Show callouts and stage names</small></span><i></i></button>
      <button role="switch" data-toggle="reduce" aria-checked="${scene.reduce}"><span>Reduce motion<small>Pause ambient flow and skip camera animations</small></span><i></i></button>
      </div>
      <section class="sub-section"><h3>Keyboard shortcuts</h3><div class="shortcuts">${keys.map(([feature, key]) => `<div><span>${feature}</span><kbd>${key}</kbd></div>`).join('')}</div></section>
      <p class="fine">Hover—or press and hold on touchscreens—for a quick readout. Click or scroll into a sheet to unfold it, drag to orbit, and Shift-drag or right-drag to pan. ${scene.lowPower ? 'Running on the 2D Canvas fallback because WebGL2 is unavailable here.' : 'Rendered in 3D with Three.js and WebGL2.'}</p>
      ${go('about', 'About this recording')}`,
  }
}
