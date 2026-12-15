import { M, ensureBinary, examples } from './model.js'
import { surgery as s } from './surgery.js'

const experiments = [
  [
    'msg-block',
    'nhop',
    'Silence Pass 2 recurrent messages',
    'Cut off the saved midpoint and endpoint signals entering Visit 24, then watch the hidden state drift downstream.',
  ],
  [
    'loop-depth',
    'math',
    'Compare loop depth (L = 1, 3, 6)',
    'Dial the core loop up and down to see how extra passes sharpen the arithmetic guess and shift expert overlap.',
  ],
  [
    'neuron-dla',
    'fox',
    'Zero out a top MLP neuron (DLA)',
    'Sort Visit 24’s neurons by direct logit impact, click 0× beside a leading neuron, and watch the next-token prediction shift.',
  ],
  [
    'leace-sycophancy',
    'drift',
    'Erase sycophancy with LEACE',
    'Review the contrast prompts pitting authority claims against plain facts, then test whether erasing that direction fixes the answer.',
  ],
]

export function experimentCards() {
  const note = s.live
    ? 'Experiments build on any edits already in your stack. Reset first if you want a clean comparison.'
    : 'Offline previews use pre-recorded traces. Load WebGPU or run npm run live to run interventions and score live neurons.'
  return (
    `<p class="fine">${note}</p>` +
    experiments
      .map(
        ([id, , title, body], i) =>
          `<section><b>${i + 1}</b><div><h3>${title}</h3><p>${body}</p><button class="run" data-experiment="${id}">${s.live ? 'Run live' : 'Preview offline'}</button></div></section>`,
      )
      .join('') +
    '<button class="inline-button" data-open="patching">Causal Patching ↗</button>'
  )
}

export async function runExperiment(id, { choose, open, jump, navigate, close }) {
  const [, key] = experiments.find(([name]) => name === id)
  if (!s.live) {
    await ensureBinary(key)
    choose(key)
  }
  s.prompt = examples[key].prompt
  s.tokens = 0
  s.diffMode = id === 'msg-block'
  if (id === 'msg-block') s.setVisitHook('visits', 23, { msg_scale: 0 })
  if (s.live) {
    s.setLoops(id === 'loop-depth' ? 6 : 3)
    if (!(await s.runLive())) return
  }
  navigate('model')
  if (id === 'loop-depth') return open('loop')
  if (id === 'leace-sycophancy') return open('matrices', { tab: 2, sycophancy: true })
  jump(M(24))
  if (id === 'neuron-dla') return open('experts', { sort: s.live ? 'dla_abs' : 'contrib' })
  close()
}
