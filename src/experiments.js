import { M, ensureBinary, examples } from './model.js'
import { surgery as s } from './surgery.js'

const experiments = [
  [
    'msg-block',
    'nhop',
    'Block Pass 2 recurrent messages',
    'Watch how the hidden state diverges after the message bank goes silent at Visit 24.',
  ],
  [
    'loop-depth',
    'math',
    'Compare loop depth · L=1, 3, 6',
    'Use the depth controls to compare the predicted distance and expert overlap across passes.',
  ],
  [
    'neuron-dla',
    'fox',
    'Ablate top MLP neuron (DLA)',
    'Select 0× beside a leading neuron at Visit 24 and watch the next-token prediction.',
  ],
  [
    'leace-sycophancy',
    'drift',
    'Sycophancy / Authority Varnish LEACE',
    'Review the contrast prompts, then test whether erasing the direction changes the arithmetic answer.',
  ],
]

export function experimentCards() {
  const note = s.live
    ? 'Experiments keep existing edits. Reset the stack first for an isolated comparison.'
    : 'Previews use recorded values. Load WebGPU or run npm run live to measure changes and score neurons.'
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
