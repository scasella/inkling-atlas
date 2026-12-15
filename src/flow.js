import { shapes, visitInfo, layerName } from './model.js'
import { tensorGroups, shortKey, tensorBits } from './matrices.js'
import { visits } from './controls.js'
import { go } from './probes.js'

export function flowSections(layer, pass) {
  const v = visitInfo(layer, pass),
    groups = tensorGroups(v.phys)
  const residual = groups['Residual & norms']
  const pick = pattern => residual.filter(k => pattern.test(k))
  return [
    ['Input', 'Token ID → 2,304 values', ['embed_tokens', 'embed_norm']],
    [
      'AttentionResidual',
      'Saved six-layer blocks + partial state',
      pick(/attention_input|(?<!post_attention_)input_layernorm/),
    ],
    [
      'Message bank',
      v.hasMessages ? 'Mid L12 + End L18 → rank-64 gates' : 'Controller weights used from pass 2',
      v.isCore ? groups['Recurrence · Looped core'] : [],
    ],
    [layerName(layer, pass), '24 queries · 8 KV heads → 3,072 → 2,304', groups.Attention],
    [
      'Residual merge',
      'SConv4 → block mix → normalized expert input',
      pick(/attn_sconv|mlp_input|post_attention_layernorm/),
    ],
    ['Sparse MoE', '128 scores → 8 experts · 2,304 → 1,152 → 2,304', groups['MoE · 128 experts']],
    ['Expert merge', 'Weighted routes × 8 → SConv4 + residual', pick(/mlp_sconv/)],
    ['Readout', 'Final block query → norm → 201,024 logits', ['final_input.query', 'norm', 'lm_head']],
  ].filter(([, , keys]) => keys.length)
}
export function flowPanel({ layer, pass }, opt = {}) {
  layer = opt.visit ?? layer
  return {
    title: 'Matrix flow',
    kicker: 'Inkling-2-Mini · physical tensors',
    body: `<div class="dialog-tools">${visits(pass, layer)}${go('math', 'Compute one score')}</div>
 <div class="flow-path">${flowSections(layer, pass)
   .map(
     ([name, desc, keys], i) =>
       `<section><h3>${i + 1} · ${name}</h3><span class="note">${desc}</span><div>${keys.map(k => `<button data-matrix="${k}">${shortKey(k)}<small>${shapes[k].join(' × ')} · ${tensorBits(k) ? tensorBits(k) + '-bit' : 'BF16'}</small></button>`).join('')}</div></section>`,
   )
   .join('')}</div>`,
  }
}
