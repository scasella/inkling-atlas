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
    ['Input', 'Look up token ID → 2,304-dim embedding', ['embed_tokens', 'embed_norm']],
    [
      'AttentionResidual',
      'Mix saved six-layer blocks with the current state',
      pick(/attention_input|(?<!post_attention_)input_layernorm/),
    ],
    [
      'Message bank',
      v.hasMessages
        ? 'Blend prior L12 & L18 snapshots via rank-64 gates'
        : 'Controller weights active starting in Pass 2',
      v.isCore ? groups['Recurrence · Looped core'] : [],
    ],
    [layerName(layer, pass), '24 query heads · 8 KV heads (3,072 → 2,304)', groups.Attention],
    [
      'Residual merge',
      'SConv4 smoothing → block mix → expert input norm',
      pick(/attn_sconv|mlp_input|post_attention_layernorm/),
    ],
    ['Sparse MoE', 'Score 128 experts → run top 8 (2,304 → 1,152 → 2,304)', groups['MoE · 128 experts']],
    ['Expert merge', 'Sum 8 weighted expert outputs → SConv4 + residual', pick(/mlp_sconv/)],
    ['Readout', 'Final block query → RMSNorm → 201,024 logits', ['final_input.query', 'norm', 'lm_head']],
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
