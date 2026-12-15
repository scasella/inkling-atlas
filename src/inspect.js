import { icon } from './icons.js'
import { visitCount, visitInfo, esc, clean, pct } from './model.js'
import { surgery as s, resolveHook } from './surgery.js'
import { context, scopeBar, visits, runButton } from './controls.js'

export function expertMap(info, v, selected, mini = false) {
  const h = resolveHook(s.hooks, v)
  return `<div class="expert-map ${mini ? 'mini' : ''}">${Array.from(
    info.router.slice(0, s.native?.n_routed_experts),
    (score, id) => {
      const rank = info.ids.slice(0, s.native?.num_experts_per_tok).indexOf(id),
        ban = h.ban_experts?.includes(id),
        pin = h.pin_experts?.includes(id)
      const desc =
        'Expert #' +
        id +
        ' · router ' +
        pct(score) +
        (rank === -1 ? '' : ' · share ' + pct(info.scores[rank])) +
        (ban ? ' · banned' : pin ? ' · pinned' : '')
      return `<button data-expert="${id}" class="${rank !== -1 ? 'routed' : ''} ${ban ? 'banned' : pin ? 'pinned' : ''}" style="--score:${Math.sqrt(score)}" aria-label="${desc}" title="${desc}" aria-pressed="${id === selected}">${mini ? '' : id}</button>`
    },
  ).join('')}</div>`
}
export function layerInspector(pass, frame, layer, scope = 'visits') {
  const v = visitInfo(layer, pass),
    info = pass.layers[v.idx]
  const { slider, reset } = context(v, scope, info.meta)
  return `<div class="ins-head"><h2>${icon('Layers', 17)}Visit inspector</h2>${s.live && !s.autoApply ? runButton() : ''}<button class="square" data-action="panel" aria-label="Hide inspector">${icon('PanelRightClose', 16)}</button></div>
 <div class="ins-block">
 <div class="layer-step"><button data-action="prevLayer" aria-label="Previous visit" class="square" ${layer === 1 ? 'disabled' : ''}>${icon('ChevronLeft', 16)}</button>${visits(pass, layer)}<button class="square" data-action="nextLayer" aria-label="Next visit" ${layer === visitCount(pass) ? 'disabled' : ''}>${icon('ChevronRight', 16)}</button></div>
 ${v.isCore ? `<div class="pass-switch">${Array.from({ length: pass.loop_passes }, (_, i) => `<button data-visit="${v.phys + 1 + 12 * i}" aria-pressed="${v.passIdx === i + 1}">P${i + 1}</button>`).join('')}</div>` : ''}
 </div>
 <div class="ins-block"><div class="ins-line"><strong class="ins-title">Surgery</strong>${scopeBar(v, scope)}${reset}</div>
 ${slider('attn_scale', 'Attention', 'Bypass')}${slider('moe_scale', 'MoE', 'Bypass')}
 ${v.hasMessages ? slider('msg_scale', 'Message', 'Block') + slider('msg_bank_mid_weight', 'Mid L12 share', 'Auto') : ''}
 ${s.live ? '' : '<div class="note">Load WebGPU or run <code>npm run live</code></div>'}</div>
 <div class="ins-block"><div class="ins-line"><button class="ins-title" data-action="experts">Expert routing ${icon('ArrowUpRight', 14)}</button><span class="note">${s.native?.num_experts_per_tok ?? 8} / ${s.native?.n_routed_experts ?? 128} active</span></div>
 <div class="expert-key"><span>Click any tile to pin or ban</span><b>Routed</b> · <b>Pinned</b> · <b>Banned</b></div>
 ${expertMap(info, v, null, true)}
 <div class="ins-line"><button class="quiet" data-action="vector">${esc(clean(pass.text).slice(0, 12))} · 2,304 dims</button><button class="quiet" data-action="residual">Block AttnRes ↗</button></div></div>
 <div class="ins-block lab-links">${[
   ['attention', 'Attention & Sinks', 'AudioLines'],
   ['loop', 'Loop & Messages', 'Repeat2'],
   ['matrices', 'Weight Editor', 'Grid3x3'],
   ['flow', 'Matrix flow', 'Workflow'],
 ]
   .map(([k, label, i]) => `<button data-action="${k}">${icon(i, 15)}${label}</button>`)
   .join('')}</div>`
}
