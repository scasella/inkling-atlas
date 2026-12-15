import { deflateSync, inflateSync } from 'fflate'
import { model, shapes, visitCount, visitInfo } from './model.js'
import { resolveSchedule } from './webgpu/trace.js'
import { integer, finite } from './webgpu/overlay.js'

const maxHash = 32768,
  maxBytes = 65536
const check = value => {
  if (!value) throw Error('This shared recipe is invalid or exceeds the size limit.')
}
const promptText = text => typeof text === 'string' && text.trim()
function fields(obj, allowed) {
  check(obj && Object.getPrototypeOf(obj) === Object.prototype)
  for (const key of Object.keys(obj)) check(allowed.includes(key))
}

function validateEdit(spec) {
  const basic = ['key', 'op', 'expert_id']
  const slice = ['row_start', 'row_end', 'col_start', 'col_end', 'head_idx']
  const options = {
    scale: ['scale'],
    scale_slice: ['scale', ...slice],
    zero_slice: slice,
    set_cells: ['cells'],
    add_noise: ['seed', 'std', ...slice],
    leace_clamp: [
      'projections',
      'layer_ids',
      'positive_prompts',
      'negative_prompts',
      'alpha',
      'max_rank',
      'ridge_frac',
    ],
  }
  check(typeof spec?.op === 'string' && Object.hasOwn(options, spec.op))
  const { op, key } = spec
  fields(spec, [...basic, ...options[op]])
  if (op === 'leace_clamp') {
    for (const prompts of [spec.positive_prompts, spec.negative_prompts])
      check(Array.isArray(prompts) && prompts.length && prompts.every(promptText))
    const parts = spec.projections ?? [key]
    check(Array.isArray(parts) && parts.length)
    let defaultLayer
    for (const part of parts) {
      const match =
        typeof part === 'string' &&
        /^(?:layers\.(\d+)\.)?(?:(?:self_attn\.)?(?:[qkvro]|gate|sink)_proj|mlp\.gate_weight)$/.exec(part)
      check(match)
      if (match[1] != null) defaultLayer ??= integer(+match[1], 0, 23)
    }
    const layers = spec.layer_ids ?? [defaultLayer]
    check(Array.isArray(layers) && layers.length && layers.length === new Set(layers).size)
    layers.forEach(i => integer(i, 0, 23))
    check(
      spec.expert_id == null &&
        (key === undefined || (typeof key === 'string' && Object.hasOwn(shapes, key))),
    )
    if ('alpha' in spec) finite(spec.alpha)
    if ('ridge_frac' in spec) check(finite(spec.ridge_frac) > 0)
    if ('max_rank' in spec) integer(spec.max_rank, 1, model.hidden_size)
    return
  }
  check(typeof key === 'string' && Object.hasOwn(shapes, key))
  const expert = key.includes('.switch_mlp.')
  if ('expert_id' in spec) {
    check(expert)
    integer(spec.expert_id, 0, model.n_routed_experts - 1)
  }
  const dims = shapes[key].slice(Number(expert))
  const size = dims.reduce((a, b) => a * b, 1)
  const rows = dims.length === 1 ? 1 : dims.at(-1) === 1 ? dims[0] : size / dims.at(-1)
  const cols = size / rows
  if (op.startsWith('scale')) finite(spec.scale)
  if (op === 'add_noise') {
    check(finite(spec.std) >= 0)
    if ('seed' in spec) integer(spec.seed, 0, Number.MAX_SAFE_INTEGER)
  }
  if (op === 'set_cells') {
    check(Array.isArray(spec.cells) && spec.cells.length)
    for (const cell of spec.cells) {
      check(Array.isArray(cell) && cell.length === 3)
      integer(cell[0], 0, rows - 1)
      integer(cell[1], 0, cols - 1)
      finite(cell[2])
    }
  }
  if ('head_idx' in spec) {
    check(/\.self_attn\.[qo]_proj$/.test(key) && !slice.slice(0, 4).some(k => k in spec))
    integer(spec.head_idx, 0, model.num_attention_heads - 1)
  }
  for (const [axis, n] of [
    ['row', rows],
    ['col', cols],
  ]) {
    const start = axis + '_start',
      end = axis + '_end'
    if (start in spec) integer(spec[start], 0, n - 1)
    if (end in spec) integer(spec[end], (spec[start] ?? 0) + 1, n)
  }
}

function validate(recipe) {
  fields(recipe, ['v', 'prompt', 'tokens', 'chat_mode', 'loop_passes', 'hooks', 'weight_edits'])
  check(recipe.v === 1 && promptText(recipe.prompt) && typeof recipe.chat_mode === 'boolean')
  integer(recipe.tokens, 0, 16)
  integer(recipe.loop_passes, 1, 9)
  const schedule = Array.from({ length: visitCount(recipe) }, (_, i) => ({
    li: visitInfo(i + 1, recipe).phys,
  }))
  resolveSchedule(model, schedule, recipe.hooks)
  check(Array.isArray(recipe.weight_edits))
  recipe.weight_edits.forEach(validateEdit)
  return recipe
}

const base64 = data =>
  btoa(String.fromCharCode(...data))
    .replaceAll('+', '-')
    .replaceAll('/', '_')
    .replace(/=+$/, '')
export function encodeRecipe(recipe) {
  const bytes = new TextEncoder().encode(JSON.stringify(validate(recipe)))
  check(bytes.length <= maxBytes)
  const encoded = base64(deflateSync(bytes))
  check(encoded.length <= maxHash)
  return '#recipe=' + encoded
}

export function decodeRecipe(hash) {
  try {
    if (typeof hash !== 'string' || !hash.startsWith('#recipe=') || hash.length > maxHash + 8) return null
    const encoded = hash.slice(8)
    check(/^[A-Za-z0-9_-]+$/.test(encoded))
    const compressed = Uint8Array.from(atob(encoded.replaceAll('-', '+').replaceAll('_', '/')), c =>
      c.charCodeAt(0),
    )
    check(base64(compressed) === encoded)
    // One sentinel byte distinguishes oversized streams from valid boundary-sized JSON.
    const bytes = inflateSync(compressed, { out: new Uint8Array(maxBytes + 1) })
    check(bytes.length <= maxBytes)
    return validate(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)))
  } catch {
    return null
  }
}

export function shareBanner(s) {
  return s.sharedRecipe
    ? `<div class="shared-recipe row"><strong>Shared recipe ready</strong><span class="fine">${s.live ? 'Applying this replaces your current stack.' : 'Connect a live engine to load and run it.'}</span>
    <button class="run" data-apply-recipe ${s.live ? '' : 'disabled'}>Apply shared recipe</button></div>`
    : ''
}
