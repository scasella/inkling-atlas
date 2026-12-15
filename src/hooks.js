export function resolveHook(hooks, v) {
  const result = {}
  for (const h of [hooks.passes?.[v.passIdx], hooks.layers?.[v.phys], hooks.visits?.[v.idx]]) {
    for (const [key, value] of Object.entries(h ?? {})) {
      if (Array.isArray(value)) result[key] = [...new Set([...(result[key] ?? []), ...value])]
      else if (key === 'neuron_edits') {
        const experts = (result.neuron_edits ??= {})
        for (const [id, neurons] of Object.entries(value)) experts[id] = { ...experts[id], ...neurons }
      } else if (value && typeof value === 'object') result[key] = { ...result[key], ...value }
      else result[key] = value
    }
  }
  return result
}
