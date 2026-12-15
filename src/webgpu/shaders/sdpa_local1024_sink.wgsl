// sdpa_local1024_sink.wgsl
// Exact Local Sliding-Window Attention (40 visits in Inkling-2-Mini):
//   - Rotating ring KV cache (window = sliding_window_size, up to 1024)
//   - Banded relative positional bias r @ rel_proj[:, dist]
//   - Query-dependent learned attention sink sink_proj(x) in softmax denominator
//   - Post-attention sigmoid(gate_proj(x)) output gate!

struct LocalUpdateParams {
    n_kv: u32,
    head_dim: u32,
    window_size: u32,
    write_slot: u32,
    q_pos: u32,
    f16_kv: u32,  // 0=f32, 1=packed f16 pairs in u32 (2x VRAM savings!)
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> lu_p: LocalUpdateParams;
@group(0) @binding(1) var<storage, read> k_new: array<f32>;         // [n_kv * head_dim]
@group(0) @binding(2) var<storage, read> v_new: array<f32>;         // [n_kv * head_dim]
@group(0) @binding(3) var<storage, read_write> k_cache: array<u32>; // f32 bitcast OR packed f16 pairs
@group(0) @binding(4) var<storage, read_write> v_cache: array<u32>;
@group(0) @binding(5) var<storage, read_write> pos_cache: array<i32>; // [window_size]

@compute @workgroup_size(128, 1, 1)
fn local_kv_write_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx == 0u) {
        pos_cache[lu_p.write_slot] = i32(lu_p.q_pos);
    }
    if (lu_p.f16_kv != 0u) {
        let half_d = lu_p.head_dim >> 1u;
        let total_pairs = lu_p.n_kv * half_d;
        if (idx >= total_pairs) { return; }
        let h = idx / half_d;
        let dp = idx % half_d;
        let src = idx << 1u;
        let dst = (h * lu_p.window_size + lu_p.write_slot) * half_d + dp;
        k_cache[dst] = pack2x16float(vec2<f32>(k_new[src], k_new[src + 1u]));
        v_cache[dst] = pack2x16float(vec2<f32>(v_new[src], v_new[src + 1u]));
    } else {
        let total = lu_p.n_kv * lu_p.head_dim;
        if (idx >= total) { return; }
        let h = idx / lu_p.head_dim;
        let d = idx % lu_p.head_dim;
        let dst = (h * lu_p.window_size + lu_p.write_slot) * lu_p.head_dim + d;
        k_cache[dst] = bitcast<u32>(k_new[idx]);
        v_cache[dst] = bitcast<u32>(v_new[idx]);
    }
}

// Local SDPA + Rel Bias + Learned Sink + Output Gate
// 1 workgroup of 128 threads per query head `h`!
struct LocalSdpaParams {
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    window_size: u32,
    active_len: u32,
    q_pos: u32,
    scale: f32,
    rel_dtype: u32,
    f16_kv: u32,
    capture: u32,
};

@group(0) @binding(0) var<uniform> ls_p: LocalSdpaParams;
@group(0) @binding(1) var<storage, read> q_vec: array<f32>;         // [n_heads * head_dim]
@group(0) @binding(2) var<storage, read> r_vec: array<f32>;         // [n_heads * d_rel]
@group(0) @binding(3) var<storage, read> rel_proj: array<u32>;      // [d_rel * rel_extent]
@group(0) @binding(4) var<storage, read> ls_k_cache: array<u32>;    // f32 bitcast OR packed f16 pairs
@group(0) @binding(5) var<storage, read> ls_v_cache: array<u32>;
@group(0) @binding(6) var<storage, read> ls_pos_cache: array<i32>;  // [window_size]
@group(0) @binding(7) var<storage, read> sinks_and_gate: array<f32>; // [0..n_heads-1]=sinks, [n_heads..]=gate_proj(x)
@group(0) @binding(8) var<storage, read_write> out_vec: array<f32>;  // [n_heads * head_dim]

var<workgroup> q_smem: array<f32, 128>;
var<workgroup> r_smem: array<f32, 32>;
var<workgroup> score_smem: array<f32, 1024>;
var<workgroup> red_smem: array<f32, 128>;

fn read_rp(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) { return bitcast<f32>(rel_proj[idx]); }
    else if (mode == 1u) {
        let p = unpack2x16float(rel_proj[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = rel_proj[idx >> 1u];
        let h = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(h << 16u);
    }
}

@compute @workgroup_size(128, 1, 1)
fn local_sdpa_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let h = wid.x;
    if (h >= ls_p.n_heads) { return; }
    let D = ls_p.head_dim;
    let half_d = D >> 1u;
    let kv_h = h / (ls_p.n_heads / ls_p.n_kv);
    let S = ls_p.active_len;

    if (tid < D) { q_smem[tid] = q_vec[h * D + tid]; }
    if (tid < ls_p.d_rel) { r_smem[tid] = r_vec[h * ls_p.d_rel + tid]; }
    workgroupBarrier();

    // 1. Compute scores for all S active ring slots in parallel (each thread handles slots tid, tid+128, ...)
    let kv_base_f32 = kv_h * ls_p.window_size * D;
    let kv_base_f16 = kv_h * ls_p.window_size * half_d;
    var local_max: f32 = -1e30;
    for (var s: u32 = tid; s < S; s = s + 128u) {
        let k_pos = ls_pos_cache[s];
        let dist = i32(ls_p.q_pos) - k_pos;
        var sc: f32 = -1e30;
        if (dist >= 0 && u32(dist) < ls_p.window_size) {
            var dot: f32 = 0.0;
            if (ls_p.f16_kv != 0u) {
                let kb = kv_base_f16 + s * half_d;
                for (var dp: u32 = 0u; dp < half_d; dp = dp + 1u) {
                    let kp = unpack2x16float(ls_k_cache[kb + dp]);
                    dot = dot + q_smem[dp * 2u] * kp.x + q_smem[dp * 2u + 1u] * kp.y;
                }
            } else {
                let kb = kv_base_f32 + s * D;
                for (var d: u32 = 0u; d < D; d = d + 1u) {
                    dot = dot + q_smem[d] * bitcast<f32>(ls_k_cache[kb + d]);
                }
            }
            sc = dot * ls_p.scale;
            if (u32(dist) < ls_p.rel_extent) {
                var rb: f32 = 0.0;
                for (var dr: u32 = 0u; dr < ls_p.d_rel; dr = dr + 1u) {
                    rb = rb + r_smem[dr] * read_rp(dr * ls_p.rel_extent + u32(dist), ls_p.rel_dtype);
                }
                sc = sc + rb;
            }
        }
        score_smem[s] = sc;
        local_max = max(local_max, sc);
    }

    let sink_logit = sinks_and_gate[h];
    if (tid == 0u) {
        local_max = max(local_max, sink_logit);
    }

    red_smem[tid] = local_max;
    workgroupBarrier();
    for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
        if (tid < st) { red_smem[tid] = max(red_smem[tid], red_smem[tid + st]); }
        workgroupBarrier();
    }
    let m_val = red_smem[0];
    // Every lane must read the maximum before lane zero reuses it for the sum.
    workgroupBarrier();

    var local_sum: f32 = 0.0;
    for (var s: u32 = tid; s < S; s = s + 128u) {
        var p: f32 = 0.0;
        if (score_smem[s] > -1e20) {
            p = exp(score_smem[s] - m_val);
        }
        score_smem[s] = p;
        local_sum = local_sum + p;
    }
    if (tid == 0u) {
        local_sum = local_sum + exp(sink_logit - m_val);
    }
    red_smem[tid] = local_sum;
    workgroupBarrier();
    for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
        if (tid < st) { red_smem[tid] = red_smem[tid] + red_smem[tid + st]; }
        workgroupBarrier();
    }
    let inv_denom = 1.0 / max(red_smem[0], 1e-30);
    // Use the tail of the existing output binding (eight storage bindings total).
    if (ls_p.capture != 0u) {
        let base = ls_p.n_heads * D + h * (S + 1u);
        for (var s = tid; s < S; s += 128u) {
            out_vec[base + s] = score_smem[s] * inv_denom;
        }
        if (tid == 0u) { out_vec[base + S] = exp(sink_logit - m_val) * inv_denom; }
    }

    if (tid < D) {
        var acc: f32 = 0.0;
        let dp = tid >> 1u;
        let is_hi = (tid & 1u) != 0u;
        for (var s: u32 = 0u; s < S; s = s + 1u) {
            let w = score_smem[s] * inv_denom;
            var vv: f32 = 0.0;
            if (ls_p.f16_kv != 0u) {
                let vp = unpack2x16float(ls_v_cache[kv_base_f16 + s * half_d + dp]);
                vv = select(vp.x, vp.y, is_hi);
            } else {
                vv = bitcast<f32>(ls_v_cache[kv_base_f32 + s * D + tid]);
            }
            acc = acc + w * vv;
        }
        let g = sinks_and_gate[ls_p.n_heads + h * D + tid];
        let sig_g = 1.0 / (1.0 + exp(-g));
        out_vec[h * D + tid] = acc * sig_g;
    }
}
