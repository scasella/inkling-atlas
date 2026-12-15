// router_top8_softcap.wgsl
// Exact Inkling-2-Mini MoE Router (top-K with e_score_correction_bias & route_scale),
// SoftcappedSwiGLU (gate_cap=4.0, up_cap=25.0), route combiner, and general f16/bf16/f32 matvec.

struct MatvecParams {
    K: u32,
    N: u32,
    dtype_mode: u32,  // 0=f32, 1=f16_packed, 2=bf16_packed
    round_half: u32,
};

@group(0) @binding(0) var<uniform> mv_p: MatvecParams;
@group(0) @binding(1) var<storage, read> mv_x: array<f32>;
@group(0) @binding(2) var<storage, read> mv_w: array<u32>;
@group(0) @binding(3) var<storage, read_write> mv_y: array<f32>;

var<workgroup> mv_red: array<f32, 128>;

fn read_w_elem(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) {
        return bitcast<f32>(mv_w[idx]);
    } else if (mode == 1u) {
        let p = unpack2x16float(mv_w[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = mv_w[idx >> 1u];
        let half_u = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(half_u << 16u);
    }
}

@compute @workgroup_size(128, 1, 1)
fn matvec_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row = wid.x;
    if (row >= mv_p.N) { return; }
    let K = mv_p.K;
    let base = row * K;
    var acc: f32 = 0.0;
    for (var i: u32 = tid; i < K; i = i + 128u) {
        var value = mv_x[i];
        if (mv_p.round_half != 0u) { value = quantizeToF16(value); }
        acc = acc + value * read_w_elem(base + i, mv_p.dtype_mode);
    }
    mv_red[tid] = acc;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { mv_red[tid] = mv_red[tid] + mv_red[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        mv_y[row] = select(mv_red[0], quantizeToF16(mv_red[0]), mv_p.round_half != 0u);
    }
}

// Top-K MoE Router: exact sigmoid(logits), top_k by (scores + bias), normalized weights * route_scale
struct RouterParams {
    n_experts: u32,
    top_k: u32,
    route_scale: f32,
    temperature: f32,
    hook_offset: u32,
    capture: u32,
};

@group(0) @binding(0) var<uniform> rp: RouterParams;
@group(0) @binding(1) var<storage, read> router_logits: array<f32>;
@group(0) @binding(2) var<storage, read> router_bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> top_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> top_weights: array<f32>;
@group(0) @binding(5) var<storage, read> route_edits: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn router_topk_main() {
    let E = rp.n_experts;
    let K = rp.top_k;
    var scores: array<f32, 256>;
    var keys: array<f32, 256>;
    var used: array<u32, 256>;
    for (var e: u32 = 0u; e < E; e = e + 1u) {
        let s = 1.0 / (1.0 + exp(-router_logits[e] / rp.temperature));
        if (rp.capture != 0u) { top_weights[2u * K + e] = s; }
        scores[e] = s;
        keys[e] = s + router_bias[e];
        if (rp.hook_offset != 0u) { keys[e] += route_edits[rp.hook_offset + e]; }
        used[e] = 0u;
    }
    var w_sum: f32 = 0.0;
    for (var k: u32 = 0u; k < K; k = k + 1u) {
        var best_e: u32 = 0u;
        var best_v: f32 = -1e30;
        for (var e: u32 = 0u; e < E; e = e + 1u) {
            if (used[e] == 0u && keys[e] > best_v) {
                best_v = keys[e];
                best_e = e;
            }
        }
        used[best_e] = 1u;
        top_indices[k] = best_e;
        top_weights[k] = scores[best_e];
        w_sum = w_sum + scores[best_e];
    }
    let scale = rp.route_scale / (w_sum + 1e-20);
    for (var k: u32 = 0u; k < K; k = k + 1u) {
        var weight = top_weights[k] * scale;
        if (w_sum == 0.0) {
            weight = rp.route_scale / f32(K);
        } else if (rp.temperature != 1.0) {
            weight = (top_weights[k] / max(w_sum, 1e-38)) * rp.route_scale;
        }
        if (rp.capture != 0u) { top_weights[K + k] = weight / rp.route_scale; }
        if (rp.hook_offset != 0u) { weight *= route_edits[rp.hook_offset + E + top_indices[k]]; }
        top_weights[k] = weight;
    }
}

// SoftcappedSwiGLU: tanh(gate/gate_cap)*gate_cap * sigmoid(gate) * tanh(up/up_cap)*up_cap
struct SoftcapParams {
    n_elem: u32,
    gate_cap: f32,
    up_cap: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> sp: SoftcapParams;
@group(0) @binding(1) var<storage, read> up_in: array<f32>;
@group(0) @binding(2) var<storage, read> gate_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> act_out: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn softcap_swiglu_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.n_elem) { return; }
    let g = gate_in[i];
    let u = up_in[i];
    let sig_g = 1.0 / (1.0 + exp(-g));
    let g_c = tanh(g / sp.gate_cap) * sp.gate_cap * sig_g;
    let u_c = tanh(u / sp.up_cap) * sp.up_cap;
    act_out[i] = g_c * u_c;
}

// Combine top-K expert outputs weighted by top_weights
struct CombineParams {
    dim: u32,
    top_k: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> cp: CombineParams;
@group(0) @binding(1) var<storage, read> expert_outs: array<f32>;  // [top_k * dim]
@group(0) @binding(2) var<storage, read> route_w: array<f32>;      // [top_k]
@group(0) @binding(3) var<storage, read_write> combined: array<f32>; // [dim]

@compute @workgroup_size(128, 1, 1)
fn combine_routes_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= cp.dim) { return; }
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < cp.top_k; k = k + 1u) {
        acc = acc + expert_outs[k * cp.dim + d] * route_w[k];
    }
    combined[d] = acc;
}

// Zero-IPC Full-GPU Desktop Turbo slot resolver:
// Reads top_indices[0..top_k-1] and lookup table expert_map[0..2*n_experts-1]
// ([0..E-1] = hot_slot or -1, [E..2E-1] = cold_slot or -1) directly on GPU!
struct ResolveSlotsParams {
    n_experts: u32,
    top_k: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> rsl_p: ResolveSlotsParams;
@group(0) @binding(1) var<storage, read> rsl_top_idx: array<u32>;
@group(0) @binding(2) var<storage, read> rsl_map: array<i32>;
@group(0) @binding(3) var<storage, read_write> rsl_hot_slots: array<i32>;
@group(0) @binding(4) var<storage, read_write> rsl_cold_slots: array<i32>;

@compute @workgroup_size(32, 1, 1)
fn resolve_moe_slots_gpu_main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let k = lid.x;
    if (k >= rsl_p.top_k) { return; }
    let e = rsl_top_idx[k];
    rsl_hot_slots[k] = rsl_map[e];
    rsl_cold_slots[k] = rsl_map[rsl_p.n_experts + e];
}

// Masked route accumulator for bit-exact chunked multi-token prefill in hot_lru:
// Accumulates weighted expert_outs[k*dim + d] ONLY for routes k where active_slots[slot_off + k] >= 0!
struct CombineMaskedParams {
    dim: u32,
    top_k: u32,
    dst_off: u32,
    w_off: u32,
    slot_off: u32,
    clear_first: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> cmp: CombineMaskedParams;
@group(0) @binding(1) var<storage, read> cm_outs: array<f32>;
@group(0) @binding(2) var<storage, read> cm_w: array<f32>;
@group(0) @binding(3) var<storage, read> cm_slots: array<i32>;
@group(0) @binding(4) var<storage, read_write> cm_dst: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn combine_routes_masked_add_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= cmp.dim) { return; }
    var acc: f32 = select(cm_dst[cmp.dst_off + d], 0.0, cmp.clear_first != 0u);
    for (var k: u32 = 0u; k < cmp.top_k; k = k + 1u) {
        if (cm_slots[cmp.slot_off + k] >= 0) {
            acc = acc + cm_outs[k * cmp.dim + d] * cm_w[cmp.w_off + k];
        }
    }
    cm_dst[cmp.dst_off + d] = acc;
}
