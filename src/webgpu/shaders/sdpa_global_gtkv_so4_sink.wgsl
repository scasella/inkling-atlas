// sdpa_global_gtkv_so4_sink.wgsl
// Exact 8-Global-Pass SO(4) 4-Bit GT-KV Attention (<= 128 MiB @ 128K) + Learned Attention Sinks!
// Strictly <= 7 storage buffers per shader stage for 100% Chrome + Safari WebGPU compatibility!
// Combines K & V into unified `kv_data` ([0..half-1]=K, [half..]=V) and `kv_sb` ([0..half-1]=K, [half..]=V).

struct SO4Params {
    n_heads: u32,
    head_dim: u32,
    inverse: u32,  // 0=forward (x @ R_64), 1=inverse (x @ R_64^T)
    _pad: u32,
};

@group(0) @binding(0) var<uniform> so4_p: SO4Params;
@group(0) @binding(1) var<storage, read> so4_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> so4_out: array<f32>;

var<workgroup> so4_a: array<f32, 64>;
var<workgroup> so4_b: array<f32, 64>;

fn l4_step(v: vec4<f32>, inv: u32) -> vec4<f32> {
    if (inv == 0u) {
        return 0.5 * vec4<f32>(
             v.x + v.y + v.z + v.w,
            -v.x + v.y + v.z - v.w,
            -v.x - v.y + v.z + v.w,
            -v.x + v.y - v.z + v.w
        );
    } else {
        return 0.5 * vec4<f32>(
             v.x - v.y - v.z - v.w,
             v.x + v.y - v.z + v.w,
             v.x + v.y + v.z - v.w,
             v.x - v.y + v.z + v.w
        );
    }
}

@compute @workgroup_size(64, 1, 1)
fn so4_r64_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let n_grp = so4_p.head_dim / 64u;
    let total_blks = so4_p.n_heads * n_grp;
    let blk = wid.x;
    if (blk >= total_blks) { return; }
    let base = blk * 64u;
    so4_a[tid] = so4_in[base + tid];
    workgroupBarrier();

    if (tid < 16u) {
        let i = tid * 4u;
        let r = l4_step(vec4<f32>(so4_a[i], so4_a[i+1u], so4_a[i+2u], so4_a[i+3u]), so4_p.inverse);
        so4_b[i] = r.x; so4_b[i+1u] = r.y; so4_b[i+2u] = r.z; so4_b[i+3u] = r.w;
    }
    workgroupBarrier();

    if (tid < 16u) {
        let g = tid >> 2u;
        let s = tid & 3u;
        let i = g * 16u + s;
        let r = l4_step(vec4<f32>(so4_b[i], so4_b[i+4u], so4_b[i+8u], so4_b[i+12u]), so4_p.inverse);
        so4_a[i] = r.x; so4_a[i+4u] = r.y; so4_a[i+8u] = r.z; so4_a[i+12u] = r.w;
    }
    workgroupBarrier();

    if (tid < 16u) {
        let i = tid;
        let r = l4_step(vec4<f32>(so4_a[i], so4_a[i+16u], so4_a[i+32u], so4_a[i+48u]), so4_p.inverse);
        so4_b[i] = r.x; so4_b[i+16u] = r.y; so4_b[i+32u] = r.z; so4_b[i+48u] = r.w;
    }
    workgroupBarrier();

    so4_out[base + tid] = so4_b[tid];
}

// 2. Write rotated K & V into unified `kv_data` + `kv_sb` (either 4-bit GT-KV or exact FP32!)
//    Storage buffers: 5 (<= 8 Safari limit!)
struct GTKVWriteParams {
    n_kv: u32,
    head_dim: u32,
    max_slots: u32,
    write_slot: u32,
    q_pos: u32,
    quant_mode: u32, // 1=4-bit GT-KV, 0=FP32 exact
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> kw_p: GTKVWriteParams;
@group(0) @binding(1) var<storage, read> k_rot: array<f32>;
@group(0) @binding(2) var<storage, read> v_rot: array<f32>;
@group(0) @binding(3) var<storage, read_write> kv_data: array<u32>; // [0..half-1]=K, [half..]=V
@group(0) @binding(4) var<storage, read_write> kv_sb: array<u32>;   // [0..half-1]=K sb, [half..]=V sb
@group(0) @binding(5) var<storage, read_write> kept_pos: array<i32>;

var<workgroup> q4_k: array<f32, 64>;
var<workgroup> q4_v: array<f32, 64>;
var<workgroup> q4_mink: array<f32, 64>;
var<workgroup> q4_maxk: array<f32, 64>;
var<workgroup> q4_minv: array<f32, 64>;
var<workgroup> q4_maxv: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn gtkv_write_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let n_grp = kw_p.head_dim / 64u;
    let h = wid.x / n_grp;
    let g = wid.x % n_grp;
    if (h >= kw_p.n_kv) { return; }

    let src = h * kw_p.head_dim + g * 64u + tid;
    let kv = k_rot[src];
    let vv = v_rot[src];
    let slot_idx = h * kw_p.max_slots + kw_p.write_slot;
    let total_slots = kw_p.n_kv * kw_p.max_slots;

    if (kw_p.quant_mode == 0u) {
        let half_words = total_slots * kw_p.head_dim;
        let dst = slot_idx * kw_p.head_dim + g * 64u + tid;
        kv_data[dst] = bitcast<u32>(kv);
        kv_data[half_words + dst] = bitcast<u32>(vv);
        if (tid == 0u && g == 0u) {
            kept_pos[slot_idx] = i32(kw_p.q_pos);
        }
        return;
    }

    q4_k[tid] = kv; q4_v[tid] = vv;
    q4_mink[tid] = kv; q4_maxk[tid] = kv;
    q4_minv[tid] = vv; q4_maxv[tid] = vv;
    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            q4_mink[tid] = min(q4_mink[tid], q4_mink[tid + s]);
            q4_maxk[tid] = max(q4_maxk[tid], q4_maxk[tid + s]);
            q4_minv[tid] = min(q4_minv[tid], q4_minv[tid + s]);
            q4_maxv[tid] = max(q4_maxv[tid], q4_maxv[tid + s]);
        }
        workgroupBarrier();
    }

    // Floor at 2^-14 (6.103515625e-5, exact smallest positive normal IEEE-754 binary16, 0x0400)
    // so pack2x16float never underflows or flushes subnormal scales to 0.0 on any WebGPU device.
    let sk_raw = max((q4_maxk[0] - q4_mink[0]) / 15.0, 6.103515625e-5);
    let bk_raw = q4_mink[0];
    let sv_raw = max((q4_maxv[0] - q4_minv[0]) / 15.0, 6.103515625e-5);
    let bv_raw = q4_minv[0];

    // Pre-round (scale, bias) to exact binary16 before quantizing K and V so the 4-bit
    // nibbles compensate for FP16 scale and bias rounding error.
    let sbk_packed = pack2x16float(vec2<f32>(sk_raw, bk_raw));
    let sbk_f16 = unpack2x16float(sbk_packed);
    let sk = sbk_f16.x;
    let bk = sbk_f16.y;

    let sbv_packed = pack2x16float(vec2<f32>(sv_raw, bv_raw));
    let sbv_f16 = unpack2x16float(sbv_packed);
    let sv = sbv_f16.x;
    let bv = sbv_f16.y;

    let half_sb = total_slots * n_grp;
    let half_q4 = half_sb * 8u;
    if (tid == 0u) {
        let idx = slot_idx * n_grp + g;
        kv_sb[idx] = sbk_packed;
        kv_sb[half_sb + idx] = sbv_packed;
        if (g == 0u) {
            kept_pos[slot_idx] = i32(kw_p.q_pos);
        }
    }
    if (tid < 8u) {
        let base8 = tid * 8u;
        var wk: u32 = 0u;
        var wv: u32 = 0u;
        for (var j: u32 = 0u; j < 8u; j = j + 1u) {
            let qk = u32(clamp(round((q4_k[base8 + j] - bk) / sk), 0.0, 15.0));
            let qv = u32(clamp(round((q4_v[base8 + j] - bv) / sv), 0.0, 15.0));
            wk = wk | (qk << (j * 4u));
            wv = wv | (qv << (j * 4u));
        }
        let w_base = (slot_idx * n_grp + g) * 8u + tid;
        kv_data[w_base] = wk;
        kv_data[half_q4 + w_base] = wv;
    }
}

// 3. Fused Online-Softmax Global SDPA (4-bit SO(4) GT-KV or exact FP32) + Rel Bias + Learned Sink!
//    Storage buffers: 7 (<= 8 Safari limit!)
struct GlobalSdpaParams {
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    max_slots: u32,
    active_len: u32,
    q_pos: u32,
    scale: f32,
    rel_dtype: u32,
    quant_mode: u32,  // 1=4-bit GT-KV, 0=FP32 exact
    capture: u32,
};

@group(0) @binding(0) var<uniform> gs_p: GlobalSdpaParams;
@group(0) @binding(1) var<storage, read> g_q_rot: array<f32>;         // [n_heads * head_dim]
@group(0) @binding(2) var<storage, read> g_r_vec: array<f32>;         // [n_heads * d_rel]
@group(0) @binding(3) var<storage, read> g_rel_proj: array<u32>;      // [d_rel * rel_extent]
@group(0) @binding(4) var<storage, read> g_kv_data: array<u32>;       // [K; V]
@group(0) @binding(5) var<storage, read> g_kv_sb: array<u32>;         // [K sb; V sb]
@group(0) @binding(6) var<storage, read> g_pos_and_sinks: array<i32>; // [kept_pos(n_kv*max_slots); bitcast(sinks[n_heads])]
@group(0) @binding(7) var<storage, read_write> g_out_rot: array<f32>; // [n_heads * head_dim]

var<workgroup> gq_smem: array<f32, 128>;
var<workgroup> gr_smem: array<f32, 32>;
var<workgroup> g_tile_sc: array<f32, 128>;
var<workgroup> g_red: array<f32, 128>;

fn read_grp(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) { return bitcast<f32>(g_rel_proj[idx]); }
    else if (mode == 1u) {
        let p = unpack2x16float(g_rel_proj[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = g_rel_proj[idx >> 1u];
        let h = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(h << 16u);
    }
}

@compute @workgroup_size(128, 1, 1)
fn global_sdpa_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let h = wid.x;
    if (h >= gs_p.n_heads) { return; }
    let D = gs_p.head_dim;
    let n_grp = D / 64u;
    let kv_h = h / (gs_p.n_heads / gs_p.n_kv);
    let S = gs_p.active_len;
    let total_slots = gs_p.n_kv * gs_p.max_slots;
    let half_sb = total_slots * n_grp;
    let half_q4 = half_sb * 8u;
    let half_f32 = total_slots * D;

    if (tid < D) { gq_smem[tid] = g_q_rot[h * D + tid]; }
    if (tid < gs_p.d_rel) { gr_smem[tid] = g_r_vec[h * gs_p.d_rel + tid]; }
    workgroupBarrier();

    // Online softmax seeded with query-dependent learned attention sink (K=0, V=0, logit=sink_logit)
    let sink_logit = bitcast<f32>(g_pos_and_sinks[total_slots + h]);
    var m_run: f32 = sink_logit;
    var l_run: f32 = 1.0;
    var o_acc: f32 = 0.0;
    let trace_base = gs_p.n_heads * D + h * (S + 1u);

    for (var t0: u32 = 0u; t0 < S; t0 = t0 + 128u) {
        let t_cnt = min(128u, S - t0);
        let s = t0 + tid;
        var sc: f32 = -1e30;
        if (tid < t_cnt) {
            let slot_idx = kv_h * gs_p.max_slots + s;
            let k_pos = g_pos_and_sinks[slot_idx];
            let dist = i32(gs_p.q_pos) - k_pos;
            if (dist >= 0) {
                var dot: f32 = 0.0;
                if (gs_p.quant_mode == 1u) {
                    for (var g: u32 = 0u; g < n_grp; g = g + 1u) {
                        let sb = unpack2x16float(g_kv_sb[slot_idx * n_grp + g]);
                        let w_base = (slot_idx * n_grp + g) * 8u;
                        for (var wj: u32 = 0u; wj < 8u; wj = wj + 1u) {
                            let word = g_kv_data[w_base + wj];
                            let d0 = g * 64u + wj * 8u;
                            for (var nj: u32 = 0u; nj < 8u; nj = nj + 1u) {
                                let qv = f32((word >> (nj * 4u)) & 0xFu);
                                dot = dot + gq_smem[d0 + nj] * (qv * sb.x + sb.y);
                            }
                        }
                    }
                } else {
                    let kb = slot_idx * D;
                    for (var d: u32 = 0u; d < D; d = d + 1u) {
                        dot = dot + gq_smem[d] * bitcast<f32>(g_kv_data[kb + d]);
                    }
                }
                sc = dot * gs_p.scale;
                if (u32(dist) < gs_p.rel_extent) {
                    var rb: f32 = 0.0;
                    for (var dr: u32 = 0u; dr < gs_p.d_rel; dr = dr + 1u) {
                        rb = rb + gr_smem[dr] * read_grp(dr * gs_p.rel_extent + u32(dist), gs_p.rel_dtype);
                    }
                    sc = sc + rb;
                }
            }
        }
        // Each lane also normalizes its own slots after the final tile.
        if (gs_p.capture != 0u && tid < t_cnt) { g_out_rot[trace_base + s] = sc; }
        g_tile_sc[tid] = sc;
        g_red[tid] = sc;
        workgroupBarrier();

        for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
            if (tid < st) { g_red[tid] = max(g_red[tid], g_red[tid + st]); }
            workgroupBarrier();
        }
        let m_tile = g_red[0];
        // Finish reading the tile maximum before reusing g_red for the sum.
        workgroupBarrier();
        let m_new = max(m_run, m_tile);
        let alpha = exp(m_run - m_new);

        var p_tid: f32 = 0.0;
        if (tid < t_cnt && g_tile_sc[tid] > -1e20) {
            p_tid = exp(g_tile_sc[tid] - m_new);
        }
        g_tile_sc[tid] = p_tid;
        g_red[tid] = p_tid;
        workgroupBarrier();
        for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
            if (tid < st) { g_red[tid] = g_red[tid] + g_red[tid + st]; }
            workgroupBarrier();
        }
        let l_tile = g_red[0];

        o_acc = o_acc * alpha;
        if (tid < D) {
            let g = tid / 64u;
            let in_g = tid % 64u;
            let wj = in_g >> 3u;
            let nj_sh = (in_g & 7u) * 4u;
            for (var j: u32 = 0u; j < t_cnt; j = j + 1u) {
                let w = g_tile_sc[j];
                if (w > 0.0) {
                    let slot_idx = kv_h * gs_p.max_slots + (t0 + j);
                    var v_val: f32 = 0.0;
                    if (gs_p.quant_mode == 1u) {
                        let sb = unpack2x16float(g_kv_sb[half_sb + slot_idx * n_grp + g]);
                        let word = g_kv_data[half_q4 + (slot_idx * n_grp + g) * 8u + wj];
                        v_val = f32((word >> nj_sh) & 0xFu) * sb.x + sb.y;
                    } else {
                        v_val = bitcast<f32>(g_kv_data[half_f32 + slot_idx * D + tid]);
                    }
                    o_acc = o_acc + w * v_val;
                }
            }
        }
        l_run = l_run * alpha + l_tile;
        m_run = m_new;
        workgroupBarrier();
    }

    let inv_l = 1.0 / max(l_run, 1e-30);
    if (gs_p.capture != 0u) {
        for (var s = tid; s < S; s += 128u) {
            g_out_rot[trace_base + s] = exp(g_out_rot[trace_base + s] - m_run) * inv_l;
        }
        if (tid == 0u) { g_out_rot[trace_base + S] = exp(sink_logit - m_run) * inv_l; }
    }
    if (tid < D) {
        g_out_rot[h * D + tid] = o_acc * inv_l;
    }
}

struct GateMulParams {
    n_elem: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> gm_p: GateMulParams;
@group(0) @binding(1) var<storage, read_write> gm_out: array<f32>;
@group(0) @binding(2) var<storage, read> gm_gate: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn apply_attn_gate_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= gm_p.n_elem) { return; }
    let g = gm_gate[i];
    gm_out[i] = gm_out[i] * (1.0 / (1.0 + exp(-g)));
}
