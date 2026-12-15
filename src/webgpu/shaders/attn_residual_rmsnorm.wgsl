// attn_residual_rmsnorm.wgsl
// Exact RMSNorm, Blockwise Attention Residuals (n_layers_per_attn_res_block=6, normalize_values=True),
// Loop-Pass Cross-Pass Message Bank & MessageController, and Final Logit Softcap + GPU Argmax!

struct RmsParams {
    dim: u32,
    has_weight: u32,
    w_dtype: u32, // 0=f32, 1=f16, 2=bf16
    eps: f32,
};

@group(0) @binding(0) var<uniform> rn_p: RmsParams;
@group(0) @binding(1) var<storage, read> rn_x: array<f32>;
@group(0) @binding(2) var<storage, read> rn_w: array<u32>;
@group(0) @binding(3) var<storage, read_write> rn_y: array<f32>;

var<workgroup> rn_red: array<f32, 256>;

fn read_rn_w(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) { return bitcast<f32>(rn_w[idx]); }
    else if (mode == 1u) {
        let p = unpack2x16float(rn_w[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = rn_w[idx >> 1u];
        let h = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(h << 16u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn rmsnorm_main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let D = rn_p.dim;
    var sum_sq: f32 = 0.0;
    for (var i: u32 = tid; i < D; i = i + 256u) {
        let v = rn_x[i];
        sum_sq = sum_sq + v * v;
    }
    rn_red[tid] = sum_sq;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { rn_red[tid] = rn_red[tid] + rn_red[tid + s]; }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(rn_red[0] / f32(D) + rn_p.eps);
    for (var i: u32 = tid; i < D; i = i + 256u) {
        var out_v = rn_x[i] * inv_rms;
        if (rn_p.has_weight != 0u) {
            out_v = out_v * read_rn_w(i, rn_p.w_dtype);
        }
        rn_y[i] = out_v;
    }
}

// Blockwise AttentionResidual:
//   states: [n_states * dim] (blocks[0..n_blocks-1] followed by partial)
//   query:  [n_queries * dim] (n_queries = 1 for sliding/mlp/final, 3 for global attn)
//   out:    [n_queries * dim]
struct AttnResParams {
    dim: u32,
    n_states: u32,
    n_queries: u32,
    normalize_values: u32,
    eps: f32,
    capture: u32,
    override_bank: u32,
    mid: f32,
};

@group(0) @binding(0) var<uniform> ar_p: AttnResParams;
@group(0) @binding(1) var<storage, read> ar_states: array<f32>;   // [n_states * dim]
@group(0) @binding(2) var<storage, read> ar_query: array<f32>;    // [n_queries * dim] (f32)
@group(0) @binding(3) var<storage, read_write> ar_out: array<f32>; // [n_queries * dim]

var<workgroup> ar_red: array<f32, 256>;
var<workgroup> ar_inv_rms: array<f32, 16>;
var<workgroup> ar_weights: array<f32, 64>; // [n_queries * n_states], max 4 * 16

@compute @workgroup_size(256, 1, 1)
fn attn_residual_main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let D = ar_p.dim;
    let S = ar_p.n_states;
    let Q = ar_p.n_queries;

    // 1. Compute inv_rms for each state s in 0..S-1
    for (var s: u32 = 0u; s < S; s = s + 1u) {
        var sq: f32 = 0.0;
        let sb = s * D;
        for (var i: u32 = tid; i < D; i = i + 256u) {
            let v = ar_states[sb + i];
            sq = sq + v * v;
        }
        ar_red[tid] = sq;
        workgroupBarrier();
        for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
            if (tid < st) { ar_red[tid] = ar_red[tid] + ar_red[tid + st]; }
            workgroupBarrier();
        }
        if (tid == 0u) {
            ar_inv_rms[s] = inverseSqrt(ar_red[0] / f32(D) + ar_p.eps);
        }
        workgroupBarrier();
    }

    // 2. For each query q in 0..Q-1, compute scores[s] = dot(key[s], query[q]) * inv_sqrt(D), softmax over s!
    let scale = inverseSqrt(f32(D));
    for (var q: u32 = 0u; q < Q; q = q + 1u) {
        let qb = q * D;
        for (var s: u32 = 0u; s < S; s = s + 1u) {
            let sb = s * D;
            let ir = ar_inv_rms[s];
            var dot: f32 = 0.0;
            for (var i: u32 = tid; i < D; i = i + 256u) {
                dot = dot + (ar_states[sb + i] * ir) * ar_query[qb + i];
            }
            ar_red[tid] = dot;
            workgroupBarrier();
            for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
                if (tid < st) { ar_red[tid] = ar_red[tid] + ar_red[tid + st]; }
                workgroupBarrier();
            }
            if (tid == 0u) {
                ar_weights[q * S + s] = ar_red[0] * scale;
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            var mx_s: f32 = -1e30;
            for (var s: u32 = 0u; s < S; s = s + 1u) { mx_s = max(mx_s, ar_weights[q * S + s]); }
            var sm: f32 = 0.0;
            for (var s: u32 = 0u; s < S; s = s + 1u) {
                let e = exp(ar_weights[q * S + s] - mx_s);
                ar_weights[q * S + s] = e;
                sm = sm + e;
            }
            let inv_sm = 1.0 / max(sm, 1e-30);
            for (var s: u32 = 0u; s < S; s = s + 1u) {
                var weight = ar_weights[q * S + s] * inv_sm;
                if (ar_p.override_bank != 0u) { weight = select(1.0 - ar_p.mid, ar_p.mid, s == 0u); }
                ar_weights[q * S + s] = weight;
                if (ar_p.capture != 0u) { ar_out[Q * D + q * S + s] = weight; }
            }
        }
        workgroupBarrier();

        // 3. Weighted sum of keys (if normalize_values) or raw states -> ar_out[q * D + i]
        for (var i: u32 = tid; i < D; i = i + 256u) {
            var acc: f32 = 0.0;
            for (var s: u32 = 0u; s < S; s = s + 1u) {
                let w = ar_weights[q * S + s];
                let v = ar_states[s * D + i] * select(1.0, ar_inv_rms[s], ar_p.normalize_values != 0u);
                acc = acc + w * v;
            }
            ar_out[qb + i] = acc;
        }
        workgroupBarrier();
    }
}

// MessageController blend: out = (1 - tanh(forget_raw)) * x + tanh(gain_raw) * msg
struct BlendParams {
    dim: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> bp: BlendParams;
@group(0) @binding(1) var<storage, read> b_x: array<f32>;
@group(0) @binding(2) var<storage, read> b_msg: array<f32>;
@group(0) @binding(3) var<storage, read> b_f_raw: array<f32>;
@group(0) @binding(4) var<storage, read> b_g_raw: array<f32>;
@group(0) @binding(5) var<storage, read_write> b_out: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn msg_blend_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= bp.dim) { return; }
    let f = tanh(b_f_raw[i]);
    let g = tanh(b_g_raw[i]);
    b_out[i] = (1.0 - f) * b_x[i] + g * b_msg[i];
}

// Final Logit Softcap (tanh(x/cap)*cap) + Single-Pass Argmax over unpadded_vocab_size!
struct SoftcapArgmaxParams {
    unpadded_vocab: u32,
    softcap: f32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> sa_p: SoftcapArgmaxParams;
@group(0) @binding(1) var<storage, read_write> sa_logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> sa_argmax: array<u32>; // [0]=best_id, [1]=bitcast(best_val)

var<workgroup> sa_val: array<f32, 256>;
var<workgroup> sa_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn softcap_argmax_main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let V = sa_p.unpadded_vocab;
    let cap = sa_p.softcap;
    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    for (var i: u32 = tid; i < V; i = i + 256u) {
        var v = sa_logits[i];
        if (cap > 0.0) {
            v = tanh(v / cap) * cap;
            sa_logits[i] = v;
        }
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    sa_val[tid] = best_v;
    sa_idx[tid] = best_i;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            if (sa_val[tid + s] > sa_val[tid] || (sa_val[tid + s] == sa_val[tid] && sa_idx[tid + s] < sa_idx[tid])) {
                sa_val[tid] = sa_val[tid + s];
                sa_idx[tid] = sa_idx[tid + s];
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        sa_argmax[0] = sa_idx[0];
        sa_argmax[1] = bitcast<u32>(sa_val[0]);
    }
}

// In-pass 32-bit word slice copy (eliminates intra-visit copyBufferToBuffer pass splits!)
struct CopyOffsetParams {
    count: u32,
    src_off: u32,
    dst_off: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> cp_p: CopyOffsetParams;
@group(0) @binding(1) var<storage, read> cp_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> cp_dst: array<u32>;

@compute @workgroup_size(128, 1, 1)
fn copy_vec_offset_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= cp_p.count) { return; }
    cp_dst[cp_p.dst_off + i] = cp_src[cp_p.src_off + i];
}

// Fused MessageController pair-RMSNorm (replaces 4 passes + 2 copies with 1 in-pass dispatch!)
// Writes [rms_norm_no_gamma(x[x_off..x_off+D]), rms_norm_no_gamma(msg[msg_off..msg_off+D])] -> pair_out[0..2D]
struct CtrlPairParams {
    dim: u32,
    x_off: u32,
    msg_off: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> cnp_p: CtrlPairParams;
@group(0) @binding(1) var<storage, read> cnp_x: array<f32>;
@group(0) @binding(2) var<storage, read> cnp_msg: array<f32>;
@group(0) @binding(3) var<storage, read_write> cnp_out: array<f32>;

var<workgroup> cnp_red0: array<f32, 256>;
var<workgroup> cnp_red1: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn ctrl_norm_pair_main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let D = cnp_p.dim;
    var sq0: f32 = 0.0;
    var sq1: f32 = 0.0;
    for (var i: u32 = tid; i < D; i = i + 256u) {
        let vx = cnp_x[cnp_p.x_off + i];
        let vm = cnp_msg[cnp_p.msg_off + i];
        sq0 = sq0 + vx * vx;
        sq1 = sq1 + vm * vm;
    }
    cnp_red0[tid] = sq0;
    cnp_red1[tid] = sq1;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            cnp_red0[tid] = cnp_red0[tid] + cnp_red0[tid + s];
            cnp_red1[tid] = cnp_red1[tid] + cnp_red1[tid + s];
        }
        workgroupBarrier();
    }
    let inv0 = inverseSqrt(cnp_red0[0] / f32(D) + cnp_p.eps);
    let inv1 = inverseSqrt(cnp_red1[0] / f32(D) + cnp_p.eps);
    for (var i: u32 = tid; i < D; i = i + 256u) {
        cnp_out[i] = cnp_x[cnp_p.x_off + i] * inv0;
        cnp_out[D + i] = cnp_msg[cnp_p.msg_off + i] * inv1;
    }
}

// Offset-aware MessageController blend: out[i] = (1 - tanh(f[i])) * x[x_off + i] + tanh(g[i]) * msg[msg_off + i]
struct BlendOffsetParams {
    dim: u32,
    x_off: u32,
    msg_off: u32,
    _p0: u32,
};

@group(0) @binding(0) var<uniform> bpo: BlendOffsetParams;
@group(0) @binding(1) var<storage, read> bo_x: array<f32>;
@group(0) @binding(2) var<storage, read> bo_msg: array<f32>;
@group(0) @binding(3) var<storage, read> bo_f_raw: array<f32>;
@group(0) @binding(4) var<storage, read> bo_g_raw: array<f32>;
@group(0) @binding(5) var<storage, read_write> bo_out: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn msg_blend_offset_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= bpo.dim) { return; }
    let f = tanh(bo_f_raw[i]);
    let g = tanh(bo_g_raw[i]);
    bo_out[i] = (1.0 - f) * bo_x[bpo.x_off + i] + g * bo_msg[bpo.msg_off + i];
}

// Fused MessageController forget+gain low-rank matvec (rank=16) + blend!
// Replaces 2x 2,304-workgroup matvecs + 1 blend dispatch with ONE 18-workgroup dispatch!
struct CtrlFuseParams {
    dim: u32,
    rank: u32,
    x_off: u32,
    msg_off: u32,
    f_dtype: u32,
    g_dtype: u32,
    forget_scale: f32,
    gain_scale: f32,
    capture: u32,
};

@group(0) @binding(0) var<uniform> cfp: CtrlFuseParams;
@group(0) @binding(1) var<storage, read> cf_x: array<f32>;
@group(0) @binding(2) var<storage, read> cf_msg: array<f32>;
@group(0) @binding(3) var<storage, read> cf_hid: array<f32>;
@group(0) @binding(4) var<storage, read> cf_fw: array<u32>;
@group(0) @binding(5) var<storage, read> cf_gw: array<u32>;
@group(0) @binding(6) var<storage, read_write> cf_out: array<f32>;

fn read_cf_f(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) { return bitcast<f32>(cf_fw[idx]); }
    else if (mode == 1u) {
        let p = unpack2x16float(cf_fw[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = cf_fw[idx >> 1u];
        let h = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(h << 16u);
    }
}

fn read_cf_g(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) { return bitcast<f32>(cf_gw[idx]); }
    else if (mode == 1u) {
        let p = unpack2x16float(cf_gw[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = cf_gw[idx >> 1u];
        let h = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(h << 16u);
    }
}

@compute @workgroup_size(128, 1, 1)
fn ctrl_forget_gain_blend_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= cfp.dim) { return; }
    let R = cfp.rank;
    let base = i * R;
    var f_acc: f32 = 0.0;
    var g_acc: f32 = 0.0;
    for (var r: u32 = 0u; r < R; r = r + 1u) {
        let h = cf_hid[r];
        f_acc = f_acc + h * read_cf_f(base + r, cfp.f_dtype);
        g_acc = g_acc + h * read_cf_g(base + r, cfp.g_dtype);
    }
    let f = tanh(f_acc) * cfp.forget_scale;
    let g = tanh(g_acc) * cfp.gain_scale;
    let part = cf_x[cfp.x_off + i];
    let msg = cf_msg[cfp.msg_off + i];
    let result = (1.0 - f) * part + g * msg;
    cf_out[i] = result;
    if (cfp.capture != 0u) {
        cf_out[cfp.dim + i] = f;
        cf_out[2u * cfp.dim + i] = g;
        cf_out[3u * cfp.dim + i] = result - part;
        cf_out[4u * cfp.dim + i] = part;
        cf_out[5u * cfp.dim + i] = msg;
    }
}
