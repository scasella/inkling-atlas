// sconv4_head_prep.wgsl
// Exact Inkling-2-Mini ShortConvolution (kernel_size=4, /sqrt(5), optional residual),
// DynamicShortConvolution (global k/v sconv, static_weight + dynamic, /3.0),
// and _prepare_heads (l2_clip q/k/r, rms_norm_no_gamma v, global log_scaling_n_floor tau).

struct SConvParams {
    C: u32,
    has_residual: u32,
    w_dtype: u32,      // 0=f32, 1=f16, 2=bf16
    _pad: u32,
};

@group(0) @binding(0) var<uniform> sc_p: SConvParams;
@group(0) @binding(1) var<storage, read> sc_x: array<f32>;          // [C]
@group(0) @binding(2) var<storage, read> sc_w: array<u32>;          // [C, 4] (w[c*4 + 0..3]: oldest..newest)
@group(0) @binding(3) var<storage, read> sc_res: array<f32>;        // [C] (ignored if has_residual==0)
@group(0) @binding(4) var<storage, read_write> sc_state: array<f32>; // [3 * C] (rows 0,1,2 = t-3, t-2, t-1)
@group(0) @binding(5) var<storage, read_write> sc_out: array<f32>;   // [C]

fn read_sc_w(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) { return bitcast<f32>(sc_w[idx]); }
    else if (mode == 1u) {
        let p = unpack2x16float(sc_w[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = sc_w[idx >> 1u];
        let h = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(h << 16u);
    }
}

@compute @workgroup_size(128, 1, 1)
fn short_conv4_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let C = sc_p.C;
    if (c >= C) { return; }
    let s0 = sc_state[0u * C + c];  // t - 3
    let s1 = sc_state[1u * C + c];  // t - 2
    let s2 = sc_state[2u * C + c];  // t - 1
    let x0 = sc_x[c];               // t

    let w0 = read_sc_w(c * 4u + 0u, sc_p.w_dtype);
    let w1 = read_sc_w(c * 4u + 1u, sc_p.w_dtype);
    let w2 = read_sc_w(c * 4u + 2u, sc_p.w_dtype);
    let w3 = read_sc_w(c * 4u + 3u, sc_p.w_dtype);

    let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x0;
    // Update rolling 3-step conv state
    sc_state[0u * C + c] = s1;
    sc_state[1u * C + c] = s2;
    sc_state[2u * C + c] = x0;

    // Exact Inkling-2 formula: (conv + x) / sqrt(4 + 1) + optional residual
    var y = (conv + x0) * 0.4472135954999579; // 1 / sqrt(5)
    if (sc_p.has_residual != 0u) {
        y = y + sc_res[c];
    }
    sc_out[c] = y;
}

// DynamicShortConvolution (Global layers k_sconv & v_sconv)
// static_weight layout in safetensors: (4, C) where static_weight.T -> (C, 4) -> lag 0..3.
// Wait: in mlx_vlm language.py lines 254-258:
//   weights = static_weight.T.reshape(num_heads, head_dim, 4) + dynamic.reshape(num_heads, 1, 4)
//   for lag in range(4): values = context[:, 3 - lag]; out += values * weights[..., lag]
// So lag=0 multiplies x(t), lag=1 multiplies s2(t-1), lag=2 multiplies s1(t-2), lag=3 multiplies s0(t-3)!
struct DynSConvParams {
    C: u32,
    n_kv: u32,
    head_dim: u32,
    w_dtype: u32,
};

@group(0) @binding(0) var<uniform> dsc_p: DynSConvParams;
@group(0) @binding(1) var<storage, read> dsc_x: array<f32>;         // [C]
@group(0) @binding(2) var<storage, read> dsc_static: array<u32>;    // [4 * C] (row=lag, col=c)
@group(0) @binding(3) var<storage, read> dsc_dyn: array<f32>;       // [n_kv * 4]
@group(0) @binding(4) var<storage, read_write> dsc_state: array<f32>; // [3 * C]
@group(0) @binding(5) var<storage, read_write> dsc_out: array<f32>;   // [C]

fn read_dsc_w(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) { return bitcast<f32>(dsc_static[idx]); }
    else if (mode == 1u) {
        let p = unpack2x16float(dsc_static[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = dsc_static[idx >> 1u];
        let h = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(h << 16u);
    }
}

@compute @workgroup_size(128, 1, 1)
fn dyn_short_conv4_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let C = dsc_p.C;
    if (c >= C) { return; }
    let h = c / dsc_p.head_dim;
    let s0 = dsc_state[0u * C + c]; // t - 3 (lag 3)
    let s1 = dsc_state[1u * C + c]; // t - 2 (lag 2)
    let s2 = dsc_state[2u * C + c]; // t - 1 (lag 1)
    let x0 = dsc_x[c];              // t     (lag 0)

    // static_weight has shape (4, C): static_weight.T[c, lag] == static_weight[lag, c] == dsc_static[lag * C + c]!
    let w0 = read_dsc_w(0u * C + c, dsc_p.w_dtype) + dsc_dyn[h * 4u + 0u];
    let w1 = read_dsc_w(1u * C + c, dsc_p.w_dtype) + dsc_dyn[h * 4u + 1u];
    let w2 = read_dsc_w(2u * C + c, dsc_p.w_dtype) + dsc_dyn[h * 4u + 2u];
    let w3 = read_dsc_w(3u * C + c, dsc_p.w_dtype) + dsc_dyn[h * 4u + 3u];

    let conv = x0 * w0 + s2 * w1 + s1 * w2 + s0 * w3;
    dsc_state[0u * C + c] = s1;
    dsc_state[1u * C + c] = s2;
    dsc_state[2u * C + c] = x0;

    // Exact Inkling-2 DynamicShortConvolution formula: (out + x) / sqrt(2*4 + 1) = (out + x) / 3.0
    dsc_out[c] = (conv + x0) * (1.0 / 3.0);
}

// Head preparation: l2_clip (optional per-elem scale, optional tau) OR rms_norm_no_gamma
struct HeadPrepParams {
    n_heads: u32,
    head_dim: u32,
    mode: u32,        // 0=l2_clip_with_scale, 1=l2_clip_no_scale, 2=rms_norm_no_gamma
    scale_dtype: u32, // 0=f32, 1=f16, 2=bf16
    threshold: f32,
    tau: f32,         // log-scaling temperature multiplier (1.0 for local / k / v)
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> hp_p: HeadPrepParams;
@group(0) @binding(1) var<storage, read_write> hp_vec: array<f32>; // [n_heads * head_dim] in-place
@group(0) @binding(2) var<storage, read> hp_scale: array<u32>;     // [n_heads * head_dim] (when mode==0)

var<workgroup> hp_red: array<f32, 128>;

fn read_hp_s(idx: u32, mode: u32) -> f32 {
    if (mode == 0u) { return bitcast<f32>(hp_scale[idx]); }
    else if (mode == 1u) {
        let p = unpack2x16float(hp_scale[idx >> 1u]);
        return select(p.x, p.y, (idx & 1u) != 0u);
    } else {
        let u = hp_scale[idx >> 1u];
        let h = select(u & 0xFFFFu, u >> 16u, (idx & 1u) != 0u);
        return bitcast<f32>(h << 16u);
    }
}

@compute @workgroup_size(128, 1, 1)
fn head_prep_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let h = wid.x;
    if (h >= hp_p.n_heads) { return; }
    let D = hp_p.head_dim;
    let base = h * D;

    var v: f32 = 0.0;
    if (tid < D) {
        v = hp_vec[base + tid];
        if (hp_p.mode == 0u) {
            v = v * read_hp_s(base + tid, hp_p.scale_dtype);
        }
    }
    hp_red[tid] = select(0.0, v * v, tid < D);
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { hp_red[tid] = hp_red[tid] + hp_red[tid + s]; }
        workgroupBarrier();
    }
    let sum_sq = hp_red[0];

    if (tid < D) {
        var out_v: f32 = v;
        if (hp_p.mode <= 1u) {
            let norm = sqrt(sum_sq);
            let clip_f = min(hp_p.threshold / (norm + 1e-6), 1.0);
            out_v = v * clip_f * hp_p.tau;
        } else {
            let inv_rms = inverseSqrt(sum_sq / f32(D) + hp_p.eps);
            out_v = v * inv_rms;
        }
        hp_vec[base + tid] = out_v;
    }
}
