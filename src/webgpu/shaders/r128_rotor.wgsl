// r128_rotor.wgsl
// Exact block-orthogonal R_128 = (H_32 / sqrt(32) (x) L_4) @ D_sign in SO(128)
// Also supports R_64 = (H_16 / sqrt(16) (x) L_4) @ D_sign fallback when block_size == 64.
// Standard WGSL 1.0 (zero f16 / subgroup extension required -> Chrome + Safari portable).

struct RotorParams {
    dim: u32,
    block_size: u32,  // 128 or 64
    n_rows: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RotorParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> signs: array<f32>;      // [128] or [64]
@group(0) @binding(3) var<storage, read_write> x_out: array<f32>;

var<workgroup> smem: array<f32, 128>;
var<workgroup> tmp: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let blk_size = params.block_size;
    let n_blk = params.dim / blk_size;
    let row = wid.y;
    let blk = wid.x;
    if (row >= params.n_rows || blk >= n_blk) {
        return;
    }

    // 1. Load block and multiply by deterministic balanced D_sign (+1 / -1)
    let base = row * params.dim + blk * blk_size;
    if (tid < blk_size) {
        smem[tid] = x_in[base + tid] * signs[tid];
    }
    workgroupBarrier();

    // 2. Apply canonical SO(4) left-isoclinic rotor L_4 to each 4-tuple (rows of L_4 act on column vector: y = L_4 @ v)
    //    Wait: apply_r128_np computes x_rot = x @ R^T = (R @ x^T)^T = (H (x) L_4) @ (D_sign @ x^T).
    //    L_4 = 0.5 * [[1,-1,-1,-1], [1,1,-1,1], [1,1,1,-1], [1,-1,1,1]].
    let n_quads = blk_size >> 2u;
    if (tid < n_quads) {
        let q = tid << 2u;
        let v0 = smem[q + 0u];
        let v1 = smem[q + 1u];
        let v2 = smem[q + 2u];
        let v3 = smem[q + 3u];
        tmp[q + 0u] = 0.5 * ( v0 - v1 - v2 - v3);
        tmp[q + 1u] = 0.5 * ( v0 + v1 - v2 + v3);
        tmp[q + 2u] = 0.5 * ( v0 + v1 + v2 - v3);
        tmp[q + 3u] = 0.5 * ( v0 - v1 + v2 + v3);
    }
    workgroupBarrier();

    if (tid < blk_size) {
        smem[tid] = tmp[tid];
    }
    workgroupBarrier();

    // 3. Apply normalized Sylvester Walsh-Hadamard butterfly across the n_quads (32 or 16) 4-tuples
    let stages = select(4u, 5u, blk_size == 128u);
    for (var s: u32 = 0u; s < stages; s = s + 1u) {
        let half_stride = 1u << s;
        if (tid < blk_size) {
            let quad_idx = tid >> 2u;
            let sub = tid & 3u;
            let partner_quad = quad_idx ^ half_stride;
            let partner_tid = (partner_quad << 2u) | sub;
            let a = smem[tid];
            let b = smem[partner_tid];
            if ((quad_idx & half_stride) == 0u) {
                tmp[tid] = a + b;
            } else {
                tmp[tid] = b - a;
            }
        }
        workgroupBarrier();
        if (tid < blk_size) {
            smem[tid] = tmp[tid];
        }
        workgroupBarrier();
    }

    let inv_sqrt = select(0.25, 0.17677669529663687, blk_size == 128u); // 1/sqrt(16) vs 1/sqrt(32)
    if (tid < blk_size) {
        x_out[base + tid] = smem[tid] * inv_sqrt;
    }
}
