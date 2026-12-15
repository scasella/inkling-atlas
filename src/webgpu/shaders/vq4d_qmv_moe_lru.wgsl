// vq4d_qmv_moe_lru.wgsl
// High-Occupancy 8-Simdgroup Fused MoE GT-VQ4D & sc3/sc4 GEMV for Hot GPU & Cold LRU banks!
// @workgroup_size(32, 8, 1) = 8 simdgroups, 1 output row per simdgroup (8 rows/WG, zero r-loop!)
// Dispatched with workgroup_id.y = route index in [0 .. top_k - 1].

struct MoeParams {
    K: u32,
    N: u32,
    mode: u32,        // 0=vq5, 1=vq6, 2=vq8, 3=sc3, 4=sc4
    block_size: u32,  // 128 or 64
    x_stride: u32,    // 0 for shared x_rot (gate/up), K for per-route act_rot (down_proj)
    n_routes: u32,
    slot_off: u32,    // offset into route_slots (0 for decode, t*topK for chunked prefill!)
    x_base_off: u32,  // base offset into x_rot (0 for decode, t*K for chunked prefill!)
};

@group(0) @binding(0) var<uniform> params: MoeParams;
@group(0) @binding(1) var<storage, read> x_rot: array<f32>;
@group(0) @binding(2) var<storage, read> w_packed: array<u32>;
@group(0) @binding(3) var<storage, read> scales_u8: array<u32>;
@group(0) @binding(4) var<storage, read> row_scale_f16: array<u32>;
@group(0) @binding(5) var<storage, read> cb_f16: array<u32>;
@group(0) @binding(6) var<storage, read> route_slots: array<i32>;
@group(0) @binding(7) var<storage, read_write> y_out: array<f32>;

var<workgroup> cb_smem: array<f32, 1024>;
var<workgroup> red_smem: array<f32, 256>;

fn read_u8(byte_idx: u32) -> f32 {
    let w = scales_u8[byte_idx >> 2u];
    let sh = (byte_idx & 3u) * 8u;
    return f32((w >> sh) & 0xFFu);
}

fn read_f16(elem_idx: u32) -> f32 {
    let pair = unpack2x16float(row_scale_f16[elem_idx >> 1u]);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

fn reduce32(val: f32, sg: u32, lane: u32) -> f32 {
    let base = sg * 32u;
    red_smem[base + lane] = val;
    workgroupBarrier();
    if (lane < 16u) { red_smem[base + lane] = red_smem[base + lane] + red_smem[base + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { red_smem[base + lane] = red_smem[base + lane] + red_smem[base + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { red_smem[base + lane] = red_smem[base + lane] + red_smem[base + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { red_smem[base + lane] = red_smem[base + lane] + red_smem[base + lane + 2u]; }
    workgroupBarrier();
    return red_smem[base] + red_smem[base + 1u];
}

@compute @workgroup_size(32, 8, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = lid.x;
    let sg = lid.y;
    let tid = sg * 32u + lane;
    let route = wid.y;
    let slot = route_slots[params.slot_off + route];

    var cb_pairs: u32 = 64u;
    if (params.mode == 1u)      { cb_pairs = 128u; }
    else if (params.mode == 2u) { cb_pairs = 512u; }
    else if (params.mode == 3u) { cb_pairs = 4u; }
    else if (params.mode >= 4u) { cb_pairs = 8u; }

    if (slot >= 0) {
        for (var i: u32 = tid; i < cb_pairs; i = i + 256u) {
            let pair = unpack2x16float(cb_f16[i]);
            cb_smem[i * 2u] = pair.x;
            cb_smem[i * 2u + 1u] = pair.y;
        }
    }
    workgroupBarrier();

    let N = params.N;
    let K = params.K;
    let row = wid.x * 8u + sg;
    let active_row = slot >= 0 && route < params.n_routes && row < N;

    let blk_size = params.block_size;
    let n_blk = K / blk_size;
    let ridx = u32(max(slot, 0)) * N + row;
    let x_base = params.x_base_off + route * params.x_stride;

    var acc: f32 = 0.0;

    if (active_row) {
        if (params.mode == 2u) {
            // Zero-branch vq8 (8-bit 4D VQ)
            let vpb = blk_size >> 2u;
            let wpb = vpb >> 2u;
            let row_w = ridx * n_blk * wpb;
            let row_s = ridx * n_blk;
            let w_off = lane >> 2u;
            let b_sh = (lane & 3u) * 8u;
            if (lane < vpb) {
                for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
                    let xc = x_base + b * blk_size + lane * 4u;
                    let ci = ((w_packed[row_w + b * wpb + w_off] >> b_sh) & 0xFFu) * 4u;
                    let d = x_rot[xc + 0u] * cb_smem[ci + 0u]
                          + x_rot[xc + 1u] * cb_smem[ci + 1u]
                          + x_rot[xc + 2u] * cb_smem[ci + 2u]
                          + x_rot[xc + 3u] * cb_smem[ci + 3u];
                    acc = acc + d * read_u8(row_s + b);
                }
            }
        } else if (params.mode <= 1u) {
            // vq5 (5b) / vq6 (6b) 4D VQ
            let bits = select(5u, 6u, params.mode == 1u);
            let vpb = blk_size >> 2u;
            let wpb = (vpb * bits + 31u) / 32u;
            let row_w = ridx * n_blk * wpb;
            let row_s = ridx * n_blk;
            let bit_pos = lane * bits;
            let w_off = bit_pos >> 5u;
            let b_sh = bit_pos & 31u;
            let mask = (1u << bits) - 1u;
            let spans = (b_sh + bits) > 32u;
            if (lane < vpb) {
                for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
                    let xc = x_base + b * blk_size + lane * 4u;
                    let wb = row_w + b * wpb + w_off;
                    var val = w_packed[wb] >> b_sh;
                    if (spans) {
                        val = val | (w_packed[wb + 1u] << (32u - b_sh));
                    }
                    let ci = (val & mask) * 4u;
                    let d = x_rot[xc + 0u] * cb_smem[ci + 0u]
                          + x_rot[xc + 1u] * cb_smem[ci + 1u]
                          + x_rot[xc + 2u] * cb_smem[ci + 2u]
                          + x_rot[xc + 3u] * cb_smem[ci + 3u];
                    acc = acc + d * read_u8(row_s + b);
                }
            }
        } else if (params.mode >= 4u) {
            // Zero-branch sc4 (4-bit symmetric Gaussian LUT)
            let gpb = blk_size >> 5u;
            let row_w = ridx * (K >> 3u);
            let row_s = ridx * n_blk;
            let w_off = lane >> 3u;
            let b_sh = (lane & 7u) * 4u;
            for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
                let b_wbase = row_w + b * gpb * 4u + w_off;
                let xb = x_base + b * blk_size + lane;
                var d: f32 = 0.0;
                d = d + x_rot[xb + 0u] * cb_smem[(w_packed[b_wbase + 0u] >> b_sh) & 15u];
                d = d + x_rot[xb + 32u] * cb_smem[(w_packed[b_wbase + 4u] >> b_sh) & 15u];
                if (gpb > 2u) {
                    d = d + x_rot[xb + 64u] * cb_smem[(w_packed[b_wbase + 8u] >> b_sh) & 15u];
                    d = d + x_rot[xb + 96u] * cb_smem[(w_packed[b_wbase + 12u] >> b_sh) & 15u];
                }
                acc = acc + d * read_u8(row_s + b);
            }
        } else {
            // sc3 (3-bit symmetric Gaussian LUT, 8 entries)
            let gpb = blk_size >> 5u;
            let row_w = ridx * (K / 32u) * 3u;
            let row_s = ridx * n_blk;
            let bit_pos = lane * 3u;
            let w_off = bit_pos >> 5u;
            let b_sh = bit_pos & 31u;
            let spans = (b_sh + 3u) > 32u;
            for (var b: u32 = 0u; b < n_blk; b = b + 1u) {
                let b_wbase = row_w + b * gpb * 3u + w_off;
                let xb = x_base + b * blk_size + lane;
                var d: f32 = 0.0;
                for (var g: u32 = 0u; g < gpb; g = g + 1u) {
                    let wb = b_wbase + g * 3u;
                    var val = w_packed[wb] >> b_sh;
                    if (spans) {
                        val = val | (w_packed[wb + 1u] << (32u - b_sh));
                    }
                    d = d + x_rot[xb + g * 32u] * cb_smem[val & 7u];
                }
                acc = acc + d * read_u8(row_s + b);
            }
        }
    }

    let sum = reduce32(acc, sg, lane);
    if (lane == 0u && active_row) {
        y_out[route * N + row] = sum * read_f16(ridx) * (1.0 / 255.0);
    }
}
