// Logical (unrotated) projection deltas. A route runs only for its own
// expert, and only in the LRU batch that actually wrote that route.
struct OverlayParams {
    n: u32, stride: u32, expert: u32, row: u32,
    rows: u32, col: u32, cols: u32, scale: f32,
    kind: u32, check_slot: u32,
};
@group(0) @binding(0) var<uniform> op: OverlayParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> route: array<u32>;
@group(0) @binding(4) var<storage, read> delta: array<f32>;
@group(0) @binding(5) var<storage, read> rank_dot: array<f32>;
@group(0) @binding(6) var<storage, read> slots: array<i32>;

@compute @workgroup_size(128)
fn overlay_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = id.x;
    let k = id.y;
    if (r >= op.rows || (op.expert != 0xffffffffu && route[k] != op.expert)) { return; }
    if (op.check_slot != 0u && slots[k] < 0) { return; }
    let dst = k * op.n + r + op.row;
    if (op.kind == 0u) {
        y[dst] *= op.scale;
    } else if (op.kind == 2u) {
        y[dst] += delta[r] * rank_dot[0];
    } else {
        var sum = 0.0;
        for (var j = 0u; j < op.cols; j++) {
            sum += delta[r * op.cols + j] * x[k * op.stride + op.col + j];
        }
        y[dst] += sum;
    }
}

struct Affine { start: u32, count: u32, scale: f32, bias: f32 };
@group(0) @binding(0) var<uniform> af: Affine;
@group(0) @binding(1) var<storage, read_write> vec: array<f32>;
@compute @workgroup_size(128)
fn affine_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < af.count) {
        let i = af.start + id.x;
        vec[i] = vec[i] * af.scale + af.bias;
    }
}

// Four words per neuron edit [expert, neuron, scale, bias]. A clamp
// replaces the scale with zero and the bias with the requested value.
struct Neurons { offset: u32, count: u32, width: u32 };
@group(0) @binding(0) var<uniform> np: Neurons;
@group(0) @binding(1) var<storage, read> edits: array<f32>;
@group(0) @binding(2) var<storage, read> routed: array<u32>;
@group(0) @binding(3) var<storage, read_write> hidden: array<f32>;
@compute @workgroup_size(64)
fn neurons_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let off = np.offset + id.x * 4u;
    if (id.x < np.count && u32(edits[off]) == routed[id.y]) {
        let i = np.width * id.y + u32(edits[off + 1u]);
        hidden[i] = hidden[i] * edits[off + 2u] + edits[off + 3u];
    }
}

struct Samples { width: u32, dim: u32, offset: u32 };
@group(0) @binding(0) var<uniform> sp: Samples;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read> down: array<f32>;
@group(0) @binding(4) var<storage, read_write> samples: array<f32>;
@compute @workgroup_size(8)
fn samples_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let base = sp.offset + id.y * 24u + id.x;
    samples[base] = gate[id.y * sp.width + id.x];
    samples[base + 8u] = up[id.y * sp.width + id.x];
    samples[base + 16u] = down[id.y * sp.dim + id.x];
}

// Reduce controller taps in a separate dispatch so inference reductions
// and their evaluation order are independent of instrumentation.
struct Control { dim: u32, offset: u32 };
@group(0) @binding(0) var<uniform> cp: Control;
@group(0) @binding(1) var<storage, read> ctrl: array<f32>;
@group(0) @binding(2) var<storage, read_write> metrics: array<f32>;
var<workgroup> sums: array<vec4<f32>, 128>;
var<workgroup> norms: array<f32, 128>;
@compute @workgroup_size(128)
fn control_main(@builtin(local_invocation_index) tid: u32) {
    let d = cp.dim;
    var acc = vec4<f32>(0.0);
    var norm = 0.0;
    for (var i = tid; i < d; i += 128u) {
        let diff = ctrl[3u*d+i];
        let part = ctrl[4u*d+i];
        let msg = ctrl[5u*d+i];
        acc += vec4<f32>(ctrl[d+i], ctrl[2u*d+i], diff*diff, part*part);
        norm += msg*msg;
    }
    sums[tid] = acc;
    norms[tid] = norm;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step >>= 1u) {
        if (tid < step) {
            sums[tid] += sums[tid+step];
            norms[tid] += norms[tid+step];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let v = sums[0];
        metrics[cp.offset] = v.x / f32(d);
        metrics[cp.offset+1u] = v.y / f32(d);
        metrics[cp.offset+2u] = sqrt(v.z) / max(sqrt(v.w),1e-12);
        metrics[cp.offset+3u] = sqrt(norms[0]);
    }
}

struct Steering { offset: u32, count: u32 };
@group(0) @binding(0) var<uniform> steer: Steering;
@group(0) @binding(1) var<storage, read> coords: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;

@compute @workgroup_size(64)
fn steer_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < steer.count) {
        let offset = steer.offset + 2u * id.x;
        state[u32(coords[offset])] += coords[offset+1u];
    }
}
