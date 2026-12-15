"""Inkling Atlas text inference, instrumentation and reversible in-memory surgery.

The real backend targets the single-device mlx_vlm Inkling2Loop implementation.
No MLX module is imported during discovery, CPU tests or mock serving.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = Path(
    "/Users/scasella/.gemini/antigravity/worktrees/manifold-anna/"
    "generate_worktree_inkling2_gtkv/.venv/bin/python"
)
DEFAULT_MODEL = "scasella91/Inkling-2-Mini-GT-MLX-3bit"
FORMAT = "inkling-atlas-v1"
D, E, K, HEADS, WIDTH = 2304, 128, 8, 24, 1152
CHANNELS = ("attn", "k", "v", "mlp")
FIELDS = ("attention", "moe", "ids", "scores", "router", "attn_weights", "sinks", "samples")
Target = tuple[str, int | None]
Progress = Callable[[int, int], None]


def cached_models() -> list[tuple[Path, str]]:
    hub = Path(
        os.getenv("HF_HUB_CACHE", Path(os.getenv("HF_HOME", "~/.cache/huggingface")) / "hub")
    ).expanduser()
    results = []
    for name in (DEFAULT_MODEL, DEFAULT_MODEL.replace("3bit", "2bit")):
        snapshots = hub / ("models--" + name.replace("/", "--")) / "snapshots"
        for path in sorted(snapshots.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
            if not (path / "config.json").is_file():
                continue
            index = path / "model.safetensors.index.json"
            if index.exists():
                try:
                    shards = set(json.loads(index.read_text())["weight_map"].values())
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    continue
                if not shards or not all((path / shard).is_file() for shard in shards):
                    continue
            elif not (path / "model.safetensors").is_file():
                continue
            results.append((path, name))
    return results


def auto_discover_model() -> tuple[Path, str]:
    models = cached_models()
    if not models:
        raise FileNotFoundError("No cached Inkling-2-Mini GT checkpoint. Supply --model PATH_OR_REPO.")
    return models[0]


def auto_reexec_into_inkling_venv() -> None:
    if os.getenv("INKLING_ATLAS_NO_REEXEC") == "1":
        return
    try:
        if importlib.util.find_spec("mlx_vlm") is not None:
            return
    except (ValueError, ImportError):
        pass
    cp = VENV_PYTHON
    if cp.exists() and os.access(cp, os.X_OK) and cp.parent.parent.resolve() != Path(sys.prefix).resolve():
        env = dict(os.environ, INKLING_ATLAS_NO_REEXEC="1")
        entry = Path(sys.argv[0]).resolve()
        print(f"[inkling-atlas] Switching Python runtime to {cp}", file=sys.stderr, flush=True)
        os.execve(str(cp), [str(cp), str(entry), *sys.argv[1:]], env)


def _integer(value: int, lo: int, hi: int, name: str) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in {lo}..{hi}")
    return value


def _number(value: float) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def format_inkling2_chat(prompt: str) -> str:
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_system|><|content_text|>You are a helpful, concise assistant.<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def build_layer_indices(loop_passes: int) -> list[int]:
    _integer(loop_passes, 1, 9, "loop_passes")
    return list(range(6)) + list(range(6, 18)) * loop_passes + list(range(18, 24))


def _phase(visit: int, phys: int, loops: int) -> int:
    return 0 if phys < 6 else loops + 1 if phys >= 18 else 1 + (visit - 6) // 12


def resolve_visit_hook(hooks: dict, visit: int, phys: int, pass_idx: int) -> dict:
    """Specific scopes override scalars and individual map entries. Bans win ties."""
    result = {}
    for scope, idx in (("passes", pass_idx), ("layers", phys), ("visits", visit)):
        group = (hooks or {}).get(scope, {})
        for key, value in group.get(str(idx), group.get(idx, {})).items():
            if key in ("ban_experts", "pin_experts"):
                result[key] = sorted(set(result.get(key, [])) | set(value))
            elif key == "neuron_edits":
                experts = result.setdefault(key, {})
                for expert, neurons in value.items():
                    experts.setdefault(str(expert), {}).update({str(n): spec for n, spec in neurons.items()})
            elif isinstance(value, dict):
                result.setdefault(key, {}).update({str(k): v for k, v in value.items()})
            else:
                result[key] = value
    return result


def _index_key(key, size, name):
    if isinstance(key, str) and re.fullmatch(r"0|[1-9][0-9]*", key):
        key = int(key)
    return _integer(key, 0, size - 1, name)


def _validate_neuron_edits(edits):
    if not isinstance(edits, dict):
        raise ValueError("neuron_edits must map experts to neurons")
    for expert, neurons in edits.items():
        _index_key(expert, E, "expert_id")
        if not isinstance(neurons, dict) or not neurons:
            raise ValueError("Expected a nonempty neuron map")
        for neuron, spec in neurons.items():
            _index_key(neuron, WIDTH, "neuron_idx")
            if not isinstance(spec, dict) or not spec or spec.keys() - {"scale", "bias", "clamp"}:
                raise ValueError("Expected neuron scale, bias or clamp")
            for value in spec.values():
                _number(value)


def validate_hooks(hooks: dict, loops: int) -> None:
    indices = build_layer_indices(loops)
    limits = {"passes": 11, "layers": 24, "visits": 120}
    maps = {"head_scales": HEADS, "expert_scales": E, "steering_coords": D, "msg_channel_scales": 4}
    scalars = {
        "moe_scale",
        "attn_scale",
        "gain_scale",
        "forget_scale",
        "msg_scale",
        "sink_bias",
        "route_temp",
    }
    if not isinstance(hooks, dict) or hooks.keys() - limits.keys():
        raise ValueError("hooks must contain only passes, layers and visits")
    for scope, group in hooks.items():
        if not isinstance(group, dict):
            raise ValueError("Invalid hook group")
        for key, hook in group.items():
            _integer(int(key), 0, limits[scope] - 1, scope)
            if not isinstance(hook, dict):
                raise ValueError("Invalid hook")
            for name, value in hook.items():
                if name == "neuron_edits":
                    _validate_neuron_edits(value)
                elif name in maps and isinstance(value, dict):
                    for k, v in value.items():
                        if name == "msg_channel_scales":
                            if k not in CHANNELS:
                                raise ValueError("Invalid message channel")
                        else:
                            _integer(int(k), 0, maps[name] - 1, name)
                        _number(v)
                elif name in ("ban_experts", "pin_experts") and isinstance(value, list):
                    for i in value:
                        _integer(i, 0, E - 1, name)
                elif name == "msg_bank_mid_weight":
                    if value is not None and not 0 <= _number(value) <= 1:
                        raise ValueError("Bank weight must be in [0, 1]")
                elif name in scalars:
                    if _number(value) <= 0 and name == "route_temp":
                        raise ValueError("route_temp must be positive")
                elif name != "skip" or type(value) is not bool:
                    raise ValueError(f"Invalid hook {name}")
    for v, p in enumerate(indices):
        h = resolve_visit_hook(hooks, v, p, _phase(v, p, loops))
        if len(h.get("ban_experts", [])) > E - K or len(h.get("pin_experts", [])) > K:
            raise ValueError("Routing needs eight available slots and at most eight pins")


@dataclass(frozen=True)
class HGTLeaceProjector:
    U_left: np.ndarray
    V_right: np.ndarray
    max_cov_residual: float
    ridge_added: float

    @property
    def P_weight(self) -> np.ndarray:
        return self.U_left @ self.V_right.T

    @property
    def P_row(self) -> np.ndarray:
        return self.P_weight.T

    @property
    def rank(self) -> int:
        return self.U_left.shape[1]

    @property
    def idempotence_err(self) -> float:
        return float(np.max(np.abs(self.V_right.T @ self.U_left - np.eye(self.rank)), initial=0))

    def apply_to_weight(self, w: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        return w - alpha * ((w @ self.U_left) @ self.V_right.T)

    def apply_to_activations(self, x: np.ndarray) -> np.ndarray:
        return x - (x @ self.V_right) @ self.U_left.T


def compute_hgt_leace_projector(
    X_pos: np.ndarray, X_neg: np.ndarray, ridge_frac: float = 1e-3, max_rank: int | None = 4
) -> HGTLeaceProjector:
    """Binary contrast has rank at most one. Return factors for the right action on W."""
    pos, neg = (np.asarray(a, dtype=np.float64) for a in (X_pos, X_neg))
    if any(a.ndim != 2 or not a.size or not np.isfinite(a).all() for a in (pos, neg)):
        raise ValueError("Expected two nonempty finite activation matrices")
    if _number(ridge_frac) < 0 or (max_rank is not None and (type(max_rank) is not int or max_rank < 1)):
        raise ValueError("Invalid ridge or rank")
    x = np.concatenate((pos, neg))
    x -= x.mean(axis=0)
    n, d = x.shape
    c = (np.arange(n) < len(pos)).astype(float)[:, None]
    c = (c - c.mean()) / c.std()
    sigma = x.T @ c / n
    diag_mean = max(float(np.mean(x * x)), 1e-8)
    ridge = max(ridge_frac * diag_mean, 1e-9)
    if d > 2 * n:
        # H^-1 X^T = X^T (X X^T/N + ridge I)^-1. Same Cholesky solution
        # without materializing a 3072 x 3072 metric for a few prompts.
        L = np.linalg.cholesky(x @ x.T / n + ridge * np.eye(n))
        dual = x.T @ np.linalg.solve(L.T, np.linalg.solve(L, c)) / n
        length = math.sqrt(max(0.0, (sigma.T @ dual).item()))
        if length > 1e-12:
            u, v = sigma / length, dual / length
        else:
            u = v = np.empty((d, 0))
    else:
        L = np.linalg.cholesky(x.T @ x / n + ridge * np.eye(d))
        b = np.linalg.solve(L, sigma)
        q, s, _ = np.linalg.svd(b, full_matrices=False)
        q = np.linalg.qr(np.linalg.qr(q[:, s > 1e-12 * max(s[0], 1.0)])[0])[0]
        u, v = L @ q, np.linalg.solve(L.T, q)
    erased = x - (x @ v) @ u.T
    residual = np.max(np.abs((erased - erased.mean(axis=0)).T @ c / n))
    return HGTLeaceProjector(u, v, float(residual), ridge)


def compute_loop_jaccard(visit_expert_ids: list[list[int]], loop_passes: int) -> list[list[float]]:
    if len(visit_expert_ids) != len(build_layer_indices(loop_passes)):
        raise ValueError("Expected expert IDs for every visit")
    passes = [[set(ids) for ids in visit_expert_ids[6 + 12 * p : 18 + 12 * p]] for p in range(loop_passes)]

    def similarity(a, b):
        return sum(len(x & y) / len(x | y) if x or y else 1.0 for x, y in zip(a, b)) / 12

    return [[similarity(a, b) for b in passes] for a in passes]


def pack_trace_fp16(step_arrays: list[dict], layer_indices: list[int]) -> tuple[list[int], bytes]:
    offsets, raw = [], bytearray()
    for t, step in enumerate(step_arrays, 1):
        offsets.append(len(raw) // 2)
        sizes = (D, D, K, K, E, HEADS * t, HEADS, K * 3 * 8)
        views = step.get("visits")
        if views is None:
            views = [{k: step[k][i] for k in FIELDS} for i in range(len(layer_indices))]
        if len(views) != len(layer_indices):
            raise ValueError("Wrong visit count")
        row = np.empty(3 * D + len(views) * sum(sizes), dtype="<f2")
        cursor = 0

        def put(value, size):
            nonlocal cursor
            a = np.asarray(value)
            if a.size != size:
                raise ValueError(f"Expected {size} elements, got {a.size}")
            row[cursor : cursor + size] = a.reshape(-1)
            cursor += size

        with np.errstate(over="raise", invalid="raise"):
            put(step["embed"], D)
            for visit in views:
                for key, size in zip(FIELDS, sizes):
                    put(visit[key], size)
            put(step["output"], D)
            put(step["winningRow"], D)
        if not np.isfinite(row).all():
            raise ValueError("Trace exceeds FP16 range")
        raw.extend(row.tobytes())
    return offsets, bytes(raw)


def _canonical(key: str) -> str:
    if not isinstance(key, str):
        raise ValueError("Expected a tensor key")
    key = key.removeprefix("language_model.").removeprefix("model.").removesuffix(".weight")
    return key.removesuffix(".conv") if key.endswith("_sconv.conv") else key


def _matrix_shape(shape: list[int]) -> tuple[int, int]:
    if len(shape) == 1:
        return 1, shape[0]
    if shape[-1] == 1:
        return shape[0], math.prod(shape[1:])
    return math.prod(shape[:-1]), shape[-1]


def _stats(x: np.ndarray) -> dict:
    x = x.astype(np.float32, copy=False)
    mean = float(x.mean(dtype=np.float64))
    sq = float(np.einsum("ij,ij->", x, x, dtype=np.float64))
    return dict(
        min=float(x.min()),
        max=float(x.max()),
        mean=mean,
        std=math.sqrt(max(0.0, sq / x.size - mean**2)),
        l2_norm=math.sqrt(sq),
    )


def _slice(spec: dict, shape: tuple[int, int]) -> tuple[slice, slice]:
    rows, cols = shape
    if "head_idx" in spec:
        h = _integer(spec["head_idx"], 0, HEADS - 1, "head_idx")
        block = slice(h * 128, (h + 1) * 128)
        if spec["key"].endswith("self_attn.q_proj"):
            return block, slice(0, cols)
        if spec["key"].endswith("self_attn.o_proj"):
            return slice(0, rows), block
        raise ValueError("head_idx requires q_proj or o_proj")

    def span(axis, size):
        start = _integer(spec.get(axis + "_start", 0), 0, size - 1, axis)
        end = _integer(spec.get(axis + "_end", size), start + 1, size, axis)
        return slice(start, end)

    return span("row", rows), span("col", cols)


@dataclass
class _Plan:
    spec: dict
    targets: list[Target]
    projectors: dict[Target, HGTLeaceProjector]


@dataclass
class _NeuronTrace:
    inputs: np.ndarray
    ids: np.ndarray
    scores: np.ndarray
    layer_indices: list[int]
    hooks: list[dict]
    loops: int
    pre_norm_rms: list[float]
    top_ids: list[int]


def _hidden(gate, up, edits):
    with np.errstate(over="ignore"):
        sigmoid = 1 / (1 + np.exp(-gate))
    raw = 4 * np.tanh(gate / 4) * sigmoid * 25 * np.tanh(up / 25)
    hidden = raw.copy()
    for index, spec in edits.items():
        n = int(index)
        if "clamp" in spec:
            hidden[..., n] = spec["clamp"]
        else:
            hidden[..., n] = raw[..., n] * spec.get("scale", 1) + spec.get("bias", 0)
    return raw, hidden


class _Surgery:
    """Shared transactions. Backends replace arrays, never mutate a saved array."""

    def __init__(self):
        self._catalog: dict[str, dict] = {}
        self._snapshots: dict[Target, tuple] = {}
        self._plans: dict[str, _Plan] = {}
        self._weight_edits: list[dict] = []
        self._baselines = OrderedDict()
        self._neuron_trace: _NeuronTrace | None = None
        self._down_norms = {}
        self.chat_mode = False
        self.loop_passes, self.hooks = 3, {}

    def list_editable_tensors(self) -> list[dict]:
        edited = {k for k, _ in self._snapshots}
        return [dict(info, is_edited=k in edited) for k, info in self._catalog.items()]

    def _target(self, key, expert_id=None) -> Target:
        key = _canonical(key)
        if key not in self._catalog:
            raise ValueError(f"Unknown text tensor {key}")
        if ".switch_mlp." in key:
            expert_id = _integer(0 if expert_id is None else expert_id, 0, E - 1, "expert_id")
        elif expert_id is not None:
            raise ValueError("expert_id applies only to switch projections")
        return key, expert_id

    def _shape(self, target: Target) -> tuple[int, int]:
        key, expert = target
        return _matrix_shape(self._catalog[key]["shape"][int(expert is not None) :])

    def _install(self, target, raw):
        self._install_weights(target, raw)
        # All writes, including revert, recipe rollback and baseline swaps, pass here.
        self._down_norms.pop(target, None)

    def inspect_neurons(
        self,
        visit,
        token_idx,
        expert_id,
        top_k=24,
        sort_by="abs_hidden",
        query=None,
        target_id=None,
        foil_id=None,
        include_experts=False,
    ):
        """Rank one expert on the last completed trace, including hypothetical idle routes."""
        trace = self._neuron_trace
        if trace is None:
            raise ValueError("Run a live trace before inspecting neurons")
        _integer(visit, 0, len(trace.layer_indices) - 1, "visit")
        _integer(token_idx, 0, trace.inputs.shape[1] - 1, "token_idx")
        _integer(expert_id, 0, E - 1, "expert_id")
        _integer(top_k, 1, 128, "top_k")
        if sort_by not in (
            "abs_hidden",
            "contrib",
            "hidden",
            "neg_hidden",
            "index",
            "dla_abs",
            "dla_pos",
            "dla_neg",
        ):
            raise ValueError("Invalid neuron sort_by")
        if query is not None:
            _integer(query, 0, WIDTH - 1, "query")

        phys = trace.layer_indices[visit]
        if type(include_experts) is not bool:
            raise ValueError("include_experts must be boolean")
        vocab = self.config["text_config"]["unpadded_vocab_size"]
        if target_id is None:
            target_id = trace.top_ids[token_idx]
        direction = self._winning_row(_integer(target_id, 0, vocab - 1, "target_id")).astype(np.float64)
        if foil_id is not None:
            direction -= self._winning_row(_integer(foil_id, 0, vocab - 1, "foil_id"))
        norm = ("norm", None)
        direction *= self._matrix(norm, self._read(norm), 0, 1)[0] / trace.pre_norm_rms[token_idx]
        ids, shares = trace.ids[visit, token_idx], trace.scores[visit, token_idx]
        edits_by_expert = trace.hooks[visit].get("neuron_edits", {})

        def score(expert):
            slots = np.flatnonzero(ids == expert)
            rank = int(slots[0]) if slots.size else None
            share = float(shares[rank]) if rank is not None else 0.0
            gate, up = self._gate_up(phys, expert, trace.inputs[visit, token_idx])
            edits = edits_by_expert.get(str(expert), {})
            raw, hidden = _hidden(gate, up, edits)
            target = (f"layers.{phys}.mlp.switch_mlp.down_proj", expert)
            # Cache one projected direction per matrix, never the decoded matrix itself.
            cached = self._down_norms.get(target)
            if cached is None or not np.array_equal(cached[0], direction):
                down = self._matrix(target, self._read(target), 0, D)
                cached = direction, np.linalg.norm(down, axis=0), direction @ down
                self._down_norms[target] = cached
            _, norms, proj = cached
            unit = hidden * proj
            dla = unit * (share if rank is not None else 1.0)
            total = dict(expert_id=expert, routing_share=share, dla=float(dla.sum()))
            return total, rank, edits, gate, up, raw, hidden, norms, unit, dla

        total, rank, edits, gate, up, raw, hidden, norms, unit, dla = score(expert_id)
        all_scores = None
        if include_experts:
            all_scores = [total if i == expert_id else score(int(i))[0] for i in ids]
        magnitude = np.abs(hidden)
        contrib = magnitude * norms
        order = {
            "dla_abs": -np.abs(dla),
            "dla_pos": -dla,
            "dla_neg": dla,
            "abs_hidden": -magnitude,
            "contrib": -contrib,
            "hidden": -hidden,
            "neg_hidden": hidden,
            "index": np.arange(WIDTH),
        }[sort_by]
        ranked = np.argsort(order, kind="stable")[:top_k].tolist()
        if query is not None and query not in ranked:
            ranked.append(query)

        def row(n):
            return dict(
                index=n,
                gate=float(gate[n]),
                up=float(up[n]),
                hidden_raw=float(raw[n]),
                hidden=float(hidden[n]),
                down_norm=float(norms[n]),
                contrib=float(contrib[n]),
                dla_unit=float(unit[n]),
                dla=float(dla[n]),
                edit=copy.deepcopy(edits.get(str(n))),
            )

        return dict(
            target_id=target_id,
            target_text=self._decode(target_id),
            foil_id=foil_id,
            foil_text=self._decode(foil_id) if foil_id is not None else None,
            expert_dla=total["dla"],
            expert_dla_all=all_scores,
            visit=visit,
            phys=phys,
            pass_idx=_phase(visit, phys, trace.loops),
            token_idx=token_idx,
            expert_id=expert_id,
            is_routed=rank is not None,
            route_rank=rank,
            routing_share=total["routing_share"],
            width=WIDTH,
            sort_by=sort_by,
            stats=dict(
                l2_norm=float(np.linalg.norm(hidden)),
                max_abs=float(magnitude.max()),
                max_val=float(hidden.max()),
                min_val=float(hidden.min()),
                active_gt_01=int(np.count_nonzero(magnitude > 0.1)),
                active_edits=len(edits),
            ),
            neurons=[row(n) for n in ranked],
            edited_neurons=[row(n) for n in sorted(map(int, edits))],
        )

    def inspect_tensor(
        self,
        key: str,
        expert_id: int | None = None,
        row_start: int = 0,
        col_start: int = 0,
        rows: int = 16,
        cols: int = 16,
        include_row0: bool = False,
    ) -> dict:
        """Report stats over the entire selected matrix. Views flatten leading query axes."""
        target = self._target(key, expert_id)
        info = self._catalog[target[0]]
        nr, nc = self._shape(target)
        _integer(row_start, 0, nr - 1, "row_start")
        _integer(col_start, 0, nc - 1, "col_start")
        _integer(rows, 1, 512, "rows")
        _integer(cols, 1, 512, "cols")
        raw = self._read(target)
        window = self._matrix(target, raw, row_start, min(row_start + rows, nr))
        values = window[:, col_start : col_start + cols]
        result = dict(
            info,
            expert_id=target[1],
            matrix_shape=[nr, nc],
            row_start=row_start,
            col_start=col_start,
            rows=len(values),
            cols=values.shape[1],
            values=(values[0] if len(info["shape"]) == 1 else values).tolist(),
            stats=self._statistics(target, raw),
            is_edited=target in self._snapshots,
        )
        if include_row0:
            result["row0"] = self._matrix(target, raw, 0, 1)[0].tolist()
        return result

    def _prepare(self, spec: dict) -> _Plan:
        if not isinstance(spec, dict):
            raise ValueError("Expected an edit object")
        spec = copy.deepcopy(spec)
        op = spec["op"]
        expert = spec.get("expert_id")
        projectors = {}
        if op == "leace_clamp":
            raw_projs = spec.get("projections")
            if raw_projs is not None:
                if not isinstance(raw_projs, list) or not raw_projs:
                    raise ValueError("projections must be a nonempty list")
                proj_inputs = [_canonical(p) for p in raw_projs]
            else:
                proj_inputs = [_canonical(spec["key"])]
            parsed_projs = []
            default_layer = None
            for raw_k in proj_inputs:
                k = (
                    "self_attn." + raw_k
                    if raw_k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "r_proj", "sink_proj")
                    else raw_k
                )
                match = re.fullmatch(
                    r"(?:layers\.(\d+)\.)?(self_attn\.(?:[qkvro]|gate|sink)_proj|mlp\.gate_weight)", k
                )
                if not match:
                    raise ValueError("LEACE needs an attention projection or mlp.gate_weight")
                if match[1] and default_layer is None:
                    default_layer = int(match[1])
                if match[2] not in parsed_projs:
                    parsed_projs.append(match[2])
            default = [default_layer] if default_layer is not None else []
            layers = spec.get("layer_ids", default)
            if not isinstance(layers, list) or not layers or len(set(layers)) != len(layers):
                raise ValueError("Provide distinct target layer_ids")
            targets = [
                self._target(f"layers.{_integer(i, 0, 23, 'layer_id')}.{proj}", expert)
                for i in layers
                for proj in parsed_projs
            ]
            key = targets[0][0]
            groups = [spec[k] for k in ("positive_prompts", "negative_prompts")]
            if any(
                not isinstance(g, list) or not g or any(not isinstance(p, str) or not p.strip() for p in g)
                for g in groups
            ):
                raise ValueError("Provide positive and negative calibration prompts")
            _number(spec.get("alpha", 1.0))
            pos, neg = (self._calibrate(group, targets) for group in groups)
            for target in targets:
                projectors[target] = compute_hgt_leace_projector(
                    pos[target], neg[target], spec.get("ridge_frac", 1e-3), spec.get("max_rank", 4)
                )
        else:
            key = _canonical(spec["key"])
            targets = [self._target(key, expert)]
            if op in ("scale", "scale_slice"):
                _number(spec["scale"])
            elif op == "add_noise":
                if _number(spec["std"]) < 0:
                    raise ValueError("std must be nonnegative")
                _integer(spec.setdefault("seed", 0), 0, 2**63 - 1, "seed")
            elif op == "set_cells":
                if not spec["cells"]:
                    raise ValueError("Expected [row, column, value] cells")
                nr, nc = self._shape(targets[0])
                for r, c, v in spec["cells"]:
                    _integer(r, 0, nr - 1, "row")
                    _integer(c, 0, nc - 1, "column")
                    _number(v)
            elif op != "zero_slice":
                raise ValueError(f"Unknown weight op {op}")
        spec["key"] = key
        if op in ("scale_slice", "zero_slice"):
            _slice(spec, self._shape(targets[0]))
        return _Plan(spec, targets, projectors)

    def _apply(self, plan: _Plan, target: Target, raw: tuple) -> tuple:
        spec = plan.spec
        op = spec["op"]
        shape = self._shape(target)
        start, end = 0, shape[0]
        if op in ("scale_slice", "zero_slice"):
            row, col = _slice(spec, shape)
            start, end = row.start, row.stop
        elif op == "set_cells":
            rows = [cell[0] for cell in spec["cells"]]
            start, end = min(rows), max(rows) + 1
        rng = np.random.default_rng(spec.get("seed", 0))
        # Bound host memory even for vocabulary matrices. Untouched rows keep
        # their original packed bytes, including their individual scale factors.
        chunks = []
        for i in range(start, end, 4096):
            stop = min(i + 4096, end)
            x = self._matrix(target, raw, i, stop).copy()
            if op == "scale":
                x *= spec["scale"]
            elif op in ("scale_slice", "zero_slice"):
                x[:, col] *= 0.0 if op == "zero_slice" else spec["scale"]
            elif op == "set_cells":
                for r, c, v in spec["cells"]:
                    if i <= r < stop:
                        x[r - i, c] = v
            elif op == "add_noise":
                x += rng.standard_normal(x.shape, dtype=np.float32) * spec["std"]
            else:
                x = plan.projectors[target].apply_to_weight(x, spec.get("alpha", 1.0)).astype(np.float32)
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite weight")
            chunks.append(self._encode(target, raw, x, i, spec))
        return self._splice(target, raw, start, end, chunks)

    @contextmanager
    def _transaction(self, targets):
        saved = {t: self._read(t) for t in targets}
        state = self._snapshots.copy(), self._plans.copy(), self._weight_edits.copy()
        try:
            yield
        except BaseException:
            for target, raw in saved.items():
                self._install(target, raw)
            self._snapshots, self._plans, self._weight_edits = state
            raise

    def edit_weight(self, spec: dict) -> dict:
        plan = self._prepare(spec)
        edit_id = uuid.uuid4().hex
        with self._transaction(plan.targets):
            details = []
            for t in plan.targets:
                raw = self._read(t)
                if t not in self._snapshots:
                    self._snapshots[t] = self._snapshot(raw)
                changed = self._apply(plan, t, raw)
                details.append(
                    dict(
                        key=t[0],
                        stats_before=self._statistics(t, raw),
                        stats_after=self._statistics(t, changed),
                    )
                )
                self._install(t, changed)
            if not all(math.isfinite(v) for detail in details for v in detail["stats_after"].values()):
                raise ValueError("Weight exceeds checkpoint precision")
            entry = dict(
                plan.spec,
                edit_id=edit_id,
                timestamp=time.time(),
                summary=f"{plan.spec['op']} on {', '.join(t[0] for t in plan.targets)}",
                **{k: v for k, v in details[0].items() if k != "key"},
            )
            if plan.projectors:
                entry.update(
                    max_cov_residual=max(p.max_cov_residual for p in plan.projectors.values()),
                    targets=details,
                )
            self._plans[edit_id] = plan
            self._weight_edits.append(entry)
        return entry

    def revert_weight(self, edit_id: str | None = None, key: str | None = None, all: bool = False) -> dict:
        if type(all) is not bool or sum((edit_id is not None, key is not None, all)) != 1:
            raise ValueError("Specify one of edit_id, key or all=true")
        remove = {
            i
            for i, plan in self._plans.items()
            if all or i == edit_id or (key is not None and any(t[0] == _canonical(key) for t in plan.targets))
        }
        if not remove and not all:
            raise ValueError("No matching active edit")
        targets = {t for i in remove for t in self._plans[i].targets}
        with self._transaction(targets):
            self._weight_edits = [e for e in self._weight_edits if e["edit_id"] not in remove]
            for i in remove:
                del self._plans[i]
            for t in targets:
                raw = self._snapshots[t]
                remaining = [p for p in self._plans.values() if t in p.targets]
                for plan in remaining:
                    raw = self._apply(plan, t, raw)
                self._install(t, raw)
                if not remaining:
                    del self._snapshots[t]
        return dict(reverted=len(remove), active_weight_edits=self._weight_edits)

    def recipe(self) -> dict:
        return dict(
            model_id=self.model_id,
            loop_passes=self.loop_passes,
            chat_mode=self.chat_mode,
            hooks=self.hooks,
            weight_edits=[p.spec for p in self._plans.values()],
        )

    def import_recipe(self, recipe: dict) -> dict:
        if not isinstance(recipe, dict) or not isinstance(recipe.get("weight_edits", []), list):
            raise ValueError("Invalid recipe")
        loops, hooks = recipe.get("loop_passes", 3), recipe.get("hooks", {})
        validate_hooks(hooks, loops)
        chat_mode = recipe.get("chat_mode", False)
        if type(chat_mode) is not bool:
            raise ValueError("chat_mode must be boolean")
        if recipe.get("model_id", self.model_id) != self.model_id:
            raise ValueError("Recipe belongs to a different checkpoint")
        with self._transaction(self._snapshots):
            self.revert_weight(all=True)
            try:
                for spec in recipe.get("weight_edits", []):
                    self.edit_weight(spec)
            except BaseException:
                self.revert_weight(all=True)
                raise
            self.loop_passes, self.hooks = loops, copy.deepcopy(hooks)
            self.chat_mode = chat_mode
        return self.recipe()

    def export_inventory_and_crops(self, out_dir: str | Path) -> None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        raw, patches, shapes = bytearray(), {}, {}

        def add(key, matrix):
            patches[key] = [len(raw) // 2, *matrix.shape]
            raw.extend(matrix.astype("<f2").tobytes())

        for key, info in self._catalog.items():
            shapes[key] = info["shape"]
            t = self._target(key)
            matrix = self._matrix(t, self._read(t), 0, min(16, self._shape(t)[0]))
            if len(info["shape"]) == 1:
                matrix = matrix[:, :256].reshape(-1, 16)
            add(key, matrix[:, :16])
            if key.endswith((".self_attn.q_proj", ".mlp.gate_weight", "message_queries")):
                add(key + "[0]", matrix[:1])
        for name, data in (("config", self.config), ("shapes", shapes), ("crops", patches)):
            (dest / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        (dest / "crops.bin").write_bytes(raw)

    @contextmanager
    def _clean_weights(self):
        saved = {t: self._read(t) for t in self._snapshots}
        try:
            for t, raw in self._snapshots.items():
                self._install(t, raw)
            yield
        finally:
            for t, raw in saved.items():
                self._install(t, raw)

    def _choices(self, logits, prob, count):
        ids = np.argpartition(-logits, count - 1)[:count]
        return [
            [int(i), self._decode(int(i)), float(prob[i]), float(logits[i])]
            for i in ids[np.argsort(-logits[ids])]
        ]

    def _collect(
        self,
        prompt: str,
        tokens: int,
        loops: int,
        hooks: dict,
        progress: Progress | None,
        baseline: _Baseline | None = None,
        *,
        summary_only: bool = False,
        chat_mode: bool = False,
    ) -> _Baseline | tuple[dict, _Baseline]:
        ids = self._encode_prompt(format_inkling2_chat(prompt) if chat_mode else prompt)
        n = len(ids)
        indices = build_layer_indices(loops)
        # Trace memory grows quadratically with prompt length (per-head histories).
        if not n or (n + tokens) * len(indices) * (5000 + 12 * (n + tokens)) * 2 > 128 * 1024**2:
            raise ValueError("Enter a nonempty prompt with a trace under 128 MiB")
        # Match equal core passes where available. Additional passes compare
        # with the final clean visit to the same physical layer.
        match = [
            p if p < 6 else p + 24 if p >= 18 else p + 12 * min(2, (v - 6) // 12)
            for v, p in enumerate(indices)
        ]
        arrays, steps, states, rms = [], [], [], []
        cache = self._new_cache(indices) if tokens else None
        if progress:
            progress(0, n + tokens)
        for generation in range(tokens + 1):
            batch = self._batch(ids, indices, loops, hooks, cache, summary_only)
            for j, token in enumerate(ids):
                step_idx = len(steps)
                visits = batch["visits"]
                h = np.stack([a["state"][j] for a in visits])
                states.append(h)
                logits = batch["lens"][-1][1][j]
                prob = _softmax(logits.astype(np.float64))
                choices = self._choices(logits, prob, 10)
                if summary_only:
                    steps.append(dict(choices=choices))
                    continue
                divergence = np.zeros(len(indices))
                base_choices = choices
                if baseline:
                    b = min(step_idx, len(baseline.states) - 1)
                    ref = baseline.states[b][match]
                    divergence = np.linalg.norm(h - ref, axis=1) / np.maximum(
                        np.linalg.norm(ref, axis=1), 1e-12
                    )
                    base_choices = baseline.choices[b]
                meta, data = [], []
                for v, (p, a) in enumerate(zip(indices, visits)):
                    phase = _phase(v, p, loops)
                    values = {k: a[k][j] for k in FIELDS}
                    values["attn_weights"] = values["attn_weights"][:, : step_idx + 1]
                    data.append(values)
                    info = {
                        "visit": v,
                        "phys": p,
                        "pass_idx": phase,
                        "global": p % 6 == 5,
                        "attn_norm": float(np.linalg.norm(values["attention"])),
                        "moe_norm": float(np.linalg.norm(values["moe"])),
                        "router_entropy": _entropy(
                            values["router"] / max(float(values["router"].sum()), 1e-30)
                        ),
                        "divergence": float(divergence[v]),
                    }
                    for name in (
                        "attn_res_weights",
                        "mlp_res_weights",
                        "msg_bank_weights",
                        "msg_norms",
                        "msg_forget",
                        "msg_gain",
                        "msg_overwrite",
                    ):
                        info[name] = a[name][j].tolist() if name in a else None
                    meta.append(info)
                rms.append(float(batch["pre_norm_rms"][j]))
                arrays.append(
                    dict(
                        embed=batch["embed"][j],
                        visits=data,
                        output=batch["output"][j],
                        winningRow=self._winning_row(choices[0][0]),
                    )
                )
                lens, prev = [], None
                for phase, (v, head) in enumerate(batch["lens"]):
                    scores = head[j]
                    dist = _softmax(scores.astype(np.float64))
                    label = "Prelude" if not phase else "Coda" if phase == loops + 1 else f"Core {phase}"
                    lens.append(
                        dict(
                            label=label,
                            pass_idx=phase,
                            visit=v,
                            choices=self._choices(scores, dist, 5),
                            entropy=_entropy(dist),
                            kl_from_prev=None if prev is None else _kl(dist, prev),
                        )
                    )
                    prev = dist
                centered = logits.astype(np.float64) - logits.max()
                steps.append(
                    dict(
                        id=token,
                        text=self._decode(token),
                        choices=choices,
                        baseline_choices=base_choices,
                        partition=[float(np.exp(centered / t).sum()) for t in (0.5, 1.0, 1.5, 2.0)],
                        pass_lens=lens,
                        visit_meta=meta,
                    )
                )
                if progress:
                    progress(len(steps), n + tokens)
            if token == 200006 and generation:
                break
            ids = [choices[0][0]]
        summary = _Baseline(states, [s["choices"] for s in steps], prob)
        if summary_only:
            return summary
        offsets, blob = pack_trace_fp16(arrays, indices)
        for step, offset in zip(steps, offsets):
            step["offset"] = offset
        metrics = dict(
            kl_vs_baseline=_kl(prob, baseline.prob) if baseline else 0.0,
            top1_flipped=bool(baseline and np.argmax(prob) != np.argmax(baseline.prob)),
            loop_jaccard=compute_loop_jaccard([v["ids"].tolist() for v in data], loops),
            visit_divergence=divergence.tolist(),
            peak_metal_gb=self.peak_metal_gb(),
        )
        if baseline:
            steps[-1]["baseline_choices"] = baseline.choices[-1]
        rec = dict(
            format=FORMAT,
            model_id=self.model_id,
            prompt=prompt,
            chat_mode=chat_mode,
            count=n,
            loop_passes=loops,
            layer_indices=indices,
            edits_applied=dict(hooks=hooks, weight_edits=self._weight_edits.copy()),
            metrics=metrics,
            steps=steps,
            values=base64.b64encode(blob).decode("ascii"),
        )

        # Keep the unrounded inputs server-side only. Baseline-only runs never replace this trace.
        def stack(field, dtype):
            return np.asarray(
                [[step["visits"][v][field] for step in arrays] for v in range(len(indices))], dtype=dtype
            )

        resolved = [resolve_visit_hook(hooks, v, p, _phase(v, p, loops)) for v, p in enumerate(indices)]
        self._neuron_trace = _NeuronTrace(
            stack("moe", np.float32),
            stack("ids", np.int32),
            stack("scores", np.float32),
            indices,
            copy.deepcopy(resolved),
            loops,
            rms,
            [step["choices"][0][0] for step in steps],
        )
        return rec, summary

    def patch_sweep(
        self,
        clean_prompt,
        corrupt_prompt,
        component="resid",
        loop_passes=3,
        target_id=None,
        foil_id=None,
        stride=1,
        chat_mode=False,
        progress=None,
    ):
        """Denoise one visit of the last corrupt token. Preserve the interactive trace."""
        indices = build_layer_indices(loop_passes)
        if component not in ("resid", "attn", "mlp", "msg") or type(chat_mode) is not bool:
            raise ValueError("Invalid component or chat_mode")
        _integer(stride, 1, 2, "stride")
        eligible = [
            v
            for v, p in enumerate(indices)
            if v % stride == 0 and (component != "msg" or (6 <= p < 18 and v >= 18))
        ]

        def encode(prompt):
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Enter both prompts")
            ids = self._encode_prompt(format_inkling2_chat(prompt) if chat_mode else prompt)
            if not ids:
                raise ValueError("Empty token sequence")
            return ids

        clean, corrupt = encode(clean_prompt), encode(corrupt_prompt)
        saved = {}

        def capture(v, name, value):
            if name == component:
                saved[v] = value
            return value

        if progress:
            progress(0, len(eligible))
        with self._clean_weights():
            clean_logits = self._patch_runner(clean, indices, loop_passes)(capture)
            run = self._patch_runner(corrupt, indices, loop_passes)
            corrupt_logits = run()
            if target_id is None:
                target_id = int(clean_logits.argmax())
            _integer(target_id, 0, len(clean_logits) - 1, "target_id")
            if foil_id is None:
                foil_id = int(corrupt_logits.argmax())
                if foil_id == target_id:
                    foil_id = int(np.argsort(-clean_logits, kind="stable")[1])
            _integer(foil_id, 0, len(clean_logits) - 1, "foil_id")

            def diff(logits):
                return float(logits[target_id]) - float(logits[foil_id])

            base = diff(corrupt_logits)
            denom = diff(clean_logits) - base
            visits = []
            for v in eligible:

                def substitute(i, name, value):
                    return saved[v] if i == v and name == component else value

                logits = run(substitute)
                prob = _softmax(logits.astype(np.float64))
                winner = int(logits.argmax())
                delta = diff(logits) - base
                visits.append(
                    dict(
                        visit=v,
                        phys=indices[v],
                        pass_idx=_phase(v, indices[v], loop_passes),
                        logit_diff=diff(logits),
                        delta_logit_diff=delta,
                        recovery=delta / denom if abs(denom) > 1e-6 else 0.0,
                        prob_target=float(prob[target_id]),
                        top1_id=winner,
                        top1_text=self._decode(winner),
                        top1_prob=float(prob[winner]),
                    )
                )
                if progress:
                    progress(len(visits), len(eligible))
            return dict(
                component=component,
                loop_passes=loop_passes,
                stride=stride,
                chat_mode=chat_mode,
                target_id=target_id,
                foil_id=foil_id,
                target_text=self._decode(target_id),
                foil_text=self._decode(foil_id),
                clean_logit_diff=diff(clean_logits),
                corrupt_logit_diff=base,
                clean_prob=float(_softmax(clean_logits.astype(np.float64))[target_id]),
                corrupt_prob=float(_softmax(corrupt_logits.astype(np.float64))[target_id]),
                visits=visits,
            )

    def run_trace(
        self,
        prompt: str,
        tokens: int = 4,
        loop_passes: int = 3,
        hooks: dict | None = None,
        compare_baseline: bool = True,
        progress: Progress | None = None,
        chat_mode: bool = False,
    ) -> dict:
        """Return the portable recording and metrics. count counts prompt tokens."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Enter a text prompt")
        _integer(tokens, 0, 16, "tokens")
        if type(compare_baseline) is not bool:
            raise ValueError("compare_baseline must be boolean")
        hooks = {} if hooks is None else hooks
        validate_hooks(hooks, loop_passes)
        start = time.monotonic()
        if type(chat_mode) is not bool:
            raise ValueError("chat_mode must be boolean")
        key = (prompt, tokens, chat_mode)
        edited = bool(hooks or self._weight_edits or loop_passes != 3)
        baseline = None
        if edited and compare_baseline:
            if key not in self._baselines:
                with self._clean_weights():
                    self._baselines[key] = self._collect(
                        prompt, tokens, 3, {}, None, summary_only=True, chat_mode=chat_mode
                    )
            baseline = self._baselines[key]
            self._baselines.move_to_end(key)
        rec, summary = self._collect(
            prompt, tokens, loop_passes, hooks, progress, baseline, chat_mode=chat_mode
        )
        self.chat_mode = chat_mode
        if not edited:
            self._baselines[key] = summary
        while len(self._baselines) > 4:
            self._baselines.popitem(last=False)
        self.loop_passes, self.hooks = loop_passes, copy.deepcopy(hooks)
        rec["metrics"]["elapsed_ms"] = (time.monotonic() - start) * 1000
        return dict(recording=rec, metrics=rec["metrics"])


@dataclass
class _Baseline:
    states: list[np.ndarray]
    choices: list[list]
    prob: np.ndarray


def _softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def _entropy(prob):
    return float(-np.sum(prob * np.log(np.maximum(prob, 1e-30))))


def _kl(p, q):
    return max(0.0, float(np.sum(p * (np.log(p) - np.log(q)))))


def _vector(size: int, mapping: dict, default: float = 1.0) -> np.ndarray:
    result = np.full(size, default, np.float32)
    for idx, val in mapping.items():
        result[int(idx)] = val
    return result


def _route_bias(hook):
    bias = np.zeros(E, np.float32)
    bias[hook.get("pin_experts", [])] = 100.0
    bias[hook.get("ban_experts", [])] = -1e9
    return bias


class InklingSurgeryEngine(_Surgery):
    def __init__(self, model: str | Path | None = None, model_id: str | None = None):
        super().__init__()
        import mlx.core as mx
        import mlx_vlm
        from mlx.utils import tree_flatten
        from mlx_vlm.utils import get_model_path

        if model is None:
            model, discovered = auto_discover_model()
            model_id = model_id or discovered
        path = Path(get_model_path(str(Path(model).expanduser())))
        self.model_id = model_id or next((name for p, name in cached_models() if p == path), str(model))
        self.config = json.loads((path / "config.json").read_text())
        if self.config["model_type"] != "inkling2_loop" or self.config["text_config"]["hidden_size"] != D:
            raise ValueError("Inkling Atlas requires an Inkling-2-Mini loop checkpoint")
        self.model, processor = mlx_vlm.load(str(path))
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.lm = self.model.language_model
        self.text = self.lm.model
        self._refs = {}
        for path, array in tree_flatten(self.lm.parameters()):
            if not isinstance(array, mx.array) or path.endswith((".scales", ".biases")):
                continue
            *parts, attr = path.split(".")
            owner = self.lm
            for part in parts:
                owner = owner[int(part)] if part.isdigit() else owner[part]
            key = _canonical(path)
            quantized = attr == "weight" and getattr(owner, "scales", None) is not None
            shape = list(array.shape)
            if quantized:
                shape[-1] = owner.scales.shape[-1] * owner.group_size
            self._refs[key] = (owner, attr)
            self._catalog[key] = dict(
                key=key,
                shape=shape,
                quantized=quantized,
                bits=owner.bits if quantized else None,
                group_size=owner.group_size if quantized else None,
                mode=owner.mode if quantized else None,
                dtype=str(array.dtype),
            )

    def _encode_prompt(self, prompt):
        return list(self.tokenizer.encode(prompt, add_special_tokens=False))

    def _decode(self, token):
        return self.tokenizer.decode([token], skip_special_tokens=False)

    def peak_metal_gb(self):
        import mlx.core as mx

        return mx.get_peak_memory() / 1024**3

    def _names(self, key):
        owner, attr = self._refs[key]
        if not self._catalog[key]["quantized"]:
            return (attr,)
        return (
            ("weight", "scales", "biases")
            if getattr(owner, "biases", None) is not None
            else ("weight", "scales")
        )

    def _read(self, target):
        key, expert = target
        owner, _ = self._refs[key]
        return tuple(owner[n] if expert is None else owner[n][expert] for n in self._names(key))

    def _snapshot(self, raw):
        import mlx.core as mx

        # Copy just the selected expert, including its packed codes and affine parameters.
        result = tuple(copy.deepcopy(x) for x in raw)
        mx.eval(*result)
        return result

    def _install_weights(self, target, raw):
        import mlx.core as mx

        key, expert = target
        owner, _ = self._refs[key]
        for name, x in zip(self._names(key), raw):
            if expert is not None:
                a = owner[name]
                x = mx.concatenate([a[:expert], x[None], a[expert + 1 :]], axis=0)
            mx.eval(x)
            owner[name] = x

    def _quant_args(self, key):
        return {k: self._catalog[key][k] for k in ("bits", "group_size", "mode")}

    def _dense(self, target, raw, start, end):
        import mlx.core as mx

        if len(raw) == 1:
            return raw[0].reshape(self._shape(target))[start:end].astype(mx.float32)
        return mx.dequantize(*(a[start:end] for a in raw), **self._quant_args(target[0]), dtype=mx.float32)

    def _matrix(self, target: Target, raw: tuple, start: int, end: int) -> np.ndarray:
        return np.asarray(self._dense(target, raw, start, end))

    def _statistics(self, target, raw):
        import mlx.core as mx

        nr, nc = self._shape(target)
        stats = []
        for i in range(0, nr, 8192):
            x = self._dense(target, raw, i, min(nr, i + 8192))
            part = mx.stack([mx.min(x), mx.max(x), mx.sum(x), mx.sum(x * x)])
            if nr > 8192:
                mx.eval(part)
            stats.append(part)
        parts = np.asarray(mx.stack(stats)).astype(np.float64)
        mean = float(parts[:, 2].sum() / (nr * nc))
        sq = float(parts[:, 3].sum())
        return dict(
            min=float(parts[:, 0].min()),
            max=float(parts[:, 1].max()),
            mean=mean,
            std=math.sqrt(max(0.0, sq / (nr * nc) - mean**2)),
            l2_norm=math.sqrt(sq),
        )

    def _encode(self, target: Target, raw: tuple, x: np.ndarray, start: int, spec: dict) -> tuple:
        import mlx.core as mx

        if len(raw) == 1:
            return (mx.array(x).astype(raw[0].dtype),)
        arrays = mx.quantize(mx.array(x), **self._quant_args(target[0]))
        result = tuple(a.astype(b.dtype) for a, b in zip(arrays, raw))
        if spec["op"] in ("set_cells", "scale_slice", "zero_slice"):
            # Requantizing even unchanged GPTQ groups can alter their original
            # codes. Replace only the groups that intersect the edited cells.
            groups = raw[1].shape[-1]
            width = x.shape[1] // groups
            mask = np.zeros((len(x), groups), dtype=bool)
            if spec["op"] == "set_cells":
                for r, c, _ in spec["cells"]:
                    if start <= r < start + len(x):
                        mask[r - start, c // width] = True
            else:
                _, col = _slice(spec, self._shape(target))
                mask[:, col.start // width : (col.stop - 1) // width + 1] = True
            replace = mx.array(mask)[..., None]

            def merge(new, old):
                shape = (len(x), groups, -1)
                return mx.where(
                    replace, new.reshape(shape), old[start : start + len(x)].reshape(shape)
                ).reshape(new.shape)

            result = tuple(merge(a, b) for a, b in zip(result, raw))
        mx.eval(*result)
        return result

    def _splice(self, target, raw, start, end, chunks):
        import mlx.core as mx

        result = []
        for i, a in enumerate(raw):
            matrix = a.reshape(self._shape(target)) if len(raw) == 1 else a
            pieces = [matrix[:start], *(c[i] for c in chunks), matrix[end:]]
            result.append(mx.concatenate(pieces, axis=0).reshape(a.shape))
        return tuple(result)

    def _winning_row(self, token):
        t = ("lm_head", None)
        return self._matrix(t, self._read(t), token, token + 1)[0]

    def _new_cache(self, indices):
        from mlx_vlm.models.cache import ArraysCache, AttentionSinkKVCache, CacheList

        return [
            CacheList(AttentionSinkKVCache(self.text.layers[p].self_attn.sliding or None), ArraysCache(4))
            for p in indices
        ]

    def _calibrate(self, prompts: list[str], targets: list[Target]) -> dict[Target, np.ndarray]:
        import mlx.core as mx

        captured = {t[0]: [] for t in targets}
        for prompt in prompts:
            ids = self._encode_prompt(prompt)
            if not ids:
                raise ValueError("Empty calibration sequence")
            self._forward(mx.array([ids]), captures=captured)
            mx.eval(captured)
        return {t: np.asarray(mx.stack(captured[t[0]]).astype(mx.float32)) for t in targets}

    def _batch(self, ids, indices, loops, hooks, cache, summary_only=False):
        import mlx.core as mx

        trace = {"visits": [], "lens": []}
        self._forward(mx.array([ids]), loops, hooks, cache, trace, summary_only=summary_only)
        # Evaluate the graph together. Per-visit host reads inside the forward
        # loop would serialize hundreds of small GPU kernels.
        mx.eval(trace)
        return dict(
            embed=np.asarray(trace["embed"]),
            output=np.asarray(trace["output"]),
            pre_norm_rms=np.asarray(trace["pre_norm_rms"]),
            visits=[{k: np.asarray(x) for k, x in v.items()} for v in trace["visits"]],
            lens=[(i, np.asarray(x)) for i, x in trace["lens"]],
        )

    def check_parity(self, prompt: str = "The quick brown fox") -> float:
        """Compare the full instrumented prefill with stock MLX on clean weights."""
        import mlx.core as mx

        ids = mx.array([self._encode_prompt(prompt)])
        with self._clean_weights():
            stock = self.lm(ids).logits
            trace = {"visits": [], "lens": []}
            actual = self._forward(ids, trace=trace)
            mx.eval(stock, actual, trace)
            return float(mx.max(mx.abs(stock.astype(mx.float32) - actual.astype(mx.float32))).item())

    def _patch_runner(self, ids, indices, loops):
        import mlx.core as mx

        cache = self._new_cache(indices)
        if len(ids) > 1:
            self._forward(mx.array([ids[:-1]]), loops, cache=cache, captures={})
            mx.eval([entry.state for entry in cache])
        # ArraysCache replaces its four short convolution windows on every step.
        # Keep their references. KV.trim rewinds only the append position.
        snapshot = [(kv.offset, conv.state.copy()) for kv, conv in cache]
        last = mx.array([[ids[-1]]])

        def run(patch=None):
            for (kv, conv), (offset, state) in zip(cache, snapshot):
                kv.trim(kv.offset - offset)
                conv.state = state.copy()
            logits = self._forward(last, loops, cache=cache, patch=patch)
            return np.asarray(logits[0, -1].astype(mx.float32))

        return run

    def _forward(
        self,
        inputs: Any,
        loop_passes: int = 3,
        hooks: dict | None = None,
        cache: list | None = None,
        trace: dict | None = None,
        captures: dict | None = None,
        *,
        summary_only: bool = False,
        patch=None,
    ) -> Any:
        """Return stock-shaped capped logits. Optional trace and LEACE taps share this path."""
        import mlx.core as mx

        model = self.text
        x = model.embed(inputs)
        if trace is not None:
            trace["embed"] = x[0].astype(mx.float32)
        blocks, bank = [], None
        indices = build_layer_indices(loop_passes)
        for visit, p in enumerate(indices):
            if p == 6:
                if visit == 6:
                    prelude, prelude_blocks = x, blocks.copy()
                else:
                    states = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                    bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                    x, blocks = prelude, prelude_blocks.copy()
            phase = _phase(visit, p, loop_passes)
            hook = resolve_visit_hook(hooks, visit, p, phase)
            message = None
            info = {}
            if bank is not None and p < 18:
                query = model.message_queries[p - 6]
                scores = (query @ bank.swapaxes(-1, -2)) * D**-0.5
                weights = mx.softmax(scores, axis=-1)
                mid = hook.get("msg_bank_mid_weight")
                if mid is not None:
                    weights = mx.broadcast_to(mx.array([float(mid), 1.0 - mid]), weights.shape)
                message = weights @ bank
                if patch:
                    message = patch(visit, "msg", message)
                if "msg_scale" in hook or "msg_channel_scales" in hook:
                    scales = [
                        hook.get("msg_scale", 1.0) * hook.get("msg_channel_scales", {}).get(c, 1.0)
                        for c in CHANNELS
                    ]
                    message = message * mx.array(scales, dtype=mx.float32)[:, None]
                info["msg_bank_weights"] = weights[0]
                info["msg_norms"] = mx.linalg.norm(message[0], axis=-1)

            def tap(name, value):
                if name in ("attn", "mlp"):
                    return patch(visit, name, value) if patch else value
                key = f"layers.{p}.{name}"
                if captures is not None and key in captures:
                    captures[key].append(value[0, -1])

            layer_cache = None if cache is None else cache[visit]
            if summary_only:
                # Clean comparison needs only post-visit residuals and the last
                # readout. Use the unmodified decoder and avoid telemetry kernels.
                x = model.layers[p](x, blocks, layer_cache, message)
                info = {}
            else:
                x = self._layer(
                    model.layers[p], x, blocks, message, layer_cache, hook, info, tap, trace is not None
                )
            if patch:
                x = patch(visit, "resid", x)
            if trace is not None:
                info["state"] = x[0]
                trace["visits"].append({k: a.astype(mx.float32) for k, a in info.items()})
            if captures is not None:
                continue
            if p == 23 or (trace is not None and not summary_only and p in (5, 17)):
                pre = model.final_input(blocks, x)[..., 0, :]
                h = model.norm(pre)
                if trace is not None and p == 23:
                    square = mx.square(pre[0].astype(mx.float32))
                    trace["pre_norm_rms"] = mx.sqrt(mx.mean(square, axis=-1) + model.norm.eps)
                logits = self.lm._logits_from_norm(h)
                if trace is not None:
                    trace["lens"].append((visit, logits[0].astype(mx.float32)))
                    trace["output"] = h[0].astype(model.embed_norm.weight.dtype).astype(mx.float32)
        return None if captures is not None else logits

    @staticmethod
    def _residual_weights(module, blocks, partial):
        import mlx.core as mx

        states = mx.stack([*blocks, partial], axis=-2).astype(mx.float32)
        keys = mx.fast.rms_norm(states, None, 1e-6)
        # The attention panel displays the Q query on three-query global layers.
        return mx.softmax((keys @ module.query.reshape(-1, D).T) * D**-0.5, axis=-2)[0, ..., 0]

    def _layer(self, layer, x, blocks, message, cache, hook, info, tap, record):
        import mlx.core as mx

        conv = cache[1] if cache is not None else None
        controls = []

        def control(i, part):
            if message is None:
                return part
            c = layer.controllers[CHANNELS[i]]
            m = message[..., i, :]
            pair = mx.concatenate([mx.fast.rms_norm(a, None, c.eps) for a in (part, m)], axis=-1)
            z = (pair.astype(c.down_weight.dtype) @ c.down_weight.T).astype(mx.float32)
            forget = mx.tanh(z @ c.forget_weight.T)
            gain = mx.tanh(z @ c.gain_weight.T)
            if "forget_scale" in hook:
                forget = forget * hook["forget_scale"]
            if "gain_scale" in hook:
                gain = gain * hook["gain_scale"]
            y = (1 - forget) * part + gain * m
            if record:
                overwrite = mx.linalg.norm(y - part, axis=-1) / mx.maximum(
                    mx.linalg.norm(part, axis=-1), 1e-12
                )
                controls.append((forget.mean(axis=-1), gain.mean(axis=-1), overwrite))
            return y

        if layer.attention_input is None:
            mixed = x[..., None, :]
            info["attn_res_weights"] = mx.ones((x.shape[1], 1))
        else:
            mixed = layer.attention_input(blocks, x)
            if record:
                info["attn_res_weights"] = self._residual_weights(layer.attention_input, blocks, x)
        norms = (
            (layer.input_layernorm,) * 3
            if layer.is_sliding
            else (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm)
        )
        if layer.is_sliding and message is None:
            parts = [norms[0](mixed[..., 0, :]).astype(x.dtype)] * 3
        else:
            parts = [
                norm(control(i, mixed[..., min(i, mixed.shape[-2] - 1), :])).astype(x.dtype)
                for i, norm in enumerate(norms)
            ]
        info["attention"] = parts[0][0]
        attn = self._attention(layer.self_attn, *parts, cache, hook, info, tap, record)
        if "attn_scale" in hook:
            attn = (attn * hook["attn_scale"]).astype(x.dtype)
        residual = layer.attn_sconv(
            attn, conv, None, residual=None if layer.is_block_boundary else x, output_dtype=mx.float32
        )
        residual = tap("attn", residual)
        if layer.is_block_boundary:
            blocks.append(x)
        if record:
            info["mlp_res_weights"] = self._residual_weights(layer.mlp_input, blocks, residual)
        hidden = control(3, layer.mlp_input(blocks, residual)[..., 0, :])
        if controls:
            for k, values in zip(("msg_forget", "msg_gain", "msg_overwrite"), zip(*controls)):
                info[k] = mx.stack(values, axis=-1)[0]
        moe = layer.post_attention_layernorm(hidden).astype(x.dtype)
        info["moe"] = moe[0]
        tap("mlp.gate_weight", moe)
        hidden = self._moe(layer.mlp, moe, hook, info, record)
        if "moe_scale" in hook:
            hidden = (hidden * hook["moe_scale"]).astype(x.dtype)
        hidden = tap("mlp", hidden)
        out = layer.mlp_sconv(hidden, conv, None, residual=residual, output_dtype=x.dtype)
        if conv is not None:
            conv.advance(x.shape[1])
        if hook.get("skip"):
            return x
        if hook.get("steering_coords"):
            out = (out + mx.array(_vector(D, hook["steering_coords"], 0.0))).astype(x.dtype)
        return out

    @staticmethod
    def _attention(a, x, key, value, cache, hook, info, tap, record):
        import mlx.core as mx
        from mlx_vlm.models.inkling.language import banded_additive_mask

        b, length, _ = x.shape
        kv, conv = cache if cache is not None else (None, None)
        for name in ("q_proj", "gate_proj", "r_proj", "sink_proj"):
            tap("self_attn." + name, x)
        tap("self_attn.k_proj", key)
        tap("self_attn.v_proj", value)
        k, v = a.k_proj(key), a.v_proj(value)
        if a.is_sliding:
            k, v = a.k_sconv(k, conv, None), a.v_sconv(v, conv, None)
        else:
            k, v = a.k_sconv(k, key, conv, None), a.v_sconv(v, value, conv, None)
        # Stock preparation includes Q/K/R l2_clip, value RMSNorm and the
        # checkpoint's fused BF16 Metal kernel when eligible.
        q, k, v, r = a._prepare_heads(x, k, v)
        cfg = a.config
        if not a.is_sliding and cfg.log_scaling_n_floor is not None:
            pos = mx.arange(length) + mx.array(kv.offset if kv is not None else 0)[..., None] + 1
            tau = 1 + cfg.log_scaling_alpha * mx.log(mx.maximum(pos / cfg.log_scaling_n_floor, 1))
            q, r = ((t.astype(mx.float32) * tau[..., None, None]).astype(x.dtype) for t in (q, r))
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        if kv is not None:
            k, v = kv.update_and_fetch(k, v)
        size = k.shape[2]
        mask = banded_additive_mask(
            r, a.rel_proj.astype(x.dtype), size - length, size, a.sliding, a.rel_extent, shape_ref=k
        )
        sinks = a.sink_proj(x).transpose(0, 2, 1)[..., None]
        if "sink_bias" in hook:
            sinks = (sinks + hook["sink_bias"]).astype(sinks.dtype)
        mask = mx.concatenate([mask, sinks], axis=-1)
        if kv is not None:
            k, v = kv.with_sink(size)
        else:
            k, v = (
                mx.concatenate([t, mx.zeros((b, a.n_kv, 1, a.head_dim), t.dtype)], axis=2) for t in (k, v)
            )
        scale = a.head_dim**-0.5
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        if record:
            # Reconstruct probabilities from the same grouped Q/K, relative
            # mask and extra zero key. Keep the actual SDPA result for inference.
            grouped = q.astype(mx.float32).reshape(b, a.n_kv, -1, length, a.head_dim)
            dots = grouped @ k.astype(mx.float32)[:, :, None].swapaxes(-1, -2)
            probs = mx.softmax(dots.reshape(mask.shape) * scale + mask, axis=-1)[0].transpose(1, 0, 2)
            info["attn_weights"], info["sinks"] = probs[..., :-1], probs[..., -1]
        out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        out = (out.astype(mx.float32) * mx.sigmoid(a.gate_proj(x).astype(mx.float32))).astype(x.dtype)
        if hook.get("head_scales"):
            scales = np.repeat(_vector(HEADS, hook["head_scales"]), a.head_dim)
            out = (out * mx.array(scales)).astype(x.dtype)
        tap("self_attn.o_proj", out)
        return a.o_proj(out)

    def _gate_up(self, phys, expert, x):
        import mlx.core as mx

        switch = self.text.layers[phys].mlp.switch_mlp
        projected = mx.array(x, dtype=self.text.embed_norm.weight.dtype).reshape(1, 1, 1, 1, D)
        ids = mx.array([[[expert]]], dtype=mx.int32)
        gate, up = (proj(projected, ids).astype(mx.float32) for proj in (switch.gate_proj, switch.up_proj))
        mx.eval(gate, up)
        return np.asarray(gate).reshape(WIDTH), np.asarray(up).reshape(WIDTH)

    @staticmethod
    def _moe(moe, x, hook, info, record):
        import mlx.core as mx
        from mlx_vlm.models.inkling2.language import _route, _combine_routes

        switch = moe.switch_mlp
        bias = moe.e_score_correction_bias
        logits = x.astype(mx.float32) @ moe.gate_weight.astype(mx.float32).T
        if hook.get("route_temp", 1.0) != 1.0:
            logits = logits / hook["route_temp"]
            scores = mx.sigmoid(logits)
            idx = mx.argpartition(-(scores + bias + mx.array(_route_bias(hook))), K - 1, axis=-1)[..., :K]
            selected = mx.take_along_axis(scores, idx, axis=-1)
            total = selected.sum(axis=-1, keepdims=True)
            shares = mx.where(
                total > 0, selected / mx.maximum(total, 1e-38), mx.full(selected.shape, 1.0 / K)
            )
            weights = shares * moe.route_scale
        else:
            if hook.get("pin_experts") or hook.get("ban_experts"):
                bias = bias + mx.array(_route_bias(hook))
            idx, weights = _route(x, moe.gate_weight, bias, moe.top_k, moe.route_scale)
            scores = mx.sigmoid(logits)
        edits = hook.get("neuron_edits")
        if not edits:
            if 1 < x.shape[1] <= 8 and getattr(switch.down_proj, "mode", None) == "nvfp4":
                routed = switch.masked(x, idx.astype(mx.int32))
            else:
                routed = switch(x, idx)
        if edits or record:
            gate, up, edited = _switch_projections(switch, x, idx, edits)
            if edits:
                routed = edited
        if record:
            info["ids"], info["scores"], info["router"] = idx[0], weights[0] / moe.route_scale, scores[0]
            info["samples"] = mx.stack([gate, up, routed[..., :8]], axis=-2)[0]
        if hook.get("expert_scales"):
            weights = weights * mx.array(_vector(E, hook["expert_scales"]))[idx]
        return _combine_routes(routed, weights)


def _edit_activations(activated, ids, edits):
    import mlx.core as mx

    # Gather only edited coordinates. Each scatter preserves untouched routes and dtype.
    for expert, neurons in edits.items():
        columns = mx.array([int(n) for n in neurons])
        original = activated[..., columns]
        scale = mx.array([spec.get("scale", 1) for spec in neurons.values()], dtype=mx.float32)
        bias = mx.array([spec.get("bias", 0) for spec in neurons.values()], dtype=mx.float32)
        values = original.astype(mx.float32) * scale + bias
        if any("clamp" in spec for spec in neurons.values()):
            mask = mx.array(["clamp" in spec for spec in neurons.values()])
            clamps = mx.array([spec.get("clamp", 0) for spec in neurons.values()], dtype=mx.float32)
            values = mx.where(mask, clamps, values)
        activated[..., columns] = mx.where(
            (ids == int(expert))[..., None], values.astype(activated.dtype), original
        )
    return activated


def _switch_projections(switch, x, idx, edits):
    """Mirror single-device SwitchGLU's reduction geometry, sharing its telemetry taps."""
    import mlx.core as mx
    from mlx_vlm.models.linear import DECODE_BLOCK_SIZE
    from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

    if not switch.training and 1 < x.shape[1] <= DECODE_BLOCK_SIZE:
        from mlx_vlm.models.fast_ops import exact_affine_switch_gate_up
        from mlx_vlm.models.quantized_verifier import (
            exact_quantized_selected_linear,
            exact_quantized_switch_linear,
        )

        pair = exact_affine_switch_gate_up(switch, x, idx)
        if pair is None:
            pair = (
                exact_quantized_switch_linear(switch.up_proj, x, idx),
                exact_quantized_switch_linear(switch.gate_proj, x, idx),
            )
        up, gate = pair
        if up is not None and gate is not None:
            if not edits:
                return gate[..., :8], up[..., :8], None
            hidden = _edit_activations(switch.activation(up, gate), idx, edits)
            routed = exact_quantized_selected_linear(switch.down_proj, hidden, idx)
            if routed is not None:
                return gate[..., :8], up[..., :8], routed
        # SwitchGLU falls back to tokenwise dispatch for unsupported projections.
        parts = [
            _switch_projections(switch, x[:, i : i + 1], idx[:, i : i + 1], edits) for i in range(x.shape[1])
        ]
        return tuple(mx.concatenate(group, axis=1) if group[0] is not None else None for group in zip(*parts))

    projected = mx.expand_dims(x, (-2, -3))
    sort = idx.size >= 64
    ids = idx
    if sort:
        projected, ids, inverse = _gather_sort(projected, idx)

    def restore(rows):
        rows = rows.squeeze(-2)
        return _scatter_unsort(rows, inverse, idx.shape) if sort else rows

    up = switch.up_proj(projected, ids, sorted_indices=sort)
    gate = switch.gate_proj(projected, ids, sorted_indices=sort)
    routed = None
    if edits:
        hidden = _edit_activations(switch.activation(up, gate).squeeze(-2), ids, edits)
        routed = restore(switch.down_proj(mx.expand_dims(hidden, -2), ids, sorted_indices=sort))
    return restore(gate[..., :8]), restore(up[..., :8]), routed


def _seed(text):
    return int.from_bytes(hashlib.blake2s(text.encode(), digest_size=4).digest(), "little")


class MockInklingEngine(_Surgery):
    """Deterministic synthetic signals for API and UI testing, with real NumPy edits."""

    model_id = "mock/Inkling-2-Mini"
    _vocab = (
        " the",
        " jumps",
        " 4",
        " cedar",
        " over",
        " fox",
        " 180",
        " no",
        " miles",
        ".",
        " is",
        " a",
        " bank",
        " in",
        " Oslo",
        " next",
    )

    def __init__(self):
        super().__init__()
        self.config = {
            "model_type": "inkling2_loop",
            "text_config": {
                "hidden_size": D,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": HEADS,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "n_routed_experts": E,
                "num_experts_per_tok": K,
                "intermediate_size": WIDTH,
                "loop_config": dict(core_start=6, core_end=18, num_passes=3, gate_rank=64),
            },
        }
        # Per-layer precision from the 3-bit checkpoint (8ed5cee3). No cache
        # or model installation is required to render the mock catalog.
        bits_by_layer = {
            "mlp.switch_mlp.gate_proj": "222222333433444444333333",
            "mlp.switch_mlp.up_proj": "222222333333444444333333",
            "mlp.switch_mlp.down_proj": "333333444444444444334444",
            "self_attn.gate_proj": "444444444446444446444444",
            "self_attn.q_proj": "664446666666666666444446",
            "self_attn.r_proj": "444444644446444446444444",
        }
        self._weights, self._words = {}, {}

        def add(key, shape, bits=None):
            if key.startswith("layers."):
                _, layer, name = key.split(".", 2)
                if name in bits_by_layer:
                    bits = int(bits_by_layer[name][int(layer)])
            self._catalog[key] = dict(
                key=key,
                shape=list(shape),
                quantized=bits is not None,
                bits=bits,
                group_size=64 if bits else None,
                mode="affine" if bits else None,
                dtype="float32",
            )

        add("lm_head", (201024, D), 6)
        add("embed_tokens", (201024, D), 4)
        add("message_queries", (12, 4, D))
        add("final_input.query", (D,))
        add("embed_norm", (D,))
        add("norm", (D,))
        for p in range(24):
            prefix = f"layers.{p}."
            glob = p % 6 == 5
            if p:
                add(prefix + "attention_input.query", (3, D) if glob else (D,))
            for norm in (
                ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm")
                if glob
                else ("input_layernorm",)
            ):
                add(prefix + norm, (D,))
            add(prefix + "post_attention_layernorm", (D,))
            add(prefix + "mlp_input.query", (D,))
            add(prefix + "attn_sconv", (D, 4, 1))
            add(prefix + "mlp_sconv", (D, 4, 1))
            add(prefix + "mlp.gate_weight", (E, D))
            add(prefix + "mlp.e_score_correction_bias", (E,))
            for name in ("gate", "up", "down"):
                add(
                    prefix + "mlp.switch_mlp." + name + "_proj",
                    (E, D, WIDTH) if name == "down" else (E, WIDTH, D),
                )
            if 6 <= p < 18:
                for channel in CHANNELS:
                    base = prefix + "controllers." + channel + "."
                    add(base + "down_weight", (64, 2 * D))
                    add(base + "forget_weight", (D, 64))
                    add(base + "gain_weight", (D, 64))
            a = prefix + "self_attn."
            for name, n in (
                ("q", 3072),
                ("k", 1024),
                ("v", 1024),
                ("r", 384),
                ("gate", 3072),
                ("sink", 24),
            ):
                add(a + name + "_proj", (n, D), None if name == "sink" else 6)
            add(a + "o_proj", (D, 3072), 6)
            add(a + "q_scale", (24, 128))
            add(a + "rel_scale", (24, 16))
            add(a + "rel_proj", (16, 1024))
            for name in ("k_sconv", "v_sconv"):
                if glob:
                    add(a + name + ".static_weight", (4, 1024))
                    add(a + name + ".weight_proj", (32, D))
                else:
                    add(a + name, (1024, 4, 1))
        self.config["quantization"] = {
            ("language_model." if k == "lm_head" else "language_model.model.") + k: {
                field: info[field] for field in ("bits", "group_size", "mode")
            }
            for k, info in self._catalog.items()
            if info["quantized"]
        }
        self._wave = np.sin(np.arange(D, dtype=np.float32) * 0.023)
        self._wave2 = np.cos(np.arange(D, dtype=np.float32) * 0.071)

    def _read(self, t):
        return self._weights.get(t, ())

    def _snapshot(self, raw):
        return raw  # immutable tuple of read-only patches, () is the procedural original

    def _install_weights(self, t, raw):
        if raw:
            self._weights[t] = raw
        else:
            self._weights.pop(t, None)

    def _matrix(self, t: Target, raw: tuple, start: int, end: int) -> np.ndarray:
        _, nc = self._shape(t)
        row = np.random.default_rng(_seed(str(t))).standard_normal(nc, dtype=np.float32) * 0.02
        if t[0] == "norm":
            row.fill(1)
        if t[0] == "lm_head" and start < len(self._vocab):
            x = np.broadcast_to(row, (end - start, nc)).copy()
            for i in range(start, min(end, len(self._vocab))):
                x[i - start] = np.roll(row, 47 * (i + 1))
        elif t[0].endswith(("switch_mlp.gate_proj", "switch_mlp.up_proj")):
            # Give mock neurons distinct, reproducible projections across arbitrary windows.
            phases = np.arange(start, end, dtype=np.float32) * (1.7 if "gate" in t[0] else 2.3)
            x = np.cos(phases[:, None]) * row
        else:
            x = np.broadcast_to(row, (end - start, nc))
        if raw:
            x = x.copy()
            for offset, patch in raw:
                a, b = max(start, offset), min(end, offset + len(patch))
                if a < b:
                    x[a - start : b - start] = patch[a - offset : b - offset]
        return x

    def _apply(self, plan: _Plan, target: Target, raw: tuple) -> tuple:
        if target[0] not in ("lm_head", "embed_tokens"):
            return super()._apply(plan, target, raw)
        # The mock vocabulary consists of runs of identical rows. Operate on
        # one representative per run, including seeded synthetic perturbations.
        spec = plan.spec
        nr, nc = self._shape(target)
        boundaries = {0, nr}
        if target[0] == "lm_head":
            boundaries.update(range(len(self._vocab) + 1))
        for i, x in raw:
            boundaries.update((i, i + len(x)))
        if spec["op"] == "set_cells":
            for r, _, _ in spec["cells"]:
                boundaries.update((r, r + 1))
        elif spec["op"].endswith("_slice"):
            rows, cols = _slice(spec, (nr, nc))
            boundaries.update((rows.start, rows.stop))
        points = sorted(boundaries)
        rng = np.random.default_rng(spec.get("seed", 0))
        result = []
        for start, stop in zip(points, points[1:]):
            row = self._matrix(target, raw, start, start + 1).copy()
            if spec["op"] == "scale":
                row *= spec["scale"]
            elif spec["op"] == "add_noise":
                row += rng.standard_normal(nc, dtype=np.float32) * spec["std"]
            elif spec["op"] == "set_cells":
                for r, c, val in spec["cells"]:
                    if r == start:
                        row[0, c] = val
            elif rows.start <= start < rows.stop:
                row[:, cols] *= 0.0 if spec["op"] == "zero_slice" else spec["scale"]
            result.append((start, np.broadcast_to(row, (stop - start, nc))))
        return tuple(result)

    def _encode(self, t, raw, x, start, spec):
        x.flags.writeable = False
        return x

    def _splice(self, t, raw, start, end, chunks):
        return raw + tuple((start + 4096 * i, chunk) for i, chunk in enumerate(chunks))

    def _statistics(self, t, raw):
        nr, _ = self._shape(t)
        if t[0].endswith(("switch_mlp.gate_proj", "switch_mlp.up_proj")):
            return _stats(self._matrix(t, raw, 0, nr))
        # Repeated original rows let sparse edits of the 201k-row vocabulary
        # stay proportional to the number of edited rows.
        ends = sorted({0, nr} | {i for offset, patch in raw for i in (offset, offset + len(patch))})
        stats = []
        for a, b in zip(ends, ends[1:]):
            patch = next(((o, x) for o, x in reversed(raw) if o <= a < o + len(x)), None)
            if patch:
                o, x = patch
                if x.strides[0] == 0:
                    stats.append((b - a, _stats(x[:1]), b - a))
                else:
                    stats.append((b - a, _stats(x[a - o : b - o]), 1))
            else:
                stats.append((b - a, _stats(self._matrix(t, (), 0, 1)), b - a))
        mean = sum(n * s["mean"] for n, s, _ in stats) / nr
        return dict(
            min=min(s["min"] for _, s, _ in stats),
            max=max(s["max"] for _, s, _ in stats),
            mean=mean,
            std=math.sqrt(sum(n * (s["std"] ** 2 + (s["mean"] - mean) ** 2) for n, s, _ in stats) / nr),
            l2_norm=math.sqrt(sum(m * s["l2_norm"] ** 2 for _, s, m in stats)),
        )

    def _calibrate(self, prompts: list[str], targets: list[Target]) -> dict[Target, np.ndarray]:
        return {
            t: np.stack(
                [np.random.default_rng(_seed(p + t[0])).normal(size=self._shape(t)[1]) for p in prompts]
            )
            for t in targets
        }

    def _encode_prompt(self, prompt):
        ids = []
        for piece in re.findall(r"\s*\S+|\s+$", prompt):
            token = 16 + _seed(piece) % 199990
            self._words[token] = piece
            ids.append(token)
        return ids

    def _decode(self, token):
        return self._vocab[token] if token < 16 else self._words.get(token, f"⟨{token}⟩")

    def _winning_row(self, token):
        t = ("lm_head", None)
        return self._matrix(t, self._read(t), token, token + 1)[0]

    def peak_metal_gb(self):
        return 0.0

    def _new_cache(self, indices):
        return [0, 0.0]

    def _patch_runner(self, ids, indices, loops):
        cache = self._new_cache(indices)
        if len(ids) > 1:
            self._batch(ids[:-1], indices, loops, {}, cache)

        def run(patch=None):
            trace = self._batch(ids[-1:], indices, loops, {}, cache.copy(), patch=patch)
            return trace["lens"][-1][1][0]

        return run

    def _gate_up(self, phys, expert, x):
        def project(name):
            target = (f"layers.{phys}.mlp.switch_mlp.{name}_proj", expert)
            return x @ self._matrix(target, self._read(target), 0, WIDTH).T

        return project("gate"), project("up")

    def _neuron_delta(self, phys, moe, selected, weights, edits):
        # Add only the changed down-projection terms to the synthetic residual.
        delta = np.zeros_like(moe)
        for expert, neurons in edits.items():
            tokens, slots = np.nonzero(selected == int(expert))
            if not tokens.size:
                continue
            gate, up = self._gate_up(phys, int(expert), moe[tokens])
            raw, hidden = _hidden(gate, up, neurons)
            target = (f"layers.{phys}.mlp.switch_mlp.down_proj", int(expert))
            cols = list(map(int, neurons))
            down = self._matrix(target, self._read(target), 0, D)[:, cols]
            change = (hidden[:, cols] - raw[:, cols]) @ down.T
            delta[tokens] += change * weights[tokens, slots, None] * 8
        return delta

    def _batch(self, ids, indices, loops, hooks, cache, summary_only=False, patch=None):
        n = len(ids)
        offset = cache[0] if cache else 0
        size = offset + n
        if cache:
            cache[0] = size
        positions = np.arange(offset, size)
        phase = np.asarray(ids, np.float32)[:, None] % 101 * 0.07
        # A prefix-dependent synthetic signal distinguishes prompts ending in the same token.
        previous = cache[1] if cache else 0.0
        history = np.cumsum(phase[:, 0], dtype=np.float64) + previous
        if cache:
            cache[1] = history[-1]
        phase += (0.15 * history / (positions + 1))[:, None]
        x = self._wave[None, :] + np.cos(phase) * self._wave2[None, :]
        result = dict(embed=x, visits=[], lens=[])
        shifts = {}
        for (key, _), patches in self._weights.items():
            p = int(key.split(".")[1]) if key.startswith("layers.") else 0
            shifts[p] = shifts.get(p, 0.0) + 0.03 * len(patches) + 0.01 * float(patches[-1][1][0, 0])
        mid = prelude = None
        blocks = 0
        for v, p in enumerate(indices):
            stage = _phase(v, p, loops)
            hook = resolve_visit_hook(hooks, v, p, stage)
            if p == 6:
                if stage == 1:
                    prelude = x
                else:
                    bank = np.stack([mid, x], axis=1)
                    x = prelude
                blocks = 1
            a = {}
            delta = shifts.get(p, 0.0)
            if 2 <= stage <= loops:
                w = hook.get("msg_bank_mid_weight")
                w = 0.45 if w is None else w
                a["msg_bank_weights"] = np.broadcast_to([w, 1 - w], (n, 4, 2))
                scales = np.array(
                    [hook.get("msg_channel_scales", {}).get(c, 1.0) for c in CHANNELS], np.float32
                )
                msg = (w * bank[:, 0] + (1 - w) * bank[:, 1]) * hook.get("msg_scale", 1.0)
                channels = msg[:, None, :] * scales[None, :, None]
                if patch:
                    channels = patch(v, "msg", channels)
                a["msg_norms"] = np.linalg.norm(channels, axis=-1)
                a["msg_forget"] = np.broadcast_to([0.08, -0.1, 0.03, 0.14], (n, 4)) * hook.get(
                    "forget_scale", 1.0
                )
                a["msg_gain"] = np.broadcast_to([0.23, 0.05, -0.06, 0.19], (n, 4)) * hook.get(
                    "gain_scale", 1.0
                )
                a["msg_overwrite"] = np.abs(a["msg_gain"] * scales) + np.abs(a["msg_forget"])
                delta = (
                    delta
                    + 0.1 * (channels * a["msg_gain"][..., None]).mean(axis=1)
                    - 0.03 * x * a["msg_forget"].mean()
                )
            a["attention"] = x
            a["attn_res_weights"] = np.full((n, blocks + 1), 1 / (blocks + 1))
            if p % 6 == 0:
                blocks += 1
            a["mlp_res_weights"] = np.full((n, blocks + 1), 1 / (blocks + 1))
            sink = 1 / (1 + np.exp(-np.clip(hook.get("sink_bias", 0.0) - 2.0, -60, 60)))
            a["sinks"] = np.full((n, HEADS), sink)
            visible = np.arange(size)[None, :] <= positions[:, None]
            a["attn_weights"] = np.broadcast_to(
                (visible * (1 - sink) / (positions + 1)[:, None])[:, None], (n, HEADS, size)
            )
            heads = _vector(HEADS, hook.get("head_scales", {}))
            moe = x + delta + 0.13 * hook.get("attn_scale", 1.0) * heads.mean() * (1 - sink) * self._wave2
            moe = moe.astype(np.float32)
            if patch:
                moe = patch(v, "attn", moe)
            a["moe"] = moe
            router = np.sin(np.arange(E)[None, :] * 0.47 + p * 2 + stage * 0.3 + phase + moe[:, :1])
            scores = 1 / (1 + np.exp(-np.clip(router / hook.get("route_temp", 1.0), -60, 60)))
            selected = np.argsort(-(scores + _route_bias(hook)), axis=1)[:, :K]
            shares = np.take_along_axis(scores, selected, axis=1)
            shares /= shares.sum(axis=1, keepdims=True)
            a.update(
                ids=selected,
                scores=shares,
                router=scores,
                samples=np.sin(selected[:, :, None, None] + moe[:, :24].reshape(n, 1, 3, 8)),
            )
            expert = _vector(E, hook.get("expert_scales", {}))[selected]
            mix = (shares * expert * (0.7 + selected / E)).sum(axis=1, keepdims=True)
            if not hook.get("skip"):
                output = 0.1 * mix * self._wave
                if hook.get("neuron_edits"):
                    output += self._neuron_delta(p, moe, selected, shares * expert, hook["neuron_edits"])
                if patch:
                    output = patch(v, "mlp", output)
                x = (moe + hook.get("moe_scale", 1.0) * output).astype(np.float32)
                if hook.get("steering_coords"):
                    x += _vector(D, hook["steering_coords"], 0.0)
            if patch:
                x = patch(v, "resid", x)
            a["state"] = x
            result["visits"].append(a)
            if p == 11:
                mid = x
            if p in (5, 17, 23):
                result["pre_norm_rms"] = np.sqrt((x * x).mean(axis=1) + 1e-6)
                norm = ("norm", None)
                head = ("lm_head", None)
                output = x / result["pre_norm_rms"][:, None] * self._matrix(norm, self._read(norm), 0, 1)
                logits = output @ self._matrix(head, self._read(head), 0, len(self._vocab)).T
                result["lens"].append((v, logits))
        result["output"] = output
        return result
