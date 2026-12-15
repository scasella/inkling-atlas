"""CPU-only contracts, edits and integration with a real loopback mock process."""

import base64
from contextlib import closing
from http.client import HTTPConnection
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import inkling_engine as atlas, live
from scripts.record import write_recording


Q = "layers.6.self_attn.q_proj"


class Helpers(unittest.TestCase):
    def test_discovery_skips_incomplete_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HF_HUB_CACHE": tmp}):
            for bits in (2, 3):
                name = atlas.DEFAULT_MODEL.replace("3bit", f"{bits}bit")
                path = Path(tmp) / ("models--" + name.replace("/", "--")) / "snapshots" / "abc"
                path.mkdir(parents=True)
                (path / "config.json").write_text("{}")
                (path / "model.safetensors.index.json").write_text('{"weight_map":{"x":"one.safetensors"}}')
                if bits == 3:
                    self.assertIn("2bit", atlas.auto_discover_model()[1])
                (path / "one.safetensors").touch()
                self.assertEqual(atlas.auto_discover_model(), (path, name))

    def test_reexec_checks_prefix_and_guard(self):
        with (
            patch.object(atlas, "VENV_PYTHON", Path(sys.executable)),
            patch.object(atlas.importlib.util, "find_spec", return_value=None),
            patch.object(os, "execve") as execute,
            patch.dict(os.environ, {"INKLING_ATLAS_NO_REEXEC": "0"}),
        ):
            with patch.object(sys, "prefix", str(Path(sys.executable).parent.parent)):
                atlas.auto_reexec_into_inkling_venv()
                execute.assert_not_called()
            with patch.object(sys, "prefix", "/different"):
                atlas.auto_reexec_into_inkling_venv()
                self.assertEqual(execute.call_args.args[2]["INKLING_ATLAS_NO_REEXEC"], "1")
                os.environ["INKLING_ATLAS_NO_REEXEC"] = "1"
                atlas.auto_reexec_into_inkling_venv()
                execute.assert_called_once()

    def test_visits_and_global_layers(self):
        for loops in range(1, 10):
            indices = atlas.build_layer_indices(loops)
            self.assertEqual(len(indices), 12 + 12 * loops)
            self.assertEqual(indices, list(range(6)) + list(range(6, 18)) * loops + list(range(18, 24)))
            for v, p in enumerate(indices):
                self.assertEqual((v + 1) % 6 == 0, p in {5, 11, 17, 23})
        for loops in (0, 10, True, 3.0):
            with self.assertRaises(ValueError):
                atlas.build_layer_indices(loops)

    def test_scopes(self):
        hooks = dict(
            passes={
                "2": dict(attn_scale=2, skip=True, ban_experts=[3], pin_experts=[6], head_scales={"2": 0})
            },
            layers={11: dict(attn_scale=3, skip=False, ban_experts=[5, 3], head_scales={"7": 2})},
            visits={"23": dict(attn_scale=0, pin_experts=[1], head_scales={"2": 1})},
        )
        self.assertEqual(
            atlas.resolve_visit_hook(hooks, 23, 11, 2),
            dict(
                attn_scale=0,
                skip=False,
                ban_experts=[3, 5],
                pin_experts=[1, 6],
                head_scales={"2": 1, "7": 2},
            ),
        )
        self.assertEqual(atlas.resolve_visit_hook(hooks, 11, 11, 1)["attn_scale"], 3)
        self.assertEqual(atlas.resolve_visit_hook(hooks, 22, 10, 2)["attn_scale"], 2)
        self.assertEqual(atlas.resolve_visit_hook(hooks, 0, 0, 0), {})

    def test_hgt_leace_dense_and_dual(self):
        rng = np.random.default_rng(17)
        for n, d in ((73, 13), (9, 53)):
            x = rng.normal(size=(n, d)) * np.linspace(0.15, 3, d)
            x[:4, :3] += 1
            c = (np.arange(n) < 4).astype(float)
            c = (c - c.mean()) / c.std()
            p = atlas.compute_hgt_leace_projector(x[:4], x[4:])
            xc = x - x.mean(axis=0)
            sigma = xc.T @ c / n
            metric = xc.T @ xc / n + p.ridge_added * np.eye(d)
            dual = np.linalg.solve(metric, sigma)
            np.testing.assert_allclose(p.P_weight, np.outer(sigma, dual) / (sigma @ dual), atol=2e-12)
            self.assertLess(p.max_cov_residual, 1e-12)
            self.assertLess(p.idempotence_err, 1e-12)
            np.testing.assert_allclose(p.P_weight @ p.P_weight, p.P_weight, atol=1e-12)
            clean = x @ (np.eye(d) - p.P_row)
            np.testing.assert_allclose(clean.T @ c / n, 0, atol=1e-12)
            w = rng.normal(size=(5, d))
            np.testing.assert_allclose((x @ p.apply_to_weight(w).T).T @ c / n, 0, atol=1e-12)
        zero = atlas.compute_hgt_leace_projector(np.ones((2, 3)), np.ones((2, 3)))
        self.assertEqual(zero.rank, 0)

    def test_jaccard_lag_three(self):
        ids = [list(range(8))] * 6
        for i in range(7):
            start = 8 * (i % 3)
            ids += [list(range(start, start + 8))] * 12
        ids += [list(range(8))] * 6
        result = np.array(atlas.compute_loop_jaccard(ids, 7))
        np.testing.assert_array_equal(result, result.T)
        for lag, value in ((0, 1.0), (1, 0.0), (3, 1.0)):
            np.testing.assert_array_equal(np.diag(result, k=lag), value)

    def test_layout_roundtrip(self):
        indices = atlas.build_layer_indices(1)
        steps, expected, offsets = [], [], []
        for t in (1, 2, 3):
            offsets.append(sum(x.size for x in expected))
            embed = np.arange(2304) % 41
            expected.append(embed)
            visits = []
            for i in indices:
                fields = dict(
                    attention=2304,
                    moe=2304,
                    ids=8,
                    scores=8,
                    router=128,
                    attn_weights=24 * t,
                    sinks=24,
                    samples=192,
                )
                row = {k: np.arange(size) % 17 + j * 32 + i for j, (k, size) in enumerate(fields.items())}
                expected.extend(row.values())
                visits.append(row)
            expected.extend([-embed, embed + 12])
            steps.append(dict(embed=embed, output=-embed, winningRow=embed + 12, visits=visits))
        actual, raw = atlas.pack_trace_fp16(steps, indices)
        self.assertEqual(actual, offsets)
        self.assertEqual(len(raw), 2 * sum(3 * 2304 + 24 * (4968 + 24 * t) for t in range(1, 4)))
        np.testing.assert_array_equal(np.frombuffer(raw, "<f2"), np.concatenate(expected))
        steps[0]["visits"][0]["sinks"] = []
        with self.assertRaises(ValueError):
            atlas.pack_trace_fp16(steps, indices)


class Studio(unittest.TestCase):
    def setUp(self):
        self.engine = atlas.MockInklingEngine()

    def test_neuron_validation_and_scope_resolution(self):
        hooks = {
            "passes": {2: {"neuron_edits": {95: {17: {"bias": 2}, 412: {"scale": 3}}, 0: {0: {"scale": 0}}}}},
            "layers": {"11": {"neuron_edits": {"95": {"17": {"scale": 2, "bias": -1}}}}},
            "visits": {"23": {"neuron_edits": {"95": {"412": {"clamp": 0}}}}},
        }
        atlas.validate_hooks(hooks, 3)
        edits = atlas.resolve_visit_hook(hooks, 23, 11, 2)["neuron_edits"]
        self.assertEqual(
            edits, {"95": {"17": {"scale": 2, "bias": -1}, "412": {"clamp": 0}}, "0": {"0": {"scale": 0}}}
        )
        self.assertEqual(
            atlas.resolve_visit_hook(hooks, 11, 11, 1)["neuron_edits"],
            {"95": {"17": {"scale": 2, "bias": -1}}},
        )

        def validate(value):
            atlas.validate_hooks({"visits": {"0": {"neuron_edits": value}}}, 3)

        validate({})
        validate({"127": {"1151": {"clamp": -3.2, "scale": 0, "bias": 1}}})
        invalid = [None, [], 3, {"0": None}, {"0": []}, {"0": {}}]
        invalid += [{k: {0: {"scale": 1}}} for k in (-1, 128, True, 2.5, "1.5", " 1", "02")]
        invalid += [{0: {k: {"scale": 1}}} for k in (-1, 1152, False, "nan", "01")]
        invalid += [
            {0: {0: spec}}
            for spec in (
                None,
                {},
                [],
                {"scale": "0"},
                {"clamp": True},
                {"scale": 2, "typo": 1},
                {"clamp": float("inf")},
                {"bias": float("nan"), "clamp": 0},
            )
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate(value)

    def test_inspection_validation_and_trace_lifetime(self):
        e = self.engine
        with self.assertRaises(ValueError):
            e.inspect_neurons(0, 0, 0)
        e.run_trace("a b", 2, 1)
        self.assertEqual(e._neuron_trace.inputs.shape, (24, 4, 2304))
        last = e.inspect_neurons(23, 3, 127, 128, query=1151)
        self.assertEqual(last["pass_idx"], 2)
        self.assertEqual(last["width"], 1152)
        for key, invalid in {
            "visit": (-1, 24, False),
            "token_idx": (-1, 4, 1.0),
            "expert_id": (-1, 128, "1"),
            "top_k": (0, 129, True),
            "sort_by": ("bad", None, []),
            "query": (-1, 1152, "1", False),
        }.items():
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    e.inspect_neurons(**(dict(visit=0, token_idx=0, expert_id=0) | {key: value}))
        e.run_trace("short", 0)
        with self.assertRaises(ValueError):
            e.inspect_neurons(0, 1, 0)

    def test_neuron_stats_ranking_routing_and_edits(self):
        e = self.engine
        hooks = {
            "layers": {"11": {"neuron_edits": {"95": {"17": {"scale": 2, "bias": -0.75}}}}},
            "visits": {
                "23": {
                    "pin_experts": [95],
                    "ban_experts": [0],
                    "neuron_edits": {
                        "95": {"412": {"scale": 0}, "1": {"clamp": 2.5, "bias": -99}, "1151": {"bias": 1}}
                    },
                }
            },
        }
        rec = e.run_trace("a b", 1, hooks=hooks)["recording"]
        self.assertEqual(rec["edits_applied"]["hooks"], hooks)
        hooks["visits"]["23"]["neuron_edits"]["95"]["1"]["clamp"] = 9
        data = e.inspect_neurons(23, 2, 95, top_k=1, query=412)
        self.assertTrue(data["is_routed"])
        self.assertEqual((data["phys"], data["pass_idx"]), (11, 2))
        rank = data["route_rank"]
        self.assertEqual(e._neuron_trace.ids[23, 2, rank], 95)
        self.assertAlmostEqual(data["routing_share"], e._neuron_trace.scores[23, 2, rank])
        self.assertEqual(data["stats"]["active_edits"], 4)
        edited = {r["index"]: r for r in data["edited_neurons"]}
        self.assertIn(edited[412], data["neurons"])
        self.assertEqual(edited[412]["hidden"], 0)
        self.assertEqual(edited[412]["contrib"], 0)
        self.assertEqual(edited[1]["hidden"], 2.5)
        self.assertAlmostEqual(edited[17]["hidden"], 2 * edited[17]["hidden_raw"] - 0.75, places=5)
        self.assertAlmostEqual(edited[1151]["hidden"], edited[1151]["hidden_raw"] + 1, places=5)
        for r in edited.values():
            g, u = r["gate"], r["up"]
            expected = 4 * np.tanh(g / 4) / (1 + np.exp(-g)) * 25 * np.tanh(u / 25)
            self.assertAlmostEqual(r["hidden_raw"], expected, places=5)
            self.assertAlmostEqual(r["contrib"], abs(r["hidden"]) * r["down_norm"], places=5)
        self.assertEqual(e.inspect_neurons(11, 0, 95)["stats"]["active_edits"], 1)
        idle = e.inspect_neurons(23, 2, 0)
        self.assertFalse(idle["is_routed"])
        self.assertIsNone(idle["route_rank"])
        self.assertEqual(idle["routing_share"], 0)
        self.assertEqual(idle["edited_neurons"], [])
        for sort, key in {
            "abs_hidden": lambda r: -abs(r["hidden"]),
            "hidden": lambda r: -r["hidden"],
            "neg_hidden": lambda r: r["hidden"],
            "index": lambda r: r["index"],
            "contrib": lambda r: -r["contrib"],
        }.items():
            rows = e.inspect_neurons(23, 2, 95, sort_by=sort)["neurons"]
            self.assertEqual(len(rows), 24)
            self.assertEqual(rows, sorted(rows, key=key))
        json.dumps(data, allow_nan=False)

    def test_dla_all_routes_and_linear_readout(self):
        e = self.engine
        rec = e.run_trace("A B C", 0)["recording"]
        trace = e._neuron_trace
        top, foil = [c[0] for c in rec["steps"][2]["choices"][:2]]
        ids = trace.ids[23, 2].tolist()
        result = e.inspect_neurons(23, 2, ids[0], foil_id=foil, include_experts=True)
        self.assertEqual((result["target_id"], result["foil_id"]), (top, foil))
        self.assertEqual(result["target_text"], e._decode(top))
        self.assertEqual(result["foil_text"], e._decode(foil))
        self.assertEqual([x["expert_id"] for x in result["expert_dla_all"]], ids)
        self.assertEqual(len(ids), 8)
        self.assertEqual(result["expert_dla_all"][0]["dla"], result["expert_dla"])
        # Project the complete expert vector independently of the neuron ranking.
        direction = e._winning_row(top).astype(np.float64) - e._winning_row(foil)
        direction *= e._matrix(("norm", None), (), 0, 1)[0] / trace.pre_norm_rms[2]
        for i, item in enumerate(result["expert_dla_all"]):
            gate, up = e._gate_up(11, ids[i], trace.inputs[23, 2])
            hidden = atlas._hidden(gate, up, {})[0].astype(np.float64)
            down = e._matrix(("layers.11.mlp.switch_mlp.down_proj", ids[i]), (), 0, atlas.D)
            expected = float(direction @ (down @ hidden)) * trace.scores[23, 2, i].item()
            self.assertAlmostEqual(expected, item["dla"], places=8)
        self.assertNotEqual(result["expert_dla"], 0)
        for sort, key in (
            ("dla_abs", lambda x: -abs(x)),
            ("dla_pos", lambda x: -x),
            ("dla_neg", lambda x: x),
        ):
            data = e.inspect_neurons(23, 2, ids[0], foil_id=foil, sort_by=sort)
            self.assertIsNone(data["expert_dla_all"])
            values = [row["dla"] for row in data["neurons"]]
            self.assertEqual(values, sorted(values, key=key))
            for row in data["neurons"]:
                self.assertAlmostEqual(row["dla"], row["dla_unit"] * data["routing_share"])
        reverse = e.inspect_neurons(23, 2, ids[0], target_id=foil, foil_id=top)
        self.assertAlmostEqual(reverse["expert_dla"], -result["expert_dla"])
        idle = e.inspect_neurons(23, 2, next(i for i in range(128) if i not in ids))
        self.assertTrue(all(r["dla"] == r["dla_unit"] for r in idle["neurons"]))
        self.assertIsNone(idle["foil_text"])
        for opt in (dict(target_id=-1), dict(foil_id=True), dict(include_experts=1)):
            with self.assertRaises(ValueError):
                e.inspect_neurons(23, 2, ids[0], **opt)

    def test_patch_prefix_restore_and_sweep_isolation(self):
        e = self.engine
        indices = atlas.build_layer_indices(3)
        ids = e._encode_prompt("The Colosseum is in")
        fresh = e._batch(ids, indices, 3, {}, None)["lens"][-1][1][-1]
        replay = e._patch_runner(ids, indices, 3)
        replay(lambda v, name, value: 0 * value if v == 23 and name == "resid" else value)
        np.testing.assert_allclose(replay(), fresh, rtol=0, atol=1e-5)
        e.edit_weight(dict(op="scale", key="norm", scale=0.9))
        e.run_trace("Keep this trace", 0, hooks={"visits": {"23": {"msg_scale": 0}}})
        saved, trace = e.recipe(), e._neuron_trace
        for component in ("resid", "attn", "mlp", "msg"):
            events = []
            result = e.patch_sweep(
                "The Eiffel Tower is in",
                "The Colosseum is in",
                component=component,
                progress=lambda n, total: events.append((n, total)),
            )
            expected = list(range(18, 42)) if component == "msg" else list(range(48))
            self.assertEqual([v["visit"] for v in result["visits"]], expected)
            self.assertEqual(events, [(i, len(expected)) for i in range(len(expected) + 1)])
            self.assertNotEqual(result["target_id"], result["foil_id"])
            denom = result["clean_logit_diff"] - result["corrupt_logit_diff"]
            self.assertGreater(abs(denom), 1e-6)
            for row in result["visits"]:
                delta = row["logit_diff"] - result["corrupt_logit_diff"]
                self.assertAlmostEqual(delta, row["delta_logit_diff"])
                self.assertAlmostEqual(delta / denom, row["recovery"])
                self.assertTrue(0 <= row["prob_target"] <= row["top1_prob"] <= 1)
            if component == "resid":
                self.assertAlmostEqual(result["visits"][-1]["recovery"], 1)

        def cancel(n, total):
            if n == 2:
                raise BrokenPipeError()

        with self.assertRaises(BrokenPipeError):
            e.patch_sweep("one", "two", progress=cancel)
        self.assertEqual(e.recipe(), saved)
        self.assertIs(e._neuron_trace, trace)

    def test_neuron_effect_is_routed_and_identity_preserves_trace(self):
        e = self.engine

        def run(spec, expert=95):
            h = dict(pin_experts=[95], ban_experts=[1])
            if spec:
                h["neuron_edits"] = {str(expert): {"412": spec}}
            return e.run_trace("a b", 0, hooks={"visits": {"23": h}})["recording"]

        clean = run(None)
        for rec in (run({"scale": 1, "bias": 0}), run({"clamp": 9}, 1)):
            self.assertEqual(rec["values"], clean["values"])
            self.assertEqual(rec["steps"], clean["steps"])
        changed = run({"clamp": 9})
        self.assertNotEqual(changed["values"], clean["values"])
        self.assertNotEqual(changed["steps"][-1]["choices"], clean["steps"][-1]["choices"])
        self.assertEqual(changed["steps"][-1]["visit_meta"][:23], clean["steps"][-1]["visit_meta"][:23])

    def test_neuron_norm_cache_weight_change_and_revert(self):
        e = self.engine
        e.run_trace("fox", 0)

        def inspect():
            return e.inspect_neurons(23, 0, 95, top_k=1, sort_by="index", query=412)["neurons"][-1]

        key = "layers.11.mlp.switch_mlp.down_proj"
        with patch.object(e, "_matrix", wraps=e._matrix) as matrix:
            orig = inspect()
            self.assertGreater(orig["down_norm"], 0)
            self.assertEqual(inspect(), orig)
            self.assertEqual(sum(c.args[0][0] == key for c in matrix.call_args_list), 1)
        e.edit_weight(dict(op="zero_slice", key=key, expert_id=95, col_start=412, col_end=413))
        self.assertEqual(inspect()["down_norm"], 0)
        e.revert_weight(all=True)
        self.assertEqual(inspect(), orig)
        e.edit_weight(
            dict(op="zero_slice", key=key.replace("down", "gate"), expert_id=95, row_start=412, row_end=413)
        )
        self.assertEqual(inspect()["hidden_raw"], 0)

    def test_expert_isolation_noise_replay_and_head_slices(self):
        e = self.engine
        key = "layers.4.mlp.switch_mlp.down_proj"

        def read(expert):
            return e.inspect_tensor(key, expert_id=expert)["values"]

        original, other = read(5), read(6)
        noise = dict(key=key, expert_id=5, op="add_noise", std=0.02, seed=17)
        e.edit_weight(noise)
        changed = read(5)
        self.assertNotEqual(changed, original)
        self.assertEqual(read(6), other)
        e.revert_weight(key=key)
        self.assertEqual(read(5), original)
        e.edit_weight(noise)
        self.assertEqual(read(5), changed)
        for name, row, col in (("q_proj", 128, 0), ("o_proj", 0, 128)):
            key = "layers.6.self_attn." + name
            e.edit_weight(dict(op="scale_slice", key=key, head_idx=1, scale=0))
            self.assertEqual(e.inspect_tensor(key, row_start=row, col_start=col)["values"][0][0], 0)
            self.assertNotEqual(e.inspect_tensor(key)["values"][0][0], 0)

    def test_baseline_before_and_after_edit_and_recipe_rollback(self):
        e = self.engine
        original = e.run_trace("one", 0)["recording"]
        baseline = e._baselines["one", 0, False]
        e.edit_weight(dict(op="scale", key=Q, scale=0))
        edited = e.run_trace("one", 0)["recording"]
        self.assertIs(e._baselines["one", 0, False], baseline)
        self.assertGreater(edited["metrics"]["kl_vs_baseline"], 0)
        self.assertEqual(edited["steps"][0]["baseline_choices"], original["steps"][0]["choices"])
        fresh = e.run_trace("two", 0)["recording"]
        self.assertGreater(fresh["metrics"]["kl_vs_baseline"], 0)
        recipe = e.recipe()
        with self.assertRaises(ValueError):
            e.import_recipe(dict(weight_edits=[dict(op="scale", key="norm", scale=2), dict(op="bad", key=Q)]))
        self.assertEqual(e.recipe(), recipe)
        self.assertFalse(e.inspect_tensor("norm")["is_edited"])
        self.assertEqual(e.inspect_tensor(Q)["stats"]["l2_norm"], 0.0)
        e.revert_weight(all=True)
        self.assertEqual(
            e.run_trace("two", 0)["recording"]["steps"][0]["choices"], fresh["steps"][0]["baseline_choices"]
        )

    def test_sparse_vocabulary_and_selective_restore(self):
        e = self.engine
        key = "lm_head"
        original = e.inspect_tensor(key, row_start=200001)
        edit = e.edit_weight(dict(key=key, op="scale", scale=0.5))
        self.assertAlmostEqual(e.inspect_tensor(key)["stats"]["l2_norm"], original["stats"]["l2_norm"] / 2)
        e.edit_weight(dict(key=key, op="set_cells", cells=[[0, 0, 11], [200001, 1, 12]]))
        e.revert_weight(edit_id=edit["edit_id"])
        self.assertEqual(e.inspect_tensor(key)["values"][0][0], 11)
        values = e.inspect_tensor(key, row_start=200001)["values"]
        self.assertEqual(values[0][1], 12)
        self.assertEqual(values[0][0], original["values"][0][0])
        e.revert_weight(all=True)
        self.assertEqual(e.inspect_tensor(key, row_start=200001), original)

    def test_16_tokens_and_nine_passes(self):
        rec = self.engine.run_trace("test", 16, 9, compare_baseline=False)["recording"]
        self.assertEqual(len(rec["steps"]), 17)
        step = rec["steps"][-1]
        self.assertEqual(len(step["visit_meta"]), 120)
        self.assertEqual(len(step["pass_lens"]), 11)
        self.assertEqual(step["visit_meta"][-1]["pass_idx"], 10)
        self.assertEqual(
            len(base64.b64decode(rec["values"])) // 2 - step["offset"], 3 * 2304 + 120 * (4968 + 24 * 17)
        )

    def test_switch_glu_stock_short_prefill_and_sorted_edits(self):
        # Stand-ins preserve SwitchGLU's route shapes and use an asymmetric activation
        # so swapping up/gate or editing before restoring routes breaks the comparison.
        def gather(x, ids):
            order = np.argsort(ids.ravel())
            return x.reshape(-1, 1, 8)[order // atlas.K], ids.ravel()[order], np.argsort(order)

        def scatter(x, inverse, shape):
            return x[inverse].reshape(*shape, 8)

        def up(x, ids, sorted_indices):
            return x + ids[..., None, None].astype(x.dtype)

        def gate(x, ids, sorted_indices):
            return x * 2 + np.zeros((*ids.shape, 1, 8), dtype=x.dtype)

        def pair(switch, x, ids):
            return up(x[:, :, None, None, :], ids, False).squeeze(-2), gate(
                x[:, :, None, None, :], ids, False
            ).squeeze(-2)

        def activate(u, g):
            return (u - 3 * g).astype(np.float16)

        class Switch:
            training = False
            gate_proj = staticmethod(gate)
            up_proj = staticmethod(up)
            activation = staticmethod(activate)

            def down_proj(self, h, ids, sorted_indices):
                self.sorted = sorted_indices
                return h * 2

            def __call__(self, x, ids):
                self.stock = True
                return activate(*pair(self, x, ids)) * 2

        switch = Switch()
        moe = SimpleNamespace(
            switch_mlp=switch,
            e_score_correction_bias=0,
            top_k=8,
            route_scale=8,
            gate_weight=np.zeros((128, 8), np.float32),
        )

        def route(x, *args):
            ids = (np.arange(x.shape[1] * 8).reshape(1, -1, 8) + 2) % 11
            return ids, np.ones_like(ids, dtype=np.float32)

        def selected(proj, hidden, ids):
            switch.short = True
            return proj(hidden[..., None, :], ids, False).squeeze(-2)

        modules = {
            "mlx": SimpleNamespace(core=np),
            "mlx.core": np,
            "mlx_vlm.models.inkling2.language": SimpleNamespace(_route=route, _combine_routes=lambda r, w: r),
            "mlx_vlm.models.linear": SimpleNamespace(DECODE_BLOCK_SIZE=8),
            "mlx_vlm.models.switch_layers": SimpleNamespace(_gather_sort=gather, _scatter_unsort=scatter),
            "mlx_vlm.models.fast_ops": SimpleNamespace(exact_affine_switch_gate_up=pair),
            "mlx_vlm.models.quantized_verifier": SimpleNamespace(
                exact_quantized_selected_linear=selected, exact_quantized_switch_linear=None
            ),
        }
        with patch.dict(sys.modules, modules), patch.object(np, "sigmoid", lambda x: x, create=True):
            for length in (1, 4, 8, 12):
                x = np.arange(length * 8, dtype=np.float16).reshape(1, length, 8)
                ids, _ = route(x)

                def run(edits):
                    switch.stock = switch.short = False
                    return atlas.InklingSurgeryEngine._moe(moe, x, {"neuron_edits": edits}, {}, True)

                ref = run({})
                self.assertTrue(switch.stock)
                same = run({"3": {"0": {"scale": 1, "bias": 0}}})
                self.assertFalse(switch.stock)
                self.assertEqual(switch.short, 1 < length <= 8)
                self.assertEqual(switch.sorted, length > 8)
                np.testing.assert_array_equal(same, ref)
                changed = run(
                    {"3": {"0": {"scale": 0}, "1": {"clamp": 2.5, "scale": 0}}, "5": {"1": {"bias": 1}}}
                )
                self.assertEqual(changed.dtype, ref.dtype)
                ref[ids == 3, 0] = 0
                ref[ids == 3, 1] = 5
                ref[ids == 5, 1] += 2
                np.testing.assert_array_equal(changed, ref)

    def test_real_forward_recurrence_with_numpy_standins(self):
        # Exercise the actual engine loop with a layer that adds a known
        # vector. The test does not import or execute any MLX implementation.
        engine = object.__new__(atlas.InklingSurgeryEngine)
        d = atlas.D

        def rms(x, weight, eps):
            return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)

        core = SimpleNamespace(
            stack=np.stack,
            float32=np.float32,
            array=np.array,
            broadcast_to=np.broadcast_to,
            linalg=np.linalg,
            softmax=lambda x, axis: atlas._softmax(x),
            fast=SimpleNamespace(rms_norm=rms),
        )
        engine.text = SimpleNamespace(
            embed=lambda ids: np.zeros((1, 1, d), np.float32),
            message_queries=np.zeros((12, 4, d), np.float32),
            layers=list(range(24)),
            final_input=lambda blocks, x: x[..., None, :],
            norm=lambda x: x,
        )
        engine.lm = SimpleNamespace(_logits_from_norm=lambda h: h)
        taps = []

        def layer(p, x, blocks, message, cache, hook, info, tap, record):
            if p == 6:
                taps.append((x.copy(), len(blocks), message))
            if p % 6 == 0:
                blocks.append(x)
            out = x.copy()
            out[..., p] += 1
            return out

        engine._layer = layer
        hooks = {
            "passes": {
                "2": {"msg_bank_mid_weight": 1.0},
                "3": {"msg_bank_mid_weight": 0.0, "msg_channel_scales": {"k": 0}},
            }
        }
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=core), "mlx.core": core}):
            y = engine._forward(np.array([[1]]), 3, hooks)
        self.assertEqual(len(taps), 3)
        self.assertIsNone(taps[0][2])
        for x, length, _ in taps:
            self.assertEqual(length, 1)
            np.testing.assert_array_equal(x[0, 0, :6], 1)
            np.testing.assert_array_equal(x[0, 0, 6:], 0)
        mid, end = taps[1][2], taps[2][2]
        np.testing.assert_array_equal(mid[..., 12:], 0)
        self.assertGreater(mid[0, 0, 0, 11], 0)
        self.assertGreater(end[0, 0, 0, 17], 0)
        np.testing.assert_array_equal(end[..., 1, :], 0)
        np.testing.assert_array_equal(y[0, 0, :24], 1)

    def test_portable_and_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            self.engine.export_inventory_and_crops(dest)
            crops = json.loads((dest / "crops.json").read_text())
            blob = np.fromfile(dest / "crops.bin", dtype="<f2")
            for name in (Q, "message_queries", "layers.2.mlp.gate_weight"):
                offset, h, w = crops[name + "[0]"]
                self.assertEqual((h, w), (1, 2304))
                row = self.engine.inspect_tensor(name, include_row0=True)["row0"]
                np.testing.assert_array_equal(blob[offset : offset + w], np.array(row, dtype="<f2"))
            write_recording(self.engine, "a b", 1, 1, prefix=dest / "pair", portable=dest / "a.inkling.json")
            rec = json.loads((dest / "a.inkling.json").read_text())
            self.assertEqual(len(rec["steps"]), 3)
            self.assertEqual(rec["count"], 2)
            self.assertEqual(base64.b64decode(rec.pop("values")), (dest / "pair.bin").read_bytes())
            self.assertEqual(rec, json.loads((dest / "pair.json").read_text()))


class _HTTPBuffer:
    """Run the same HTTP wire exchange when a sandbox denies TCP bind."""

    def __init__(self, server):
        self.server = server
        self.request = BytesIO()
        self.response = BytesIO()

    def sendall(self, data):
        self.request.write(data)

    def makefile(self, *args, **kwargs):
        request = SimpleNamespace(
            makefile=lambda *_: BytesIO(self.request.getvalue()), sendall=self.response.write
        )
        live.Handler(request, ("127.0.0.1", 0), self.server)
        self.response.seek(0)
        return self.response

    def close(self):
        pass


class MockHTTP(unittest.TestCase):
    server = None

    @classmethod
    def connection(cls):
        conn = HTTPConnection("127.0.0.1", cls.port, timeout=10)
        if cls.server:
            conn.sock = _HTTPBuffer(cls.server)
        return closing(conn)

    @classmethod
    def setUpClass(cls):
        proc = subprocess.Popen(
            [sys.executable, "scripts/live.py", "--mock", "--port", "0"],
            cwd=atlas.ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        cls.addClassCleanup(proc.stdout.close)
        cls.addClassCleanup(proc.wait, timeout=5)
        cls.addClassCleanup(proc.terminate)
        line = proc.stdout.readline()
        match = re.search(r"127\.0\.0\.1:(\d+)", line)
        if match:
            cls.port = int(match[1])
        else:
            error = line + proc.stdout.read()
            if "PermissionError" not in error or "socket.bind" not in error:
                raise RuntimeError(error)
            print("TCP bind denied, using in-memory HTTP transport", file=sys.stderr)
            cls.port = 4174
            with patch.object(
                live, "ThreadingHTTPServer", return_value=SimpleNamespace(server_port=cls.port)
            ):
                cls.server = live.make_server(atlas.MockInklingEngine())
        cls.origin = f"http://127.0.0.1:{cls.port}"
        with cls.connection() as conn:
            conn.request("GET", "/")
            page = conn.getresponse()
            assert "blob:" in page.getheader("Content-Security-Policy")
            cls.token = re.search(rb'<meta name="local-recorder" content="([^"]+)">', page.read())[1].decode()

    def request(self, path, body=None, expected=200, **headers):
        defaults = {
            "Origin": self.origin,
            "X-Atlas-Session": self.token,
            "Content-Type": "application/json",
        }
        with self.connection() as conn:
            conn.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body),
                headers=defaults | headers,
            )
            response = conn.getresponse()
            raw = response.read()
            self.assertEqual(response.status, expected, raw[:200])
            if "ndjson" in response.getheader("Content-Type"):
                return [json.loads(x) for x in raw.splitlines()]
            return json.loads(raw)

    def test_auth_and_validation(self):
        for header in (
            {"Host": "example.com"},
            {"Origin": "https://example.com"},
            {"X-Atlas-Session": "bad"},
        ):
            self.assertIn("error", self.request("/api/run", {}, 403, **header))
        self.request("/api/status", None, 403, **{"X-Atlas-Session": ""})
        self.request("/api/run", dict(prompt="test", loop_passes=10), 400)
        self.request("/api/run", dict(prompt="test", tokens=-1), 400)
        self.request("/api/tensor/inspect", dict(key="__dict__"), 400)
        self.request("/api/weight/edit", dict(op="set_cells", key=Q, cells=[[-1, 0, 3]]), 400)
        self.request("/api/weight/revert", {}, 400)

    def test_neuron_endpoint(self):
        path = "/api/neurons/inspect"
        params = dict(visit=23, token_idx=0, expert_id=95, query=412)
        self.request(path, params, 403, **{"X-Atlas-Session": ""})
        hooks = {"visits": {"23": {"neuron_edits": {"95": {"412": {"scale": 0}}}}}}
        self.request("/api/run", dict(prompt="Hi", tokens=0, hooks=hooks))
        data = self.request(path, params)
        self.assertEqual(data["edited_neurons"][0]["hidden"], 0)
        self.assertEqual(data["stats"]["active_edits"], 1)
        self.request(path, params | {"query": 1152}, 400)
        self.request(
            "/api/run", dict(prompt="Hi", hooks={"layers": {"0": {"neuron_edits": {"128": {}}}}}), 400
        )

    def test_patch_endpoint_and_stream(self):
        path = "/api/patch/sweep"
        pair = dict(clean_prompt="17 + 25 =", corrupt_prompt="17 + 40 =", component="msg", stride=2)
        result = self.request(path, pair)
        self.assertEqual([r["visit"] for r in result["visits"]], list(range(18, 42, 2)))
        self.assertTrue(all(2 <= r["pass_idx"] <= 3 for r in result["visits"]))
        events = self.request(path, pair, Accept="application/x-ndjson")
        self.assertEqual(events[-1]["sweep"], result)
        self.assertEqual([e["done"] for e in events[:-1]], list(range(13)))
        same = self.request(path, dict(clean_prompt="x", corrupt_prompt="x", loop_passes=1))
        self.assertNotEqual(same["target_id"], same["foil_id"])
        self.assertTrue(all(r["recovery"] == 0 for r in same["visits"]))
        custom = self.request(path, dict(pair, chat_mode=True, target_id=1, foil_id=2))
        self.assertEqual((custom["target_id"], custom["foil_id"]), (1, 2))
        for invalid in (
            dict(stride=3),
            dict(chat_mode=1),
            dict(clean_prompt=""),
            dict(loop_passes=0),
            dict(component="kv"),
            dict(foil_id=-1),
            dict(target_id=False),
        ):
            self.request(path, pair | invalid, 400)

    def test_chat_mode_and_dla_endpoint(self):
        prompt = "Hello world"
        template = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_system|><|content_text|>You are a helpful, concise assistant.<|end_message|>"
            "<|message_user|><|content_text|>Hello world<|end_message|><|message_model|><|content_text|>"
        )
        self.assertEqual(atlas.format_inkling2_chat(prompt), template)
        raw = self.request("/api/run", dict(prompt=prompt, tokens=0))["recording"]
        rec = self.request("/api/run", dict(prompt=prompt, tokens=0, chat_mode=True))["recording"]
        self.assertFalse(raw["chat_mode"])
        self.assertTrue(rec["chat_mode"])
        self.assertGreater(rec["count"], raw["count"])
        self.assertEqual(rec["prompt"], prompt)
        self.assertEqual("".join(s["text"] for s in rec["steps"]), template)
        self.assertTrue(self.request("/api/recipe")["chat_mode"])
        data = self.request(
            "/api/neurons/inspect",
            dict(
                visit=23,
                token_idx=0,
                expert_id=0,
                target_id=2,
                foil_id=1,
                sort_by="dla_pos",
                include_experts=True,
            ),
        )
        self.assertEqual(len(data["expert_dla_all"]), 8)
        self.assertEqual(data["target_id"], 2)
        self.assertIn("dla_unit", data["neurons"][0])
        self.request("/api/run", dict(prompt="x", chat_mode="true"), 400)

    def test_workflow(self):
        status = self.request("/api/status")
        self.assertTrue(status["mock"])
        self.assertIn(Q, {x["key"] for x in status["editable_tensors"]})
        self.assertEqual(set(status["presets"]), {"fox", "nhop", "math", "drift"})
        hooks = dict(
            passes={
                "2": dict(
                    msg_bank_mid_weight=0.25,
                    forget_scale=0,
                    gain_scale=0,
                    msg_scale=0.9,
                    msg_channel_scales={"k": 0},
                )
            },
            layers={
                "6": dict(
                    moe_scale=0.8,
                    attn_scale=0.4,
                    pin_experts=[8],
                    ban_experts=[9],
                    sink_bias=1,
                    route_temp=0.8,
                    head_scales={"2": 0},
                    expert_scales={"8": 2},
                )
            },
            visits={"23": dict(steering_coords={"7": 3}), "24": dict(skip=True)},
        )
        body = dict(prompt="The quick brown fox", tokens=0, loop_passes=5, hooks=hooks)
        response = self.request("/api/run", body)
        rec = response["recording"]
        self.assertEqual(rec["format"], "inkling-atlas-v1")
        self.assertEqual(len(rec["steps"]), rec["count"])
        self.assertEqual(len(rec["layer_indices"]), 72)
        self.assertEqual(len(response["metrics"]["visit_divergence"]), 72)
        raw = np.frombuffer(base64.b64decode(rec["values"]), "<f2")
        for t, step in enumerate(rec["steps"], 1):
            self.assertEqual([lens["visit"] for lens in step["pass_lens"]], [5, 17, 29, 41, 53, 65, 71])
            self.assertTrue(step["baseline_choices"])
            self.assertEqual(step["visit_meta"][18]["msg_bank_weights"], [[0.25, 0.75]] * 4)
            self.assertEqual(step["visit_meta"][18]["msg_norms"][1], 0)
            self.assertEqual(step["visit_meta"][18]["msg_gain"], [0] * 4)
            stride = 4968 + 24 * t
            i = step["offset"] + 2304 + 6 * stride + 4608
            self.assertIn(8, raw[i : i + 8])
            self.assertNotIn(9, raw[i : i + 8])
            self.assertAlmostEqual(float(raw[i + 8 : i + 16].sum()), 1.0, places=3)
            i += 144
            attention = raw[i : i + 24 * t].reshape(24, t)
            sinks = raw[i + 24 * t : i + 24 * t + 24]
            np.testing.assert_allclose(attention.sum(axis=1) + sinks, 1, atol=0.001)

        def inspect():
            return self.request("/api/tensor/inspect", dict(key=Q, include_row0=True))

        def edit(op, **kw):
            return self.request("/api/weight/edit", dict(op=op, key=Q, **kw))["edit"]

        orig = inspect()
        self.assertEqual(len(orig["row0"]), 2304)
        first = edit("scale", scale=0.5)
        self.assertAlmostEqual(inspect()["row0"][0], orig["row0"][0] / 2)
        edit("zero_slice", row_start=1, row_end=2, col_start=1, col_end=2)
        edit("set_cells", cells=[[0, 1, 4.0]])
        self.request("/api/weight/revert", dict(edit_id=first["edit_id"]))
        values = inspect()["values"]
        self.assertEqual(values[0][0], orig["row0"][0])
        self.assertEqual(values[1][1], 0.0)
        self.assertEqual(values[0][1], 4.0)
        clamp = edit(
            "leace_clamp",
            layer_ids=[6, 7],
            positive_prompts=["agree", "yes"],
            negative_prompts=["no", "deny"],
        )
        self.assertLess(clamp["max_cov_residual"], 1e-12)
        after = inspect()
        recipe = self.request("/api/recipe")
        self.assertEqual(recipe["hooks"], hooks)
        self.assertEqual(recipe["loop_passes"], 5)
        self.request("/api/weight/revert", dict(all=True))
        self.assertEqual(inspect(), orig)
        self.request("/api/recipe", recipe)
        self.assertEqual(inspect(), after)
        self.request("/api/weight/revert", dict(key=Q))
        self.assertEqual(inspect(), orig)
        stream = self.request("/record", dict(prompt="Hi", tokens=1))
        self.assertEqual(stream[0], dict(done=0, total=2))
        self.assertEqual(stream[-2], dict(done=2, total=2))
        self.assertEqual(len(stream[-1]["recording"]["steps"]), 2)


if __name__ == "__main__":
    unittest.main()
