"""Optional local integration test. Run with python3 -m tests.metal in the Inkling MLX environment."""

import json
import unittest

import numpy as np

from scripts.inkling_engine import InklingSurgeryEngine, build_layer_indices


class MetalIntegration(unittest.TestCase):
    def test_cached_checkpoint(self):
        engine = InklingSurgeryEngine()
        raw = engine.run_trace("The quick brown fox", 0)["recording"]
        token = raw["count"] - 1
        expert = int(engine._neuron_trace.ids[23, token, 0])
        info = engine.inspect_neurons(23, token, expert, sort_by="dla_abs", include_experts=True)
        self.assertEqual(len(info["expert_dla_all"]), 8)
        self.assertEqual(info["target_id"], raw["steps"][token]["choices"][0][0])
        self.assertEqual(info["expert_dla_all"][0]["dla"], info["expert_dla"])
        print("Metal DLA", expert, info["expert_dla"], info["neurons"][0])

        clean, corrupt = "The Eiffel Tower is in", "The Colosseum is in"
        ids = engine._encode_prompt(corrupt)
        indices = build_layer_indices(3)
        run = engine._patch_runner(ids, indices, 3)
        original = run()
        run(lambda v, name, x: x * 0 if v == 0 and name == "resid" else x)
        replayed = run()
        # Independent fresh cache and the same prefill / single-token decode boundary.
        import mlx.core as mx

        fresh = engine._new_cache(indices)
        engine._forward(mx.array([ids[:-1]]), cache=fresh)
        logits = engine._forward(mx.array([ids[-1:]]), cache=fresh)
        reference = np.asarray(logits[0, -1].astype(mx.float32))
        for actual in (original, replayed):
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-5)
        print("Metal prefix max error", float(np.max(np.abs(replayed - reference))))

        for component in ("resid", "msg", "mlp", "attn"):
            result = engine.patch_sweep(clean, corrupt, component=component, stride=2)
            rows = result["visits"]
            self.assertEqual(len(rows), 12 if component == "msg" else 24)
            self.assertTrue(all(np.isfinite(r["recovery"]) for r in rows))
            best = max(rows, key=lambda r: r["recovery"])
            print(component, result["target_text"], result["foil_text"], len(rows), json.dumps(best))
        chat = engine.run_trace("Hello", 0, chat_mode=True)["recording"]
        self.assertTrue(chat["chat_mode"])
        self.assertEqual(chat["prompt"], "Hello")
        self.assertGreater(chat["count"], 1)
        print("Metal chat", chat["count"], chat["steps"][-1]["choices"][0])


if __name__ == "__main__":
    unittest.main()
