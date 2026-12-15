"""Record Inkling Atlas examples locally or write one portable .inkling.json."""

import argparse
import base64
import json
from pathlib import Path

if __package__:
    from . import inkling_engine as atlas
else:
    import inkling_engine as atlas


def write_recording(engine, prompt, tokens, loops, *, prefix=None, portable=None):
    rec = engine.run_trace(prompt, tokens, loops, compare_baseline=False)["recording"]

    def write(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False))

    if portable:
        write(portable)
    if prefix:
        blob = base64.b64decode(rec.pop("values"))
        write(prefix.with_suffix(".json"))
        prefix.with_suffix(".bin").write_bytes(blob)
    print(prompt + "".join(step["text"] for step in rec["steps"][rec["count"] :]), flush=True)


def write_neuron_preview(engine, out_dir):
    """Save the guided fox example's top 24 contributions for its eight active experts."""
    trace = engine._neuron_trace
    visit = 23
    # The example opens at the last prompt token, before any generated continuation.
    rec = json.loads((out_dir / "fox.json").read_text())
    token = rec["count"] - 1
    rows = {}
    for expert in trace.ids[visit, token].tolist():
        ranking = engine.inspect_neurons(visit, token, expert, sort_by="contrib")
        rows[expert] = [
            [r["index"], *(round(r[key], 6) for key in ("hidden", "down_norm", "contrib"))]
            for r in ranking["neurons"]
        ]
    (out_dir / "fox-neurons.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Local checkpoint directory or Hugging Face repo")
    parser.add_argument("--out-dir", type=Path, default=atlas.ROOT / "data")
    parser.add_argument("--all", action="store_true", help="Export inventory and all bundled examples")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--prompt")
    parser.add_argument("--tokens", type=int, default=6, choices=range(17))
    parser.add_argument("--loop-passes", type=int, default=3, choices=range(1, 10))
    parser.add_argument("--output", type=Path, help="Prefix for a JSON/binary pair")
    parser.add_argument("--portable", type=Path, help="Destination .inkling.json file")
    args = parser.parse_args()
    if not (args.all or args.inventory or args.prompt):
        parser.error("Specify --all, --inventory or --prompt")
    if (args.portable or args.output) and not args.prompt:
        parser.error("--portable and --output require --prompt")
    atlas.auto_reexec_into_inkling_venv()
    engine = atlas.InklingSurgeryEngine(args.model)
    if args.all or args.inventory:
        engine.export_inventory_and_crops(args.out_dir)
    if args.all:
        examples = json.loads((atlas.ROOT / "scripts/examples.json").read_text())
        for name, (prompt, tokens) in examples.items():
            write_recording(engine, prompt, tokens, args.loop_passes, prefix=args.out_dir / name)
            if name == "fox":
                write_neuron_preview(engine, args.out_dir)
    if args.prompt:
        portable = args.portable or (None if args.output else Path("recording.inkling.json"))
        write_recording(
            engine, args.prompt, args.tokens, args.loop_passes, prefix=args.output, portable=portable
        )


if __name__ == "__main__":
    main()
