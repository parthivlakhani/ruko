"""Command line entry point: `ruko <command>`."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="ruko", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="project folder")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("prepare", help="download the calls and models, then unpack the audio")
    train = commands.add_parser("train", help="fine-tune the turn detector")
    train.add_argument("--epochs", type=int, default=6)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--resume-weight", type=float, default=1.0)
    train.add_argument("--checkpoint", type=Path, default=Path("models/ruko.pt"))
    export = commands.add_parser("export", help="convert a checkpoint to int8 ONNX")
    export.add_argument("--checkpoint", type=Path, default=Path("models/ruko.pt"))
    trace = commands.add_parser("trace", help="run detectors over held-out and eval calls")
    trace.add_argument("detectors", nargs="*")
    trace.add_argument("--workers", type=int)
    commands.add_parser("report", help="tune policies and write results/results.json")
    demo = commands.add_parser("demo", help="compare Ruko with a silence timer in the browser")
    demo.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    root: Path = args.root

    # Heavy dependencies are imported per command so the runtime never needs torch.
    if args.command == "prepare":
        from ruko.data import fetch, prepare

        fetch(root)
        prepare(root)
    elif args.command == "train":
        from ruko.train import train as run

        run(
            root, root / args.checkpoint,
            epochs=args.epochs, seed=args.seed, resume_weight=args.resume_weight,
        )  # fmt: skip
    elif args.command == "export":
        import torch

        from ruko.model import TurnDetector, export_onnx

        model = TurnDetector()
        model.load_state_dict(torch.load(root / args.checkpoint, weights_only=True))
        export_onnx(model, root / "models/ruko.onnx")
    elif args.command == "trace":
        from ruko.evaluate import DETECTORS, record

        for name in args.detectors or DETECTORS:
            for split in ("val", "eval"):
                record(root, name, split, args.workers)
                print(f"traced {name} on {split}", flush=True)
    elif args.command == "report":
        from ruko.evaluate import report, to_markdown

        print(to_markdown(report(root)))
    elif args.command == "demo":
        import uvicorn

        from ruko.demo import create_app

        uvicorn.run(create_app(root), port=args.port)


if __name__ == "__main__":
    main()
