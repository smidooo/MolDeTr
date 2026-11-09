"""Workloads for the notebooks, run by the PRIVATE venv's interpreter, never by the base kernel.

``scripts/colab_setup.py`` starts this file as a subprocess (``<venv>/bin/python scripts/colab_run.py``)
so that Torch, Gradio and the model code are only ever imported inside the isolated environment. The
module level is stdlib-only on purpose: the base kernel and the tests can import it to read the
argument parser without pulling in any heavy dependency. Heavy imports happen inside the functions.

Nothing here has been executed against a real checkpoint during the release preparation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else "")
    sub = parser.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("predict", help="detect multiplets in a bundled example")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--example", required=True)
    predict.add_argument("--out", required=True)
    demo = sub.add_parser("demo", help="serve the Gradio app in the foreground")
    demo.add_argument("--checkpoint", required=True)
    demo.add_argument("--share", action="store_true", default=False)
    return parser


def _write_new(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as handle:  # never overwrite
        handle.write(text)


def predict(args: argparse.Namespace) -> dict[str, Any]:
    """Run the model on the example and save the table and figure as artifacts."""
    import numpy as np
    import torch

    import moldetr
    from moldetr.inference import build_model, load_checkpoint, run
    from moldetr.postprocess import decode_predictions, load_extrema
    from moldetr.validation import validate_spectrum
    from moldetr.visualization import plot_spectrum

    out = Path(args.out)
    # The setup helper verified this example's SHA256 before this process started.
    data = np.load(args.example, allow_pickle=True)
    amp = validate_spectrum(data["spectrum_padded"], points_per_hz=5.12)
    axis = np.asarray(data["ppm_axis_padded"], dtype=float)
    extrema = load_extrema(os.path.join(os.path.dirname(moldetr.__file__), "assets", "extrema.txt"))
    model = load_checkpoint(build_model(), args.checkpoint)
    left, right = float(axis[0]), float(axis[-1])
    preds = decode_predictions(run(model, amp), extrema, 5.12, ppm_left=left, ppm_right=right)
    fig, rows = plot_spectrum(amp, preds, ppm_left=left, ppm_right=right)
    record = {
        "rows": rows,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "device": str(next(model.parameters()).device),
        "checkpoint": args.checkpoint,
    }
    fig.savefig(out / "prediction.png", dpi=150)
    _write_new(out / "prediction.json", json.dumps(record, indent=2, default=str))
    return record


def demo(args: argparse.Namespace) -> None:
    """Serve the app until stopped. SIGTERM becomes a normal exit so ``finally`` closes the server
    (and with it Gradio's tunnel). ``--share`` is passed only if the caller approved it."""
    import signal

    os.environ["MOLDETR_CHECKPOINT"] = args.checkpoint
    from app import build_ui, launch_app

    def _terminate(_signum: int, _frame: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _terminate)
    blocks = build_ui()
    try:
        launch_app(blocks, share=bool(args.share), prevent_thread_lock=True)
        blocks.block_thread()
    finally:
        blocks.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "predict":
        predict(args)
    else:
        demo(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
