"""PairDTA command-line interface."""

import argparse
import os
from pathlib import Path
from .assets import ASSETS, BASE, install, verify


def main():
    cli = argparse.ArgumentParser(prog="python -m pairdta")
    sub = cli.add_subparsers(dest="action", required=True)
    for key in ["fetch", "verify"]:
        p = sub.add_parser(key)
        p.add_argument("groups", nargs="+", choices=sorted(ASSETS))
        if key == "fetch":
            p.add_argument(
                "--local", type=Path, help="Directory holding the release ZIP files"
            )
            p.add_argument(
                "--offline-sources",
                type=Path,
                help="Directory with local upstream source archives",
            )
            p.add_argument("--base-url", default=BASE)
    sub.add_parser("intervals", help="Recompute paired bootstrap intervals")
    sub.add_parser("audit", help="Check split and pair invariants")
    for key in ["demo", "evaluate", "train", "refit", "score"]:
        p = sub.add_parser(key)
        p.add_argument("--device", default="cpu")
        if key == "evaluate":
            p.add_argument(
                "group", choices=["classic", "moleculeace", "internal", "pink1"]
            )
            group = p.add_mutually_exclusive_group()
            group.add_argument(
                "--replay",
                action="store_true",
                help="Recompute metrics from original predictions",
            )
            group.add_argument(
                "--controls",
                action="store_true",
                help="Run the control checkpoint refits as well",
            )
        if key in ("train", "refit"):
            p.add_argument("--smoke", action="store_true")
        if key == "train":
            p.add_argument(
                "--variant",
                choices=["pairdta_p", "pairdta_r", "pairdta_r_cliff"],
                default="pairdta_r_cliff",
            )
            p.add_argument("--seed", type=int, default=42)
        if key == "refit":
            p.add_argument("task")
            p.add_argument(
                "--condition",
                choices=["online_matched", "cached_history", "pointwise", "ecfp_rf"],
                default="online_matched",
            )
        if key == "score":
            p.add_argument("features", type=Path)
            p.add_argument(
                "--checkpoint", type=Path, default=Path("examples/pairdta.pt")
            )
            p.add_argument("--output", type=Path, default=Path("runs/scores.parquet"))
    a = cli.parse_args()
    if a.action == "fetch":
        return install(a.groups, a.local, a.offline_sources, a.base_url)
    if a.action == "verify":
        verify(*a.groups)
        print("All selected assets verified")
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    from .evaluate import demo, evaluate_benchmark, evaluate_internal, pink1

    if a.action == "demo":
        return demo(a.device)
    if a.action == "evaluate":
        if a.group == "pink1":
            if a.controls or a.replay:
                cli.error("PINK1 uses the three scoring checkpoints")
            return pink1(a.device)
        if a.group == "internal":
            if a.controls:
                cli.error(
                    "Internal evaluation includes the three training objectives by default"
                )
            return evaluate_internal(a.replay, a.device)
        return evaluate_benchmark(a.group, a.replay, a.controls, a.device)
    if a.action == "train":
        from .train import train_internal

        return train_internal(a.variant, a.seed, a.device, a.smoke)
    if a.action == "refit":
        from .refit import refit

        return refit(a.task, a.condition, a.device, a.smoke)
    if a.action == "intervals":
        from .intervals import run

        return run()
    if a.action == "audit":
        from .data import audit

        return audit()
    if a.action == "score":
        import numpy as np
        import pandas as pd
        from .model import load_model, predict

        model, offset = load_model(a.checkpoint, a.device)
        with np.load(a.features, allow_pickle=False) as x:
            pred = predict(model, x["drug"], x["protein"], offset)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row": np.arange(len(pred)), "score": pred}).to_parquet(
            a.output, index=False
        )
        print("Scored", len(pred), "rows in", a.output)


if __name__ == "__main__":
    main()
