"""Run the full framework end to end.

    python scripts/run_pipeline.py                 # every stage
    python scripts/run_pipeline.py --steps train evaluate report
    python scripts/run_pipeline.py --no-elbow      # skip the slow elbow search

Stages: prepare -> weather -> cluster -> train -> evaluate -> explain -> report
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import config  # noqa: E402
import importlib  # noqa: E402


def _m(name):
    """Import pipeline modules lazily so early stages run before optional deps exist."""
    return importlib.import_module(f"src.{name}")

STEPS = ["prepare", "weather", "cluster", "train", "evaluate", "explain", "report"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", choices=STEPS + ["all"], default=["all"])
    ap.add_argument("--no-elbow", action="store_true", help="skip the elbow search for k")
    args = ap.parse_args()
    steps = STEPS if "all" in args.steps else args.steps

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("pipeline")
    for name in ("lightgbm", "matplotlib", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)

    t_all = time.time()
    for step in steps:
        t0 = time.time()
        log.info("=== %s ===", step.upper())
        if step == "prepare":
            _m("data").prepare()
        elif step == "weather":
            panel = pd.read_parquet(config.PANEL_PARQUET, columns=["Date"])
            _m("weather").fetch_weather(str(panel["Date"].min().date()), str(panel["Date"].max().date()))
        elif step == "cluster":
            panel = pd.read_parquet(config.PANEL_PARQUET)
            meta = pd.read_parquet(config.BEATS_PARQUET)
            _m("clustering").fit_clusters(panel, meta, run_elbow=not args.no_elbow)
        elif step == "train":
            panel = pd.read_parquet(config.PANEL_PARQUET)
            types = [c for c in panel.columns if c not in ("Beat", "Date", "total")]
            _m("models").train_all(types)
        elif step == "evaluate":
            reg = json.loads(config.REGISTRY_JSON.read_text())
            res = _m("models").evaluate_one_step(reg)
            log.info("\n%s", res[(res["target"] == "total") & (res["cluster"].astype(str) == "all")]
                     [["level", "model", "MAE", "RMSE", "R2"]].to_string(index=False))
            rec = _m("models").evaluate_recursive(reg)
            log.info("\n%s", rec[rec["level"].isin(["beat-day", "beat-week"])]
                     [["level", "model", "MAE", "RMSE", "R2"]].to_string(index=False))
        elif step == "explain":
            reg = json.loads(config.REGISTRY_JSON.read_text())
            _m("explain").global_importance(reg)
        elif step == "report":
            _m("report").build_report()
            log.info("  wrote %s", config.REPORTS_DIR / "RESULTS.md")
        log.info("    (%s took %.0fs)", step, time.time() - t0)
    log.info("Done in %.1f min", (time.time() - t_all) / 60)


if __name__ == "__main__":
    main()
