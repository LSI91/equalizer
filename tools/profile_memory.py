"""Profile memory of the main stored-mode workloads (Community Cloud allows ~1 GB per app).

    python tools/profile_memory.py [--dataset datasets/demo]

Reports process RSS (psutil, if installed) and the Python heap peak (tracemalloc) after
each stage: portfolio load, market data load, analysis, recommendation, overlay backtest
and a small research grid at the cloud cap.
"""

import argparse
import contextlib
import datetime as dt
import io
import os
import sys
import tempfile
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _rss_mb():
    try:
        import psutil
    except ImportError:
        return float("nan")
    return psutil.Process().memory_info().rss / 1e6


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=None, help="dataset folder (default: datasets/demo, built if missing)")
    args = ap.parse_args(argv)
    os.environ["EQUALIZER_DATA_MODE"] = "stored"
    os.environ.setdefault("EQUALIZER_CLOUD", "1")  # apply the cloud run limits
    if args.dataset:
        os.environ["EQUALIZER_DATASET_DIR"] = os.path.abspath(args.dataset)

    from helpers import PortfolioHelpers as ph
    from helpers import equalizer_context as ec
    from helpers import params as P
    from helpers import runtime
    from helpers.put_spread_overlay import batch, engine, market_data as omd
    from helpers.put_spread_overlay.config import StrategyConfig

    rows = []
    tracemalloc.start()

    def stage(name, fn):
        tracemalloc.reset_peak()
        t = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            out = fn()
        rows.append((name, time.perf_counter() - t, tracemalloc.get_traced_memory()[1] / 1e6, _rss_mb()))
        return out

    with runtime.use_workspace(tempfile.mkdtemp(prefix="eq-profile-")):
        ds = stage("dataset validate", runtime.dataset)
        values = P.defaults()
        pos = stage("portfolios", ph.concatenate_portfolio_csvs)
        md = stage("market data", lambda: ec.load_market(pos, values))
        ctx = stage("analyse", lambda: ec.analyse(md, pos, values))
        stage("recommend", lambda: ec.recommend(ctx))
        if ds.path("overlay_db", required=False):
            end = runtime.as_of().date()
            years = min(5.0, runtime.limits()["max_backtest_years"])
            start = end - dt.timedelta(days=int(365.25 * years))
            omd_data = stage("overlay market data", lambda: omd.load_market_data(start, end, "CHF"))
            import pandas as pd

            nav = pd.Series(10_000_000.0, index=omd_data.calendar)
            pf = engine.PortfolioInputs(nav=nav, sizing_basis=nav, description="profile (flat NAV)")
            cfg = StrategyConfig(enabled=True)
            stage("overlay backtest", lambda: engine.run_backtest(cfg, omd_data, pf))
            levels = [0.80, 0.85, 0.90, 0.95][: max(1, min(4, runtime.limits()["max_grid_combinations"]))]
            grid = {"accumulation.long_put_moneyness": levels}
            res = stage(f"research grid ({len(levels)} runs)", lambda: batch.run_grid(cfg, grid, omd_data, pf))
            failed = res[res["status"] != "OK"] if "status" in res else res.iloc[0:0]
            if not failed.empty:
                print(failed.to_string())

    print(f"dataset {ds.manifest['dataset_id']} {ds.manifest['version']} as of {ds.as_of}")
    print(f"{'stage':<28}{'seconds':>9}{'py peak MB':>12}{'RSS MB':>9}")
    for name, sec, peak, rss in rows:
        print(f"{name:<28}{sec:>9.1f}{peak:>12.1f}{rss:>9.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
