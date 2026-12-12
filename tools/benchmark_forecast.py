"""Time forecast preparation and a first and a repeated forecast for one configuration.

YAML files compose in order. Pin BLAS threads for comparable timings, for example::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/benchmark_forecast.py \\
        configs/minimal.yaml --engine reference --masses 1e7 1e8 1e9

With ``--engine jax`` the first forecast includes compilation and the repeated one
does not. The printed ``engine`` record describes the engine that ran: a scene with a
PointMass or SIS subhalo or perturber runs on the CPU reference engine even when JAX is
requested, and its record then shows ``jax_accelerated: false``.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter


def peak_memory(engine):
    """Process high-water mark and JAX allocator peak, in bytes when reported."""
    try:
        import resource
    except ImportError:
        rss = None
    else:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    device_peak = None
    if engine["kind"] == "jax":
        import jax
        device = next((d for d in jax.devices() if str(d) == engine["device"]), None)
        if device is not None:
            device_peak = (device.memory_stats() or {}).get("peak_bytes_in_use")
    return {"peak_rss_bytes": rss, "jax_allocator_peak_bytes": device_peak}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--engine", choices=("reference", "jax"), default="reference")
    parser.add_argument("--batch-size", type=int, default=16, help="maximum JAX positions per chunk")
    parser.add_argument("--masses", type=float, nargs="+", default=[1.0e8])
    args = parser.parse_args(argv)
    # PyAuto's log handlers bind to stdout at import time. Keep compiler
    # diagnostics (e.g. JAX_LOG_COMPILES=1) out of the machine-readable result.
    with redirect_stdout(sys.stderr):
        record = benchmark(args)
    print(json.dumps(record, indent=2))
    return 0


def benchmark(args):
    from hwoslaps.fisher.api import Execution, forecast, prepare_forecast

    start = perf_counter()
    with prepare_forecast(args.configs, execution=Execution(engine=args.engine, batch_size=args.batch_size)) as prepared:
        seconds = {"prepare": perf_counter() - start}
        start = perf_counter()
        result = forecast(prepared, masses_msun=args.masses)
        seconds["forecast_first"] = perf_counter() - start
        start = perf_counter()
        forecast(prepared, masses_msun=args.masses)
        seconds["forecast_repeat"] = perf_counter() - start
    nodes = len(result.positions_yx) * len(args.masses)
    engine = result.provenance["engine"]
    return {"configs": [str(path) for path in args.configs], "engine": engine, "nodes": nodes,
            "rendering": result.provenance["rendering"], **peak_memory(engine),
            "seconds": seconds, "nodes_per_second_repeat": nodes / seconds["forecast_repeat"]}


if __name__ == "__main__":
    raise SystemExit(main())
