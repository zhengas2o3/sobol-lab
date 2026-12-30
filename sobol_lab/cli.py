"""Command-line interface for sobol-lab."""

from __future__ import annotations

import argparse
import json
import sys

from .core import sobol_analyze
from .models import get_model

MODEL_CHOICES = ["ishigami", "linear", "g"]


def _bar(value, width=30):
    filled = int(round(max(0.0, min(1.0, value)) * width))
    return "#" * filled + "-" * (width - filled)


def _print_result(model, result, analytic=None):
    print(f"model={model.name}  N={result.n}  evaluations={result.n_evaluations}")
    print(f"output mean={result.mean:.4f}  variance={result.variance:.4f}")
    print()
    header = f"{'param':<8} {'S1':>8} {'ST':>8}"
    if result.s1_ci:
        header += f"  {'S1 95% CI':<19} {'ST 95% CI':<19}"
    if analytic:
        header += f"  {'S1 exact':>8} {'ST exact':>8}"
    print(header)
    for i, name in enumerate(model.names):
        line = f"{name:<8} {result.s1[i]:8.4f} {result.st[i]:8.4f}"
        if result.s1_ci:
            lo, hi = result.s1_ci[i]
            line += f"  [{lo:7.4f}, {hi:7.4f}]"
            lo, hi = result.st_ci[i]
            line += f"  [{lo:7.4f}, {hi:7.4f}]"
        if analytic:
            line += f"  {analytic['s1'][i]:8.4f} {analytic['st'][i]:8.4f}"
        print(line)
    print()
    print("total-effect ranking:")
    for i in result.ranking():
        print(f"  {model.names[i]:<8} {_bar(result.st[i])} {result.st[i]:.4f}")
    if result.s2 is not None:
        print()
        print("second-order indices (S_ij):")
        d = len(model.names)
        pairs = [
            (result.s2[i][j], model.names[i], model.names[j])
            for i in range(d)
            for j in range(i + 1, d)
        ]
        for value, ni, nj in sorted(pairs, reverse=True):
            print(f"  {ni} x {nj:<6} {value:8.4f}")


def _cmd_demo(args):
    model = get_model("ishigami")
    result = sobol_analyze(
        model, model.bounds, n=args.n, seed=args.seed,
        second_order=True, bootstrap=args.bootstrap, sampling=args.sampling,
    )
    print("Sobol sensitivity analysis of the Ishigami function")
    print("f(x) = sin(x1) + 7*sin(x2)^2 + 0.1*x3^4*sin(x1),  x_i ~ U(-pi, pi)")
    print("Note: x3 has no first-order effect; it acts only via x1 x x3.")
    print()
    if args.json:
        print(json.dumps(result.to_dict(model.names), indent=2))
    else:
        _print_result(model, result, analytic=model.analytic())
    return 0


def _cmd_analyze(args):
    model = get_model(args.model)
    result = sobol_analyze(
        model, model.bounds, n=args.n, seed=args.seed,
        second_order=args.second_order, bootstrap=args.bootstrap, sampling=args.sampling,
    )
    if args.json:
        print(json.dumps(result.to_dict(model.names), indent=2))
    else:
        _print_result(model, result, analytic=model.analytic())
    return 0


def _cmd_models(args):
    for name in MODEL_CHOICES:
        model = get_model(name)
        analytic = model.analytic()
        print(f"{model.name}: {len(model.names)} inputs")
        for i, pname in enumerate(model.names):
            print(
                f"  {pname:<8} bounds={model.bounds[i]}  "
                f"S1={analytic['s1'][i]:.4f}  ST={analytic['st'][i]:.4f}"
            )
    return 0


def _cmd_convergence(args):
    model = get_model(args.model)
    analytic = model.analytic()
    try:
        ns = [int(v) for v in args.ns.split(",") if v.strip()]
    except ValueError:
        print(f"error: --ns must be comma-separated integers, got {args.ns!r}",
              file=sys.stderr)
        return 2
    if not ns:
        print("error: --ns must list at least one sample size", file=sys.stderr)
        return 2
    rows = []
    for n in ns:
        result = sobol_analyze(model, model.bounds, n=n, seed=args.seed, sampling=args.sampling)
        err = max(
            max(abs(result.s1[i] - analytic["s1"][i]) for i in range(len(model.names))),
            max(abs(result.st[i] - analytic["st"][i]) for i in range(len(model.names))),
        )
        rows.append({"n": n, "evaluations": result.n_evaluations,
                     "max_abs_error": err})
    if args.json:
        print(json.dumps({"model": model.name, "rows": rows}, indent=2))
    else:
        print(f"convergence vs analytic indices ({model.name}, seed={args.seed})")
        print(f"{'N':>8} {'evaluations':>12} {'max |error|':>12}")
        for row in rows:
            print(f"{row['n']:>8} {row['evaluations']:>12} "
                  f"{row['max_abs_error']:>12.4f}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="sobol-lab",
        description="Variance-based global sensitivity analysis (Sobol indices) "
                    "in pure Python.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="Ishigami demo with exact values for comparison")
    p.add_argument("--n", type=int, default=4096, help="base sample size (default 4096)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap", type=int, default=200,
                   help="bootstrap resamples for CIs (default 200, 0 disables)")
    p.add_argument("--sampling", choices=["halton", "random"], default="halton")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("analyze", help="analyze a benchmark model")
    p.add_argument("--model", choices=MODEL_CHOICES, default="ishigami")
    p.add_argument("--n", type=int, default=4096, help="base sample size (default 4096)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--second-order", action="store_true",
                   help="also estimate second-order indices S_ij")
    p.add_argument("--bootstrap", type=int, default=0,
                   help="bootstrap resamples for CIs (default 0 = off)")
    p.add_argument("--sampling", choices=["halton", "random"], default="halton")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("models", help="list benchmark models and exact indices")
    p.set_defaults(func=_cmd_models)

    p = sub.add_parser("convergence", help="estimation error vs sample size")
    p.add_argument("--model", choices=MODEL_CHOICES, default="ishigami")
    p.add_argument("--ns", default="256,1024,4096,16384",
                   help="comma-separated base sample sizes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sampling", choices=["halton", "random"], default="halton")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_convergence)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
