"""Usage (from this folder):  python run.py inspect|prepare|fit|audit [--config config.yaml] [--levels] [--sensitivity] [--rows dev+test] [--by age]"""
import argparse

from riskslim_hpv import pipeline


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["inspect", "prepare", "fit", "audit"])
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--levels", action="store_true",
                   help="inspect: also list per-answer counts (n<10 hidden; codes and codebook labels only)")
    p.add_argument("--sensitivity", action="store_true",
                   help="fit: use the alternative outcome (sensitivity_unvaccinated_values counted as "
                        "unvaccinated); writes to outputs/sensitivity_notsure/")
    p.add_argument("--rows", choices=["test", "dev+test"], default="test",
                   help="audit: score the test rows only (default, out-of-sample) or the development rows too "
                        "(more people per group, but the card was fit on them); written to separate files")
    p.add_argument("--by", choices=["age"],
                   help="audit: group by age (config audit_age) instead of audit_question; written to fairness_age* files")
    args = p.parse_args(argv)
    cfg = pipeline.load_config(args.config)
    if args.command == "inspect":
        pipeline.inspect(cfg, levels=args.levels)
    elif args.command == "fit":
        pipeline.fit(cfg, sensitivity=args.sensitivity)
    elif args.command == "audit":
        pipeline.audit(cfg, rows=args.rows, by=args.by)
    else:
        pipeline.prepare(cfg)


if __name__ == "__main__":
    main()
