"""CLI entrypoint for training, batch auditing, and scale benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.auditor import BatchAuditor
from src.benchmark import run_benchmark
from src.config import PolicyConfig
from src.tier2.trainer import train_and_save_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-audit",
        description="Yubi AI Voice Agent Safety & Invariant Verification CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train and serialize offline Tier 2 semantic scorer")
    train_p.add_argument("--seed", type=int, default=42)

    audit_p = sub.add_parser("audit", help="Audit a JSONL file of call transcripts")
    audit_p.add_argument("--input", "-i", required=True, help="Input transcripts JSONL path")
    audit_p.add_argument("--output", "-o", default=None, help="Output redacted verdicts JSONL path")
    audit_p.add_argument("--config", "-c", default=None, help="Optional PolicyConfig JSON path")
    audit_p.add_argument("--workers", "-w", type=int, default=None, help="Worker processes")
    audit_p.add_argument("--chunk-size", type=int, default=500)

    bench_p = sub.add_parser("bench", help="Run throughput & out-of-sample detection benchmark")
    bench_p.add_argument("--calls", type=int, default=5000)
    bench_p.add_argument("--workers", type=int, default=None)
    bench_p.add_argument("--chunk-size", type=int, default=500)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        metrics = train_and_save_model(seed=args.seed)
        print(json.dumps({"status": "trained", "metrics": metrics}, indent=2))
        return 0

    if args.command == "audit":
        cfg = PolicyConfig.from_json_file(args.config) if args.config else PolicyConfig()
        auditor = BatchAuditor(config=cfg, workers=args.workers, chunk_size=args.chunk_size)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        summary = auditor.audit_jsonl_file(args.input, args.output)
        print(json.dumps(summary.to_dict(), indent=2))
        return 0

    if args.command == "bench":
        report = run_benchmark(
            n_calls=args.calls,
            workers=args.workers,
            chunk_size=args.chunk_size,
        )
        print(json.dumps(report, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
