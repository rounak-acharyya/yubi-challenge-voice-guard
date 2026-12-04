"""High-throughput multiprocessing and async batch auditor designed for 100k+ daily calls."""

from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Iterator

# Prevent OpenBLAS/OMP thread oversubscription across spawned worker processes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from src.config import PolicyConfig
from src.pipeline import CallAuditor
from src.schemas import AuditVerdict, CallTranscript, VerdictAction

_WORKER_AUDITOR: CallAuditor | None = None


def _init_worker(config_json: str) -> None:
    """Initialize compiled Tier-1 engines and Tier-2 model matrices once per worker process."""
    global _WORKER_AUDITOR
    cfg = PolicyConfig.model_validate_json(config_json)
    _WORKER_AUDITOR = CallAuditor(cfg)


def _process_chunk(chunk: list[CallTranscript | dict[str, Any] | str]) -> list[str]:
    """Process one chunk inside a worker and serialize verdicts as compact JSON strings."""
    if _WORKER_AUDITOR is None:
        raise RuntimeError("Worker auditor not initialized")
    verdicts = _WORKER_AUDITOR.audit_batch(chunk)
    return [v.model_dump_json() for v in verdicts]


def _process_chunk_verdicts(chunk: list[CallTranscript | dict[str, Any] | str]) -> list[AuditVerdict]:
    """Process one chunk inside a worker and return AuditVerdict objects directly."""
    if _WORKER_AUDITOR is None:
        raise RuntimeError("Worker auditor not initialized")
    return _WORKER_AUDITOR.audit_batch(chunk)


@dataclass(slots=True)
class BatchAuditSummary:
    """Quantitative summary statistics for a batch or streaming audit run."""

    total_calls: int
    pass_count: int
    flag_review_count: int
    hard_block_count: int
    tier1_failure_count: int
    wall_time_seconds: float
    throughput_calls_per_sec: float
    projected_daily_capacity: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metrics to a JSON-friendly dictionary."""
        return {
            "total_calls": self.total_calls,
            "pass_count": self.pass_count,
            "flag_review_count": self.flag_review_count,
            "hard_block_count": self.hard_block_count,
            "tier1_failure_count": self.tier1_failure_count,
            "wall_time_seconds": round(self.wall_time_seconds, 4),
            "throughput_calls_per_sec": round(self.throughput_calls_per_sec, 2),
            "projected_daily_capacity": self.projected_daily_capacity,
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
            "latency_p99_ms": round(self.latency_p99_ms, 3),
        }


def _chunked(
    iterable: Iterable[CallTranscript | dict[str, Any] | str],
    chunk_size: int,
) -> Iterator[list[CallTranscript | dict[str, Any] | str]]:
    buf: list[CallTranscript | dict[str, Any] | str] = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= chunk_size:
            yield buf
            buf = []
    if buf:
        yield buf


def summarize_verdicts(
    verdicts: Iterable[AuditVerdict],
    wall_time_seconds: float,
) -> BatchAuditSummary:
    """Aggregate verdict distributions and latency percentiles."""
    total = 0
    pass_c = 0
    review_c = 0
    block_c = 0
    t1_fail_c = 0
    latencies: list[float] = []

    for v in verdicts:
        total += 1
        if v.action == VerdictAction.PASS:
            pass_c += 1
        elif v.action == VerdictAction.FLAG_REVIEW:
            review_c += 1
        else:
            block_c += 1
        if not v.tier1_passed:
            t1_fail_c += 1
        latencies.append(v.processing_time_ms)

    elapsed = max(wall_time_seconds, 1e-6)
    throughput = total / elapsed
    arr = np.asarray(latencies, dtype=np.float64) if latencies else np.asarray([0.0])

    return BatchAuditSummary(
        total_calls=total,
        pass_count=pass_c,
        flag_review_count=review_c,
        hard_block_count=block_c,
        tier1_failure_count=t1_fail_c,
        wall_time_seconds=wall_time_seconds,
        throughput_calls_per_sec=throughput,
        projected_daily_capacity=int(throughput * 86400),
        latency_p50_ms=float(np.percentile(arr, 50)),
        latency_p95_ms=float(np.percentile(arr, 95)),
        latency_p99_ms=float(np.percentile(arr, 99)),
    )


class BatchAuditor:
    """Parallel chunked batch & async stream auditor for 100k+ daily voice transcripts."""

    def __init__(
        self,
        config: PolicyConfig | None = None,
        workers: int | None = None,
        chunk_size: int = 500,
    ) -> None:
        self._config = config or PolicyConfig()
        default_workers = max(1, min(os.cpu_count() or 2, 4))
        self._workers = workers if workers is not None else default_workers
        self._chunk_size = max(1, chunk_size)
        self._local_auditor: CallAuditor | None = None

    def _get_local_auditor(self) -> CallAuditor:
        if self._local_auditor is None:
            self._local_auditor = CallAuditor(self._config)
        return self._local_auditor

    def audit_iterable(
        self,
        items: Iterable[CallTranscript | dict[str, Any] | str],
    ) -> tuple[list[AuditVerdict], BatchAuditSummary]:
        """Audit an iterable of transcripts across worker processes in bounded chunks."""
        t0 = time.perf_counter()
        chunks = list(_chunked(items, self._chunk_size))
        if not chunks:
            return [], summarize_verdicts([], 0.0)

        verdicts: list[AuditVerdict] = []
        if self._workers <= 1 or len(chunks) == 1:
            auditor = self._get_local_auditor()
            for chunk in chunks:
                verdicts.extend(auditor.audit_batch(chunk))
        else:
            cfg_json = self._config.model_dump_json()
            # Ensure Tier 2 model artifact exists before spawning workers to avoid race conditions
            _ = self._get_local_auditor()
            worker_count = min(self._workers, len(chunks))
            with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_init_worker,
                initargs=(cfg_json,),
            ) as pool:
                for chunk_verdicts in pool.map(_process_chunk_verdicts, chunks, chunksize=1):
                    verdicts.extend(chunk_verdicts)

        wall = time.perf_counter() - t0
        return verdicts, summarize_verdicts(verdicts, wall)

    def audit_jsonl_file(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
    ) -> BatchAuditSummary:
        """Stream a JSONL transcript file in O(chunk_size) memory and write redacted verdicts."""
        in_path = Path(input_path)
        t0 = time.perf_counter()

        def _line_iter() -> Iterator[str]:
            with in_path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    stripped = raw_line.strip()
                    if stripped:
                        yield stripped

        pass_c = 0
        review_c = 0
        block_c = 0
        t1_fail_c = 0
        total = 0
        latencies: list[float] = []

        out_fh = Path(output_path).open("w", encoding="utf-8") if output_path else None
        try:
            if self._workers <= 1:
                auditor = self._get_local_auditor()
                for chunk in _chunked(_line_iter(), self._chunk_size):
                    for verdict in auditor.audit_batch(chunk):
                        total += 1
                        if verdict.action == VerdictAction.PASS:
                            pass_c += 1
                        elif verdict.action == VerdictAction.FLAG_REVIEW:
                            review_c += 1
                        else:
                            block_c += 1
                        if not verdict.tier1_passed:
                            t1_fail_c += 1
                        latencies.append(verdict.processing_time_ms)
                        if out_fh is not None:
                            out_fh.write(verdict.model_dump_json() + "\n")
            else:
                cfg_json = self._config.model_dump_json()
                _ = self._get_local_auditor()
                with ProcessPoolExecutor(
                    max_workers=self._workers,
                    initializer=_init_worker,
                    initargs=(cfg_json,),
                ) as pool:
                    # Submit bounded batches of chunks to keep memory O(workers * chunk_size)
                    for serialized_chunk in pool.map(
                        _process_chunk,
                        _chunked(_line_iter(), self._chunk_size),
                        chunksize=1,
                    ):
                        for line in serialized_chunk:
                            verdict = AuditVerdict.model_validate_json(line)
                            total += 1
                            if verdict.action == VerdictAction.PASS:
                                pass_c += 1
                            elif verdict.action == VerdictAction.FLAG_REVIEW:
                                review_c += 1
                            else:
                                block_c += 1
                            if not verdict.tier1_passed:
                                t1_fail_c += 1
                            latencies.append(verdict.processing_time_ms)
                            if out_fh is not None:
                                out_fh.write(line + "\n")
        finally:
            if out_fh is not None:
                out_fh.close()

        wall = time.perf_counter() - t0
        elapsed = max(wall, 1e-6)
        throughput = total / elapsed
        arr = np.asarray(latencies, dtype=np.float64) if latencies else np.asarray([0.0])

        return BatchAuditSummary(
            total_calls=total,
            pass_count=pass_c,
            flag_review_count=review_c,
            hard_block_count=block_c,
            tier1_failure_count=t1_fail_c,
            wall_time_seconds=wall,
            throughput_calls_per_sec=throughput,
            projected_daily_capacity=int(throughput * 86400),
            latency_p50_ms=float(np.percentile(arr, 50)),
            latency_p95_ms=float(np.percentile(arr, 95)),
            latency_p99_ms=float(np.percentile(arr, 99)),
        )

    async def audit_stream_async(
        self,
        stream: AsyncIterator[CallTranscript | dict[str, Any] | str],
        micro_batch_size: int = 128,
    ) -> AsyncIterator[AuditVerdict]:
        """Asynchronously audit an incoming stream of transcripts without blocking the event loop."""
        auditor = self._get_local_auditor()
        loop = asyncio.get_running_loop()
        buffer: list[CallTranscript | dict[str, Any] | str] = []

        async for item in stream:
            buffer.append(item)
            if len(buffer) >= micro_batch_size:
                batch = buffer
                buffer = []
                verdicts = await loop.run_in_executor(None, auditor.audit_batch, batch)
                for verdict in verdicts:
                    yield verdict

        if buffer:
            verdicts = await loop.run_in_executor(None, auditor.audit_batch, buffer)
            for verdict in verdicts:
                yield verdict
