# SPDX-License-Identifier: LicenseRef-OmniLSS-Commercial
"""Multi-shard parallel panel scheduler with retries and degraded fallback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Any, Literal, Sequence


def _dataset_row_count(dataset: dict[str, Any]) -> int:
    for value in dataset.values():
        if hasattr(value, "__len__"):
            return max(1, int(len(value)))
    return 1


def plan_panel_shards(
    group_datasets: dict[str, dict[str, Any]],
    n_shards: int,
) -> list[list[str]]:
    """Distribute groups across ``n_shards`` using balanced LPT bin packing."""
    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    loads = [0 for _ in range(n_shards)]
    ordered = sorted(
        group_datasets.items(),
        key=lambda item: (-_dataset_row_count(item[1]), str(item[0])),
    )
    for group_id, ds in ordered:
        target_shard = min(range(n_shards), key=lambda idx: (loads[idx], idx))
        shards[target_shard].append(str(group_id))
        loads[target_shard] += _dataset_row_count(ds)
    return shards


@dataclass(frozen=True)
class PanelGroupResult:
    """Outcome record for one group fitted inside a sharded panel run."""

    group_id: str
    status: Literal["succeeded", "degraded", "failed"]
    family: str
    requested_family: str
    shard_id: int
    attempts: int
    latency_ms: float
    model_id: str | None = None
    deviance: float | None = None
    iterations: int | None = None
    converged: bool = False
    error: str | None = None


@dataclass(frozen=True)
class PanelScheduleReport:
    """Aggregate report for a distributed sharded panel fit."""

    results: dict[str, PanelGroupResult]
    total_groups: int
    succeeded: int
    degraded: int
    failed: int
    failure_rate: float
    elapsed_seconds: float
    groups_per_second: float
    shard_counts: tuple[int, ...]


class PanelShardScheduler:
    """Parallel sharded panel fit orchestrator over Core gRPC clients or workers."""

    def __init__(
        self,
        workers: Sequence[Any],
        *,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.05,
        fallback_families: tuple[str, ...] = ("NO",),
        max_workers: int | None = None,
    ) -> None:
        if not workers:
            raise ValueError("PanelShardScheduler requires at least one worker")
        self._workers = list(workers)
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff = max(0.0, float(retry_backoff_seconds))
        self._fallback_families = tuple(str(f) for f in fallback_families if str(f).strip())
        pool_limit = len(self._workers) if max_workers is None else max(1, int(max_workers))
        self._max_workers = min(len(self._workers), pool_limit)

    def _invoke_worker(
        self,
        worker: Any,
        group_id: str,
        dataset: dict[str, Any],
        *,
        formula: str,
        family: str,
        sigma_formula: str,
        nu_formula: str,
        tau_formula: str,
        method: str,
        max_iter: int,
    ) -> dict[str, Any]:
        if hasattr(worker, "fit") and callable(worker.fit):
            return dict(
                worker.fit(
                    formula=formula,
                    family=family,
                    data=dataset,
                    sigma_formula=sigma_formula,
                    nu_formula=nu_formula,
                    tau_formula=tau_formula,
                    method=method,
                    max_iter=max_iter,
                )
            )
        if callable(worker):
            return dict(
                worker(
                    group_id,
                    {
                        "formula": formula,
                        "family": family,
                        "data": dataset,
                        "sigma_formula": sigma_formula,
                        "nu_formula": nu_formula,
                        "tau_formula": tau_formula,
                        "method": method,
                        "max_iter": max_iter,
                    },
                )
            )
        raise TypeError(f"Unsupported worker type: {type(worker).__name__}")

    def _fit_one_group(
        self,
        *,
        shard_id: int,
        worker: Any,
        group_id: str,
        dataset: dict[str, Any],
        formula: str,
        family: str,
        sigma_formula: str,
        nu_formula: str,
        tau_formula: str,
        method: str,
        max_iter: int,
    ) -> PanelGroupResult:
        t0 = time.perf_counter()
        attempts = 0
        last_error: str | None = None

        for retry_idx in range(self._max_retries + 1):
            attempts += 1
            try:
                out = self._invoke_worker(
                    worker,
                    group_id,
                    dataset,
                    formula=formula,
                    family=family,
                    sigma_formula=sigma_formula,
                    nu_formula=nu_formula,
                    tau_formula=tau_formula,
                    method=method,
                    max_iter=max_iter,
                )
                if out.get("success", True):
                    return PanelGroupResult(
                        group_id=group_id,
                        status="succeeded",
                        family=family,
                        requested_family=family,
                        shard_id=shard_id,
                        attempts=attempts,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        model_id=out.get("model_id"),
                        deviance=float(out["deviance"]) if "deviance" in out else None,
                        iterations=int(out["iterations"]) if "iterations" in out else None,
                        converged=bool(out.get("converged", True)),
                        error=None,
                    )
                last_error = str(out.get("error") or "fit returned success=False")
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            if retry_idx < self._max_retries and self._retry_backoff > 0.0:
                time.sleep(self._retry_backoff * (2**retry_idx))

        for fb_family in self._fallback_families:
            if fb_family == family:
                continue
            attempts += 1
            try:
                out = self._invoke_worker(
                    worker,
                    group_id,
                    dataset,
                    formula=formula,
                    family=fb_family,
                    sigma_formula=sigma_formula,
                    nu_formula="",
                    tau_formula="",
                    method=method,
                    max_iter=max_iter,
                )
                if out.get("success", True):
                    return PanelGroupResult(
                        group_id=group_id,
                        status="degraded",
                        family=fb_family,
                        requested_family=family,
                        shard_id=shard_id,
                        attempts=attempts,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        model_id=out.get("model_id"),
                        deviance=float(out["deviance"]) if "deviance" in out else None,
                        iterations=int(out["iterations"]) if "iterations" in out else None,
                        converged=bool(out.get("converged", True)),
                        error=last_error,
                    )
                last_error = str(out.get("error") or "fallback fit returned success=False")
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

        return PanelGroupResult(
            group_id=group_id,
            status="failed",
            family=family,
            requested_family=family,
            shard_id=shard_id,
            attempts=attempts,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            converged=False,
            error=last_error or "panel group fit failed",
        )

    def fit_panel(
        self,
        group_datasets: dict[str, dict[str, Any]],
        *,
        formula: str,
        family: str,
        sigma_formula: str = "~ 1",
        nu_formula: str = "",
        tau_formula: str = "",
        method: str = "RS",
        max_iter: int = 20,
    ) -> PanelScheduleReport:
        """Fit all groups in parallel across worker shards with retries and fallbacks."""
        t0 = time.perf_counter()
        shards = plan_panel_shards(group_datasets, len(self._workers))
        results: dict[str, PanelGroupResult] = {}

        def _run_shard(shard_id: int, group_ids: list[str]) -> list[PanelGroupResult]:
            worker = self._workers[shard_id]
            return [
                self._fit_one_group(
                    shard_id=shard_id,
                    worker=worker,
                    group_id=gid,
                    dataset=group_datasets[gid],
                    formula=formula,
                    family=family,
                    sigma_formula=sigma_formula,
                    nu_formula=nu_formula,
                    tau_formula=tau_formula,
                    method=method,
                    max_iter=max_iter,
                )
                for gid in group_ids
            ]

        with ThreadPoolExecutor(
            max_workers=self._max_workers, thread_name_prefix="omnilss-pro-shard"
        ) as pool:
            futures = [
                pool.submit(_run_shard, shard_id, group_ids)
                for shard_id, group_ids in enumerate(shards)
                if group_ids
            ]
            for fut in futures:
                for res in fut.result():
                    results[res.group_id] = res

        elapsed = max(time.perf_counter() - t0, 1e-9)
        total = len(group_datasets)
        succeeded = sum(1 for r in results.values() if r.status == "succeeded")
        degraded = sum(1 for r in results.values() if r.status == "degraded")
        failed = sum(1 for r in results.values() if r.status == "failed")
        return PanelScheduleReport(
            results=results,
            total_groups=total,
            succeeded=succeeded,
            degraded=degraded,
            failed=failed,
            failure_rate=float(failed / total) if total else 0.0,
            elapsed_seconds=float(elapsed),
            groups_per_second=float(total / elapsed) if total else 0.0,
            shard_counts=tuple(len(s) for s in shards),
        )


__all__ = [
    "PanelGroupResult",
    "PanelScheduleReport",
    "PanelShardScheduler",
    "plan_panel_shards",
]
