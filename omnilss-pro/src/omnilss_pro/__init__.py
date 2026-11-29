"""OmniLSS Pro enterprise extensions built strictly on Core IPC contracts.

This package intentionally does not import or depend on GPL ``omnilss`` core
internals. It communicates with OmniLSS Core strictly through gRPC.
"""

from .client import OmniLSSCoreClient
from .compliance_audit import (
    compute_factor_sensitivity,
    compute_psi,
    compute_variance_attribution,
    create_lineage_manifest,
    evaluate_calibration_and_drift,
    ks_two_sample_stat,
    kupiec_pof_test,
    verify_lineage_manifest,
)
from .panel_scheduler import (
    PanelGroupResult,
    PanelScheduleReport,
    PanelShardScheduler,
    plan_panel_shards,
)

__all__ = [
    "OmniLSSCoreClient",
    "PanelGroupResult",
    "PanelScheduleReport",
    "PanelShardScheduler",
    "compute_factor_sensitivity",
    "compute_psi",
    "compute_variance_attribution",
    "create_lineage_manifest",
    "evaluate_calibration_and_drift",
    "ks_two_sample_stat",
    "kupiec_pof_test",
    "plan_panel_shards",
    "verify_lineage_manifest",
]
