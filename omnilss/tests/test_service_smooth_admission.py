"""Service boundaries expose the same structured CG smooth rejection."""
import json
import numpy as np
import pytest

from omnilss.api.grpc import server as grpc_server
from omnilss.api.grpc.generated import fit_pb2


def test_grpc_cg_smooth_error_is_structured():
    service, *_ = grpc_server.create_service()
    response = service.Fit(fit_pb2.FitRequest(
        formula="y ~ s(x)", family="NO",
        data_json=json.dumps({"y":[1.,2.],"x":[0.,1.]}), method="CG"), None)
    assert response.success is False
    error = json.loads(response.error)
    assert error["type"] == "method_capability_error"
    assert error["code"] == "smooth_terms_unsupported_for_method"


def test_grpc_batch_cg_smooth_error_is_structured():
    service, *_ = grpc_server.create_service()
    response = service.BatchFit(fit_pb2.BatchFitRequest(requests=[fit_pb2.FitRequest(
        formula="y ~ x", sigma_formula="~ pb(x)", family="NO",
        data_json=json.dumps({"y":[1.,2.],"x":[0.,1.]}), method="CG")]), None)
    assert response.success is False
    error = json.loads(response.responses[0].error)
    assert error["code"] == "smooth_terms_unsupported_for_method"


def test_http_helper_rejects_cg_smooth_structured():
    """The HTTP tier must reject CG + smooth terms with a structured 400.

    The standalone ``_reject_unsupported_smooth_method`` helper that
    ``omnilss-server/main.py`` used to expose is gone: the Stage-3A
    consolidation moved the guard inside the ``/distributions/select`` handler
    of ``omnilss.api.http.fastapi_server``.  Driving the registered handler is
    therefore the only assertion that still tests the deployed path.
    """
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from omnilss.api.http.fastapi_server import DistributionSelectRequest, create_app

    app = create_app(auth_dependency=lambda: None)
    handler = app._omnilss_handlers["distributions_select"]

    with pytest.raises(HTTPException) as caught:
        handler(
            DistributionSelectRequest(
                formula="y ~ x",
                data={"y": [1.0], "x": [0.0]},
                candidate_families=["NO"],
                sigma_formula="~ s(x)",
                method="CG",
            ),
            None,
        )
    assert caught.value.status_code == 400
    assert caught.value.detail["code"] == "smooth_terms_unsupported_for_method"
    assert caught.value.detail["method"] == "CG"


def test_server_fit_request_instantiates_under_normal_import():
    """The same model must work through a plain import (the deployed path).

    Guards the delegator: ``main.py`` re-exports ``FitRequest`` from
    ``omnilss.api.http.fastapi_server``.  If this fails, the consolidation broke
    the entry point rather than the test harness.
    """
    pytest.importorskip("fastapi")
    import importlib
    import sys
    from pathlib import Path

    server_dir = str(Path(__file__).resolve().parents[2] / "omnilss-server")
    if server_dir not in sys.path:
        sys.path.insert(0, server_dir)
    main_module = importlib.import_module("main")
    instance = main_module.FitRequest(
        formula="y ~ x", family="NO", data={"y": [1.0], "x": [0.0]}, method="RS"
    )
    assert instance.formula == "y ~ x"
    assert instance.family == "NO"
