"""Result helpers the v7 runtime uses — port of ``src/core/response.ts`` (``throwIfErrorResult``,
``toCompletedStatus``, ``isDraftTask``)."""

from __future__ import annotations

from typing import Any, TypedDict

from .errors import ApiError, code_for_status
from .js import is_number, js_string, nullish, truthy
from .workflow import CreditUsage, WorkflowJobHandle, WorkflowStatusResult


class DraftTask(TypedDict):
    """A draft reference, as the worker issues it: pass it back unchanged as ``params.draftTask`` to the same model
    to render the final video. Seedance 2.5 (final at 1080p or 4K, valid 7 days) and Kling 4.5 Preview (final at
    1080p, valid 14 days)."""

    id: str


SeedanceDraftTask = DraftTask
"""Deprecated: use :class:`DraftTask`, the same reference, now for every model with Draft mode."""


class GenerateResultItemMetadata(TypedDict, total=False):
    exploreImageId: str
    generatedVoiceId: str
    lastFrameUrl: str
    draftTask: DraftTask


def throw_if_error_result(result: object, model_name: str) -> None:
    """Raise :class:`ApiError` when a result object is an error payload (a 200 carrying a failure)."""
    if not isinstance(result, dict):
        return
    status = nullish(result.get("status"), result.get("statusCode"))
    message = nullish(result.get("message"), result.get("error"), result.get("reason"))
    is_error = (is_number(status) and status >= 400) or status in ("error", "FAILED")
    if not is_error:
        return
    numeric = is_number(status)
    code_text = f" ({js_string(status)})" if numeric else ""
    detail = js_string(message) if truthy(message) else "unknown error"
    http_status = int(status) if numeric else 502
    reason = result.get("reason")
    raise ApiError(
        f"{model_name} failed{code_text}: {detail}",
        status=http_status,
        code=reason if isinstance(reason, str) and reason else code_for_status(http_status),
    )


def to_completed_status(
    handle: WorkflowJobHandle, result: Any, raw: Any, usage: CreditUsage | None = None
) -> WorkflowStatusResult:
    return WorkflowStatusResult(handle=handle, status="COMPLETED", result=result, raw=raw, usage=usage)


def is_draft_task(value: object) -> bool:
    return isinstance(value, dict) and isinstance(value.get("id"), str)
