"""Domain errors and the one error envelope every response uses.

Every error body is `{"detail": {"code": ..., "message": ..., **extra}}`,
whether it comes from a route, validation, routing or the security middleware.
An `AppError` carries its own status. The agent's errors (`AgentError`) carry
only a code; `AGENT_STATUS` maps each code to its status (agent design §10.1),
and their `detail` fields sit beside `code` and `message`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from prismtex.agent.errors import AgentError

log = logging.getLogger("prismtex")

# The HTTP status of each agent error code (agent design §10.1).
AGENT_STATUS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "project_not_found": 404,
        "thread_not_found": 404,
        "turn_not_found": 404,
        "proposal_not_found": 404,
        "busy": 409,
        "project_busy": 409,
        "editor_out_of_date": 409,
        "proposal_closed": 410,
        "invalid_request": 422,
        "unknown_model": 422,
        "profile_unfit": 422,
        "model_unavailable": 503,
        "budget_exhausted": 503,
    }
)
# An agent code missing from AGENT_STATUS is a bug; the client still gets the envelope.
_UNMAPPED_AGENT_STATUS: Final = 400


class AppError(Exception):
    """A failure the client can act on; carries an HTTP status and a stable code."""

    status: int = 400
    code: str = "bad_request"

    def __init__(self, message: str, **extra: object) -> None:
        super().__init__(message)
        self.message = message
        self.extra: dict[str, object] = extra

    def to_body(self) -> dict[str, Any]:
        return envelope(self.code, self.message, **self.extra)


class ProjectNotFound(AppError):
    status = 404
    code = "project_not_found"

    def __init__(self, project_id: str) -> None:
        super().__init__("This project does not exist.", project_id=project_id)


class FileNotFound(AppError):
    status = 404
    code = "file_not_found"

    def __init__(self, path: str) -> None:
        super().__init__(f"There is no file at '{path}'.", path=path)


class PathPolicyError(AppError):
    status = 400
    code = "path_denied"

    def __init__(self, path: str, reason: str, message: str) -> None:
        super().__init__(message, path=path, reason=reason)
        self.reason = reason


class PathDenied(PathPolicyError):
    """A path the agent may not read or write (agent design §12).

    `code` is "path_denied" for a path outside the policy and "write_denied"
    for a path the agent may read but never write (a script, an image).
    """

    def __init__(
        self,
        path: str,
        reason: str,
        message: str,
        *,
        code: Literal["path_denied", "write_denied"] = "path_denied",
    ) -> None:
        super().__init__(path, reason, message)
        self.code = code
        self.path = path


class VersionConflict(AppError):
    status = 409
    code = "version_conflict"

    def __init__(self, path: str, current_version: str | None) -> None:
        message = (
            f"'{path}' changed on disk since it was read."
            if current_version is not None
            else f"'{path}' no longer exists on disk."
        )
        super().__init__(message, path=path, current_version=current_version)
        self.current_version = current_version


class FileExists(AppError):
    status = 409
    code = "file_exists"

    def __init__(self, path: str) -> None:
        super().__init__(f"Something already exists at '{path}'.", path=path)


class NotText(AppError):
    status = 415
    code = "not_text"

    def __init__(self, path: str) -> None:
        super().__init__(f"'{path}' is not a UTF-8 text file.", path=path)


class InvalidRequest(AppError):
    status = 422
    code = "invalid_request"

    def __init__(self, message: str, *, field: str) -> None:
        super().__init__(message, field=field)


class RootFileMissing(AppError):
    status = 422
    code = "root_file_missing"

    def __init__(self) -> None:
        super().__init__(
            "This project has no root file. Choose one in Project Info.", field="root_file"
        )


class RootFileInvalid(AppError):
    status = 422
    code = "root_file_invalid"

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message, field="root_file", reason=reason)
        self.reason = reason


class ImportRejected(AppError):
    status = 400
    code = "import_rejected"

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message, reason=reason)
        self.reason = reason


class PayloadTooLarge(AppError):
    status = 413
    code = "payload_too_large"

    def __init__(self, limit_mb: float) -> None:
        shown = int(limit_mb) if float(limit_mb).is_integer() else limit_mb
        super().__init__(f"This is larger than the {shown} MB limit.", limit_mb=shown)


class FileBusy(AppError):
    status = 409
    code = "file_busy"

    def __init__(self, path: str) -> None:
        super().__init__(
            f"'{path}' is in use, probably by a compile; try again in a moment.", path=path
        )


class ProjectBusy(AppError):
    status = 409
    code = "project_busy"

    def __init__(self, project_id: str) -> None:
        super().__init__(
            "This project is compiling right now; try again once the compile finishes.",
            project_id=project_id,
        )


class UnsafeProjectFile(AppError):
    status = 409
    code = "unsafe_project_file"

    def __init__(self, path: str, message: str | None = None) -> None:
        super().__init__(message or f"'{path}' cannot be used safely on this system.", path=path)


class LogNotFound(AppError):
    status = 404
    code = "log_not_found"

    def __init__(self, log_id: str) -> None:
        super().__init__("This compile log does not exist.", log_id=log_id)


class CheckpointNotFound(AppError):
    status = 404
    code = "checkpoint_not_found"

    def __init__(self, checkpoint_id: str) -> None:
        super().__init__("This checkpoint does not exist.", checkpoint_id=checkpoint_id)


class PdfNotFound(AppError):
    status = 404
    code = "pdf_not_found"

    def __init__(self) -> None:
        super().__init__("There is no compiled PDF yet. Compile the project first.")


def envelope(code: str, message: str, **extra: object) -> dict[str, Any]:
    return {"detail": {"code": code, "message": message, **extra}}


def error_response(
    status: int,
    code: str,
    message: str,
    *,
    headers: Mapping[str, str] | None = None,
    **extra: object,
) -> JSONResponse:
    return JSONResponse(envelope(code, message, **extra), status_code=status, headers=headers)


_LOCATION_ROOTS = frozenset({"body", "query", "path", "header", "cookie"})


def _validation_field(loc: tuple[int | str, ...]) -> str:
    parts = list(loc)
    if len(parts) > 1 and parts[0] in _LOCATION_ROOTS:
        parts = parts[1:]
    return ".".join(str(part) for part in parts)


async def _app_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppError)
    return JSONResponse(exc.to_body(), status_code=exc.status)


def agent_error_status(code: str) -> int:
    """The HTTP status of an agent error code."""
    status = AGENT_STATUS.get(code)
    if status is None:
        log.warning(
            "Agent error code %r has no HTTP status; answering %d", code, _UNMAPPED_AGENT_STATUS
        )
        return _UNMAPPED_AGENT_STATUS
    return status


def agent_error_response(exc: AgentError) -> JSONResponse:
    """The envelope of an agent error: its `detail` fields beside `code` and `message`."""
    extra = {key: value for key, value in exc.detail.items() if key not in ("code", "message")}
    body = envelope(exc.code, exc.message, **extra)
    return JSONResponse(body, status_code=agent_error_status(exc.code))


async def _agent_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AgentError)
    return agent_error_response(exc)


async def _validation_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = exc.errors()
    if not errors:
        return error_response(422, "invalid_request", "The request is not valid.", field="")
    first = errors[0]
    field = _validation_field(tuple(first.get("loc", ())))
    message = str(first.get("msg", "Invalid value"))
    shown = f"{field}: {message}" if field else message
    return error_response(422, "invalid_request", shown, field=field)


async def _http_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    headers = dict(exc.headers) if exc.headers else None
    if exc.status_code == 404:
        return error_response(
            404, "not_found", "There is nothing at this address.", headers=headers
        )
    if exc.status_code == 405:
        return error_response(
            405, "method_not_allowed", "This method is not allowed here.", headers=headers
        )
    message = exc.detail if isinstance(exc.detail, str) else "The request failed."
    return error_response(exc.status_code, "http_error", message, headers=headers)


async def _internal_error(request: Request, exc: Exception) -> JSONResponse:
    # The details stay in the server log; the client gets a plain message.
    log.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(500, "internal_error", "Something went wrong on the server.")


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _app_error)
    app.add_exception_handler(AgentError, _agent_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _internal_error)
