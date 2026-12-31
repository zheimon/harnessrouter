"""The task tools of the public MCP endpoint (#916): start a task, read where it stands, and cancel it.

Each tool runs its REST route's own function, handed in by app.py, so a caller is refused here exactly where REST refuses
them. A response also carries the task's output, tool arguments and metadata, so the answer is built from the fields named
here, and a field added to REST stays out until it is named here too.
"""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from backing import SecretsNotConfigured
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from mcp_control import CallToolResult, MCPRegistry, text_result
from mcp_harnesses import _refusal, _result
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _TaskRun(BaseModel):
    """What task_run takes: less than REST does. Anything else is refused, never ignored."""
    model_config = ConfigDict(extra="forbid")
    # the length refuses a trailing newline, which a JSON Schema pattern's $ lets through
    harness_id: str = Field(max_length=37, pattern="^chrn_[0-9a-f]{32}$",
                            description="The harness to run on, as harness_list gives it (chrn_...).")
    input: str = Field(pattern=r"\S", description="The work to do, as text. It reaches the harness as written.")


_BY_ID = {"type": "object", "additionalProperties": False, "required": ["response_id"], "properties": {
    "response_id": {"type": "string", "maxLength": 37, "pattern": "^resp_[0-9a-f]{32}$",
                    "description": "The id of the task's response (resp_...)."}}}
_DEFINITIONS = [
    {"name": "task_get", "annotations": {"readOnlyHint": True}, "inputSchema": _BY_ID,
     "description": "Read a task's status by its response id, with the id of the session it runs in. The task's output "
                    "is not included."},
    {"name": "task_cancel", "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True},
     "inputSchema": _BY_ID,
     "description": "Request cancellation by response ID. A finished task stays as it is. The work can continue for "
                    "a while after the reply. Check the final status with task_get."},
    {"name": "task_run", "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
     "inputSchema": _TaskRun.model_json_schema(),
     "description": "Start a task on a harness, in a new session, and answer its response id without waiting for the "
                    "work. Follow it with task_get. Each call can start new work, also one that repeats another. The "
                    "harness's agent acts with the tools and connections it is set up with."},
]
# REST's refusals that carry only a text, which can name a header, a server or a provider: the type and code REST gives
# them, and words of our own.
_UNNAMED = {
    400: ("invalid_request_error", "invalid_input", "The gateway did not start this task. Its harness may need a provider "
          "connection, a base this server has installed, or a header sent with the request."),
    409: ("invalid_request_error", "conflict", "This Idempotency-Key was used with a different request."),
    503: ("server_error", "unavailable", "The gateway could not take this task just now. Try again."),
}


def _task(response: dict) -> dict:
    """A task as a tool answers it, from the REST response. A record that names no session says null."""
    return {"response_id": response["id"], "session_id": (response.get("metadata") or {}).get("session_id"),
            "status": response["status"]}


def _error(kind: str, code: str, message: str, param: str | None = None) -> CallToolResult:
    return _result({"error": {"type": kind, "code": code, "message": message, "param": param}}, True)


def _run_refusal(exc: HTTPException) -> CallToolResult | None:
    """A start REST refused. Its words can quote the harness's configuration, so only the fixed ones are passed on."""
    said = exc.detail
    if isinstance(said, dict) and said.get("__uhp__"):
        if said["code"] in ("harness_not_found", "response_not_found"):
            return _refusal(exc)
        param = said.get("param")
        return _error(said["type"], said["code"], "The gateway did not start this task.",
                      param if param in _TaskRun.model_fields else None)
    if exc.status_code in _UNNAMED:
        return _error(*_UNNAMED[exc.status_code])
    return text_result("The gateway did not start this task.", True) if 400 <= exc.status_code < 500 else None


def register(registry: MCPRegistry, *, read: Callable[[str, Request], Awaitable[dict]],
             cancel: Callable[[str, Request], Awaitable[dict]],
             run: Callable[[BaseModel, Request], Awaitable[dict | JSONResponse]], body_model: type[BaseModel]) -> None:
    """Add the tools. Each route takes the request, which carries the caller public_mcp signed in."""
    routes = {"task_get": read, "task_cancel": cancel}

    async def start(request: Request, arguments: dict) -> CallToolResult:
        try:
            asked = _TaskRun.model_validate(arguments)
        except ValidationError:       # text the schema can't refuse, as half of a surrogate pair
            return text_result("Invalid tool arguments. Check the input schema.", True)
        try:
            response = await run(body_model(input=asked.input, metadata={"harness_id": asked.harness_id},
                                            background=True, stream=False, store=True), request)
            if isinstance(response, JSONResponse):
                response = await read(json.loads(response.body)["id"], request)
            return _result(_task(response))
        except HTTPException as exc:
            refusal = _run_refusal(exc)
            if refusal is None:
                raise
            return refusal
        except SecretsNotConfigured:
            return _error("server_error", "secrets_not_configured", "A stored credential this needs could not be opened. "
                          "The server's operator has to check HR_SECRET_KEY.")

    async def handle(request: Request, name: str, arguments: dict) -> CallToolResult:
        if name == "task_run":
            return await start(request, arguments)
        try:
            return _result(_task(await routes[name](arguments["response_id"], request)))
        except HTTPException as exc:
            refusal = _refusal(exc)
            if refusal is None:
                raise
            return refusal

    registry.register_tools(_DEFINITIONS, handle)
