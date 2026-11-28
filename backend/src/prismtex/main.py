"""Composition root. There is no module-level app: call `create_app`."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Final

from fastapi import FastAPI
from starlette.types import ASGIApp, Receive, Scope, Send

from prismtex import __version__
from prismtex.agent import AgentConfig, AgentDeps, build_agent
from prismtex.agent.providers import ModelResolver
from prismtex.agent.providers.catalog import ProviderRegistry
from prismtex.api import agent as agent_routes
from prismtex.api import compile as compile_routes
from prismtex.api import files, health, outline, projects
from prismtex.api import history as history_routes
from prismtex.api import proposals as proposal_routes
from prismtex.api import threads as thread_routes
from prismtex.compile import Compiler, CompileService
from prismtex.compile.tree import ScratchTreeCompiler, TreeCompiler
from prismtex.errors import PayloadTooLarge, error_response, install_error_handlers
from prismtex.history import GitShadowHistory, History, NullHistory, SaveScheduler
from prismtex.layout import DataLayout
from prismtex.migrate import migrate_legacy_projects
from prismtex.security import SecurityMiddleware
from prismtex.settings import Settings
from prismtex.workspace import ProjectStore, remove_stale_temp_files

log = logging.getLogger("prismtex")

MB = 2**20

# A generous ceiling for JSON routes: a 10 MB LaTeX file can become ~20 MB of
# JSON once every backslash and control character is escaped, so the cap must
# sit well above the text-size limit, not next to it.
JSON_BODY_CAP = 64 * MB

# The startup probe of the models (Ollama only) may not hold up startup longer.
STARTUP_PROBE_S: Final = 10.0


def create_app(
    settings: Settings | None = None,
    *,
    compiler: CompileService | None = None,
    models: ModelResolver | None = None,
    tree_compiler: TreeCompiler | None = None,
) -> FastAPI:
    """Build the app over `settings.data_dir`.

    The keyword arguments are test seams. `compiler` is a fake with the
    Compiler's interface. `models` replaces the ProviderRegistry built from
    `settings`. `tree_compiler` replaces the ScratchTreeCompiler: the agent
    and the user's compiles both use it.

    The lifespan enters the SaveScheduler (the debounced `save` Checkpoint
    of each file save) and the Agent (which closes the Turns a stopped
    process left behind, and at shutdown cancels the running ones), probes
    the models once so the registry knows which Ollama models are pulled,
    and closes the registry it built. At shutdown the Agent is left first,
    then the SaveScheduler, which takes the pending `save` Checkpoints. A
    TestClient runs the lifespan only inside `with`.
    """
    settings = settings or Settings()
    layout = DataLayout(settings.data_dir)
    layout.ensure()
    migrate_legacy_projects(layout)
    remove_stale_temp_files(layout)
    store = ProjectStore(
        layout,
        max_upload_bytes=settings.max_upload_mb * MB,
        import_max_bytes=settings.import_max_mb * MB,
        import_max_files=settings.import_max_files,
    )
    service: CompileService = (
        compiler if compiler is not None else Compiler(store, timeout_s=settings.compile_timeout_s)
    )
    # Every compile, the user's included, goes through the tree compiler and
    # its cache; leftover Turn scratch folders are removed at startup.
    if tree_compiler is None:
        scratch = ScratchTreeCompiler(service, layout)
        scratch.sweep()
        tree_compiler = scratch
    # Without a working git, nothing is saved to History and the app still runs.
    history: History = GitShadowHistory.detect(layout.history_root, store) or NullHistory()
    saves = SaveScheduler(history)
    # The registry create_app builds is its own to close; an injected resolver is the caller's.
    registry: ProviderRegistry | None = None
    if models is None:
        registry = ProviderRegistry.from_env(settings)
        models = registry
    resolver: ModelResolver = models
    agent = build_agent(
        AgentConfig.from_settings(settings),
        AgentDeps(projects=store, compiler=tree_compiler, history=history, models=resolver),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            async with saves, agent:
                await _probe_models(resolver)
                yield
        finally:
            if registry is not None:
                await registry.aclose()

    app = FastAPI(
        title="PrismTeX",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        # Spec 12: every route lives under /api. The Swagger OAuth2 redirect
        # default sits at /docs/..., which the UI proxy never forwards; there
        # is no OAuth2 scheme, so drop the route rather than relocate it.
        swagger_ui_oauth2_redirect_url=None,
        lifespan=lifespan,
    )
    install_error_handlers(app)
    # Added before SecurityMiddleware so it becomes the inner layer: the Host,
    # token and Origin checks run first and reject cross-site requests before a
    # body is ever read.
    app.add_middleware(BodyLimitMiddleware, settings=settings)
    app.add_middleware(SecurityMiddleware, settings=settings)

    app.state.settings = settings
    app.state.layout = layout
    app.state.store = store
    app.state.compiler = service
    app.state.tree_compiler = tree_compiler
    app.state.history = history
    app.state.saves = saves
    app.state.models = resolver
    app.state.agent = agent

    for router in (
        health.router,
        projects.router,
        files.router,
        outline.router,
        compile_routes.router,
        history_routes.router,
        agent_routes.router,
        thread_routes.router,
        proposal_routes.router,
    ):
        app.include_router(router)
    return app


async def _probe_models(models: ModelResolver) -> None:
    """Ask the models once which are available (for the registry, Ollama's pulled models).

    A failure or a slow answer is logged and startup goes on: the health
    view's "Check again" probes again.
    """
    try:
        await asyncio.wait_for(models.health(probe=True), timeout=STARTUP_PROBE_S)
    except TimeoutError:
        log.warning("The startup model probe took over %.0f s; skipped it", STARTUP_PROBE_S)
    except Exception:
        log.warning("The startup model probe failed", exc_info=True)


_BODYLESS_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class BodyLimitMiddleware:
    """Refuse an over-large request body before the route reads it (ASGI).

    Starlette spools a multipart part and buffers a JSON body in full before a
    route's own size check runs, so a single request can spend hundreds of MB.
    This caps each route up front: by Content-Length when the client declares
    one, otherwise by counting the bytes that stream in.
    """

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        self.app = app
        self.import_cap = (settings.import_max_mb + 1) * MB
        self.upload_cap = (settings.max_upload_mb + 1) * MB

    def _cap(self, path: str) -> int:
        if path == "/api/projects/import":
            return self.import_cap
        if path.endswith("/upload"):
            return self.upload_cap
        return JSON_BODY_CAP

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in _BODYLESS_METHODS:
            await self.app(scope, receive, send)
            return
        cap = self._cap(scope["path"])
        declared = _content_length(scope)
        if declared is not None and declared > cap:
            await _too_large(cap)(scope, receive, send)
            return
        if declared is not None:
            # The declared length is within the cap; trust it and stream normally.
            await self.app(scope, receive, send)
            return
        await self.app(scope, _capped_receive(receive, cap), send)


def _capped_receive(receive: Receive, cap: int) -> Receive:
    """Wrap `receive` to count a body with no Content-Length and stop it at `cap`.

    Exceeding the cap raises PayloadTooLarge; the raise happens while the route
    is still reading its body, so the error handler turns it into a 413.
    """
    seen = 0

    async def wrapped() -> Any:
        nonlocal seen
        message = await receive()
        if message["type"] == "http.request":
            seen += len(message.get("body", b""))
            if seen > cap:
                raise PayloadTooLarge(cap / MB)
        return message

    return wrapped


def _content_length(scope: Scope) -> int | None:
    for name, value in scope["headers"]:
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


def _too_large(cap: int) -> ASGIApp:
    cap_mb = cap // MB
    return error_response(
        413,
        "payload_too_large",
        f"The request body is larger than the {cap_mb} MB limit for this route.",
        limit_mb=cap_mb,
    )
