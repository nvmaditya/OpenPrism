"""Fixtures for the agent API tests: an app over fake models and the fake tree compiler."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.api.agent_http import BASE_URL

from prismtex.agent.providers import ModelPort, ModelResolver
from prismtex.agent.providers.fake import FakeResolver
from prismtex.compile.fake import FakeTreeCompiler
from prismtex.compile.tree import TreeCompiler
from prismtex.layout import DataLayout
from prismtex.main import create_app
from prismtex.settings import Settings
from prismtex.workspace import ProjectStore

AgentClient = Callable[..., TestClient]


@pytest.fixture
def agent_client(make_settings: Callable[..., Settings]) -> Iterator[AgentClient]:
    """Build a TestClient over an app with fake models; enter it with `with`.

    `model` is served to every Turn (a FakeResolver), or `models` is the
    resolver itself. `tree_compiler` defaults to a FakeTreeCompiler with no
    rules. `settings` replaces the test Settings; other keyword arguments
    override Settings fields.
    """
    clients: list[TestClient] = []

    def make(
        model: ModelPort | None = None,
        *,
        models: ModelResolver | None = None,
        tree_compiler: TreeCompiler | None = None,
        settings: Settings | None = None,
        **overrides: Any,
    ) -> TestClient:
        if models is None:
            if model is None:
                raise ValueError("pass a model or a resolver")
            models = FakeResolver(model)
        elif model is not None:
            raise ValueError("pass a model or a resolver, not both")
        chosen = settings if settings is not None else make_settings(**overrides)
        compiler = tree_compiler or FakeTreeCompiler(ProjectStore(DataLayout(chosen.data_dir)))
        app = create_app(chosen, models=models, tree_compiler=compiler)
        client = TestClient(app, base_url=BASE_URL)
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.close()
