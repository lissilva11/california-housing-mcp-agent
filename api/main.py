import asyncio
import os
from collections.abc import AsyncIterator
from copy import deepcopy
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastmcp import FastMCP

from agent.runtime import build_agent, build_mcp_server, get_runtime_model_name
from api.model_loader import load_model
from api.routes import router as api_router
HTTP_METHODS = {"get", "post", "put", "patch", "delete", "options", "head", "trace"}

# -----------------------------------------------------------------------------
# GUIA DE LA PRACTICA (FASTAPI)
# [BASE] Este archivo ya incluye:
#   - Factoria create_app() y lifespan.
#   - Carga de modelo y registro de rutas /api/v1.
#   - Integracion MCP embebida opcional via ENABLE_MCP_SERVER.
# [ALUMNO] En este punto se puede ampliar con:
#   - Middleware de trazabilidad (request_id, latencia).
#   - Estandarizacion de errores y handlers globales.
#   - Readiness checks adicionales si se requieren.
# -----------------------------------------------------------------------------


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_mcp_mount_path(path: str) -> str:
    cleaned = path.strip()
    if not cleaned:
        return "/mcp"
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned}"
    if cleaned != "/":
        cleaned = cleaned.rstrip("/")
    return cleaned


def _filter_openapi_spec_by_tag(
    openapi_spec: dict[str, Any],
    tag: str = "agentic",
) -> dict[str, Any]:
    """
    Return a copy of the OpenAPI spec keeping only operations tagged with `tag`.
    """
    filtered_spec = deepcopy(openapi_spec)
    original_paths = filtered_spec.get("paths", {})

    if not isinstance(original_paths, dict):
        filtered_spec["paths"] = {}
        return filtered_spec

    filtered_paths: dict[str, Any] = {}

    for path, path_item in original_paths.items():
        if not isinstance(path_item, dict):
            continue

        kept_ops: dict[str, Any] = {}
        path_level_fields: dict[str, Any] = {}

        for key, value in path_item.items():
            if key.lower() in HTTP_METHODS and isinstance(value, dict):
                op_tags = value.get("tags", [])
                if isinstance(op_tags, list) and tag in op_tags:
                    kept_ops[key] = value
            else:
                path_level_fields[key] = value

        if kept_ops:
            filtered_paths[path] = {**path_level_fields, **kept_ops}

    filtered_spec["paths"] = filtered_paths
    return filtered_spec


def _create_embedded_mcp(
    app: FastAPI,
) -> tuple[FastMCP[Any], Any, str, httpx.AsyncClient | None, str, str | None]:
    """
    Create an embedded MCP server for the current FastAPI app.

    Modes:
    - fastapi_direct: FastMCP.from_fastapi(app) builds and manages its own HTTP client.
    - custom_openapi_json: FastMCP.from_openapi(...) requires an explicit HTTP client
      to execute tool calls against the API endpoints described in OpenAPI.
    """
    mount_path = _normalize_mcp_mount_path(os.getenv("MCP_SERVER_PATH", "/mcp"))
    server_name = os.getenv("MCP_SERVER_NAME", "california-housing-mcp")
    use_custom_implementation = _env_flag("CUSTOM_MCP_IMPLEMENTATION", default=False)

    if use_custom_implementation:
        filter_tag = os.getenv("MCP_AGENTIC_TAG", "agentic")
        openapi_spec = _filter_openapi_spec_by_tag(
            openapi_spec=app.openapi(),
            tag=filter_tag,
        )
        api_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://fastapi",
            timeout=60.0,
        )
        mcp_server = FastMCP.from_openapi(
            openapi_spec=openapi_spec,
            client=api_client,
            name=server_name,
        )
        implementation = "custom_openapi_json"
    else:
        filter_tag = None
        api_client = None
        mcp_server = FastMCP.from_fastapi(
            app=app,
            name=server_name,
        )
        implementation = "fastapi_direct"

    # Keep the MCP endpoint path inside the MCP ASGI app and mount it at "/"
    # to avoid Starlette slash redirects on POST /mcp.
    mcp_http_app = mcp_server.http_app(path=mount_path)
    return mcp_server, mcp_http_app, mount_path, api_client, implementation, filter_tag


def create_app(model_override: Any | None = None) -> FastAPI:
    mcp_lifespan_holder: dict[str, Any] = {"app": None, "api_client": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            mcp_api_client = mcp_lifespan_holder["api_client"]
            if mcp_api_client is not None:
                await stack.enter_async_context(mcp_api_client)

            mcp_http_app = mcp_lifespan_holder["app"]
            if mcp_http_app is not None:
                await stack.enter_async_context(mcp_http_app.lifespan(mcp_http_app))

            if app.state.model is None:
                app.state.model = load_model()

            try:
                yield
            finally:
                chat_mcp_server = getattr(app.state, "chat_mcp_server", None)
                if chat_mcp_server is not None:
                    await chat_mcp_server.cleanup()

    app = FastAPI(
        title="California Housing Prediction API",
        description=(
            "API for serving a California Housing regression model. "
            "The API exposes prediction and MLflow model metadata endpoints. "
            "This OpenAPI contract is converted into MCP tools using FastMCP."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    # TODO(alumno): opcional. Añadir middleware propio de observabilidad
    # (ej. request_id y tiempo de respuesta) sin romper el contrato existente.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.model = model_override
    app.state.mcp_enabled = False
    app.state.mcp_path = None
    app.state.mcp_server = None
    app.state.mcp_implementation = None
    app.state.mcp_filter_tag = None
    app.state.chat_agent = None
    app.state.chat_mcp_server = None
    app.state.chat_model_name = get_runtime_model_name()
    app.state.chat_agent_lock = asyncio.Lock()

    chat_mcp_server = build_mcp_server()
    app.state.chat_mcp_server = chat_mcp_server
    app.state.chat_agent = build_agent(chat_mcp_server)

    # [BASE] Router versionado de la API.
    app.include_router(api_router)

    if _env_flag("ENABLE_MCP_SERVER", default=False):
        (
            mcp_server,
            mcp_http_app,
            mcp_mount_path,
            mcp_api_client,
            mcp_implementation,
            mcp_filter_tag,
        ) = _create_embedded_mcp(app)
        mcp_lifespan_holder["app"] = mcp_http_app
        mcp_lifespan_holder["api_client"] = mcp_api_client
        app.mount("/", mcp_http_app)
        app.state.mcp_enabled = True
        app.state.mcp_path = mcp_mount_path
        app.state.mcp_server = mcp_server
        app.state.mcp_implementation = mcp_implementation
        app.state.mcp_filter_tag = mcp_filter_tag

    return app


app = create_app()
