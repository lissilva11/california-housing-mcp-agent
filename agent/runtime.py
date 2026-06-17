import asyncio
import os
import re
import select
import sys
import time

import httpx
from agents import Agent, Runner
from agents.exceptions import UserError
from agents.items import TResponseInputItem
from agents.mcp import MCPServerStreamableHttp
from agents.model_settings import ModelSettings
from agents.stream_events import (
    AgentUpdatedStreamEvent,
    RawResponsesStreamEvent,
    RunItemStreamEvent,
)
from mcp.shared.exceptions import McpError
from openai.types.responses.response_text_delta_event import ResponseTextDeltaEvent

from agent.prompts import AGENT_INSTRUCTIONS
from agents import Agent, Runner, set_tracing_disabled
set_tracing_disabled(True)

from agents import Agent, Runner, set_tracing_disabled, input_guardrail, GuardrailFunctionOutput
from agents.exceptions import InputGuardrailTripwireTriggered
from dataclasses import dataclass

SERVER_NAME = "california-housing-mcp"
AGENT_NAME = "Housing Prediction Agent"
PASTE_IDLE_TIMEOUT_SEC = float(os.getenv("PASTE_IDLE_TIMEOUT_SEC", "0.08"))
PASTE_MAX_WINDOW_SEC = float(os.getenv("PASTE_MAX_WINDOW_SEC", "0.8"))
MCP_PROBE_TIMEOUT_SEC = float(os.getenv("MCP_PROBE_TIMEOUT_SEC", "5"))
TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
MCP_REACHABLE_STATUS_CODES = {200, 202, 301, 302, 307, 308, 400, 401, 403, 405, 406}


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in TRUTHY_ENV_VALUES


def get_runtime_model_name() -> str:
    if _env_flag("FREE_MODEL", default=False):
        return os.getenv("GEMINI_MODEL", "gemini/gemini-3.1-flash-lite")
    return os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def _build_runtime_model():
    if not _env_flag("FREE_MODEL", default=False):
        return get_runtime_model_name()

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_api_key:
        raise RuntimeError(
            "FREE_MODEL=true requiere GEMINI_API_KEY configurada en el entorno."
        )

    from agents.extensions.models.litellm_model import LitellmModel

    return LitellmModel(
        model=get_runtime_model_name(),
        api_key=gemini_api_key,
    )


def _print_mcp_startup_help() -> None:
    print("\nMCP connection error.")
    print("Please make sure the MCP server is started and reachable before launching terminal chat.")
    print(f"Configured MCP URL: {_configured_mcp_url()}")
    print("Quick checks:")
    print("1) If MCP is embedded in FastAPI, start uvicorn with ENABLE_MCP_SERVER=1.")
    print("2) Verify the endpoint manually: curl -i -H 'Accept: text/event-stream' <MCP_SERVER_URL>")
    print("3) If using standalone MCP, point MCP_SERVER_URL to that host/port/path.")


def _build_default_mcp_url() -> str:
    fastapi_url = os.getenv("FASTAPI_URL", "http://localhost:8000").rstrip("/")
    mcp_path = os.getenv("MCP_SERVER_PATH", "/mcp").strip()

    if not mcp_path:
        mcp_path = "/mcp"
    if not mcp_path.startswith("/"):
        mcp_path = f"/{mcp_path}"

    return f"{fastapi_url}{mcp_path}"


def _configured_mcp_url() -> str:
    return os.getenv("MCP_SERVER_URL", _build_default_mcp_url())


async def _probe_mcp_url(url: str) -> tuple[bool, str]:
    headers = {"Accept": "text/event-stream, application/json"}

    try:
        async with httpx.AsyncClient(
            timeout=MCP_PROBE_TIMEOUT_SEC,
            follow_redirects=False,
        ) as client:
            response = await client.get(url, headers=headers)
    except httpx.RequestError as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if response.status_code in MCP_REACHABLE_STATUS_CODES:
        return True, f"HTTP {response.status_code}"
    return False, f"HTTP {response.status_code}"


def _is_mcp_timeout_error(exc: Exception) -> bool:
    return isinstance(exc, McpError) and "Timed out while waiting for response" in str(exc)


def _is_mcp_session_terminated_error(exc: Exception) -> bool:
    return isinstance(exc, McpError) and "Session terminated" in str(exc)


def _is_quota_exceeded_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "resource_exhausted" in message
        or "ratelimiterror" in message
        or "quota exceeded" in message
        or "too many requests" in message
    )


def _extract_retry_seconds(message: str) -> int | None:
    retry_info_match = re.search(r'"retryDelay"\s*:\s*"(\d+)s"', message)
    if retry_info_match:
        return int(retry_info_match.group(1))

    text_match = re.search(r"Please retry in ([0-9]+(?:\.[0-9]+)?)s", message)
    if text_match:
        return max(1, int(float(text_match.group(1))))

    return None


def _print_quota_exceeded_help(exc: Exception) -> None:
    retry_seconds = _extract_retry_seconds(str(exc))
    model_name = get_runtime_model_name()

    print("\nModel quota exceeded.")
    print(f"Current model: {model_name}")
    if retry_seconds is not None:
        print(f"Suggested wait time: {retry_seconds} seconds before retrying.")
    print("This is a provider-side 429/RESOURCE_EXHAUSTED (quota/rate limit).")
    print("Options:")
    print("1) Retry after waiting for the cooldown window.")
    print("2) Increase Gemini quota / enable billing in Google AI Studio.")
    print("3) Switch to OpenAI mode by setting FREE_MODEL=false.")


def _is_quit_command(value: str) -> bool:
    return value.strip().lower() == "/quit"


def build_mcp_server() -> MCPServerStreamableHttp:
    """
    Define the remote MCP server consumed by the agent.

    The MCP endpoint can be served by FastAPI itself (ENABLE_MCP_SERVER=1)
    or by an independent MCP HTTP service.
    """

    return MCPServerStreamableHttp(
        name=SERVER_NAME,
        params={
            "url": _configured_mcp_url(),
            "timeout": 30,
            # Some MCP servers return 404 on DELETE session termination.
            # Disable explicit terminate-by-default to avoid noisy shutdown warnings on /quit.
            "terminate_on_close": False,
        },
        cache_tools_list=True,
    )


BLOCKED_TOPICS_KEYWORDS = {
    # Deportes
    "fútbol", "futbol", "baloncesto", "tenis", "partido", "liga", "champions",
    "gol", "jugador", "equipo", "deporte", "olimpiadas", "nba", "f1", "formula 1",
    # Cine
    "película", "pelicula", "cine", "actor", "actriz", "serie", "netflix",
    "oscar", "director", "film", "estreno",
    # Tiempo meteorológico
    "lluvia", "sol", "temperatura", "clima", "meteorología", "meteorologia",
    "nublado", "tormenta", "nieve", "viento", "tiempo", "weather", "forecast",
}

@dataclass
class OffTopicOutput:
    is_off_topic: bool
    reason: str

@input_guardrail
async def off_topic_guardrail(
    ctx,
    agent: Agent,
    input,
) -> GuardrailFunctionOutput:
    # Extrae el texto del mensaje
    if isinstance(input, str):
        text = input.lower()
    elif isinstance(input, list):
        text = " ".join(
            item.get("content", "") if isinstance(item, dict) else str(item)
            for item in input
        ).lower()
    else:
        text = str(input).lower()

    # Comprueba si contiene keywords bloqueadas
    found = [kw for kw in BLOCKED_TOPICS_KEYWORDS if kw in text]
    is_off_topic = len(found) > 0

    return GuardrailFunctionOutput(
        output_info=OffTopicOutput(
            is_off_topic=is_off_topic,
            reason=f"Tema no permitido detectado: {found}" if is_off_topic else "OK",
        ),
        tripwire_triggered=is_off_topic,
    )


def build_agent(mcp_server: MCPServerStreamableHttp) -> Agent:
    """
    Build the chat agent runtime.

    No manual wrappers.
    No duplicated tool definitions.
    Tools are discovered directly from the MCP server.
    """

    return Agent(
        name=AGENT_NAME,
        model=_build_runtime_model(),
        instructions=AGENT_INSTRUCTIONS,
        mcp_servers=[mcp_server],
        mcp_config={
            "convert_schemas_to_strict": True,
            "include_server_in_tool_names": False,
        },
        model_settings=ModelSettings(
            tool_choice="auto",
        ),
        input_guardrails=[off_topic_guardrail],  # añade esta línea
    )


def _read_user_message() -> str | None:
    """
    Read one logical user message.
    Windows-compatible version using input() instead of select.select.
    """
    raw_input = input("Usuario > ")
    stripped = raw_input.strip()

    if _is_quit_command(stripped):
        return None
    if not stripped:
        return ""

    return stripped

async def chat_loop(agent: Agent) -> None:
    print("Agente listo.")
    print(f"Modelo en uso: {get_runtime_model_name()}")
    print("Escribe '/quit' para terminar.")
    print("Si pegas varias lineas de texto, se enviaran en un unico turno.")
    print()

    current_agent = agent
    input_items: list[TResponseInputItem] = []

    while True:
        user_input = _read_user_message()

        if user_input is None:
            break
        if not user_input:
            continue

        input_items.append({"role": "user", "content": user_input})

        try:
            result = Runner.run_streamed(
                current_agent,
                input=input_items,
                max_turns=6,
            )

            print("\nAgente >")
            streamed_text = False

            async for event in result.stream_events():
                if isinstance(event, RawResponsesStreamEvent):
                    if isinstance(event.data, ResponseTextDeltaEvent):
                        print(event.data.delta, end="", flush=True)
                        streamed_text = True
                elif isinstance(event, RunItemStreamEvent):
                    if event.item.type == "tool_call_item":
                        print("\n[tool called]", flush=True)
                    elif event.item.type == "tool_call_output_item":
                        print(f"\n[tool output: {event.item.output}]", flush=True)
                elif isinstance(event, AgentUpdatedStreamEvent):
                    print(f"\n[agent updated: {event.new_agent.name}]", flush=True)

            if not streamed_text and result.final_output is not None:
                print(result.final_output, end="")

            print()
            current_agent = result.last_agent
            input_items = result.to_input_list()

        except Exception as exc:
            if _is_mcp_timeout_error(exc):
                _print_mcp_startup_help()
                print()
                continue
            if _is_mcp_session_terminated_error(exc):
                reachable, probe_detail = await _probe_mcp_url(_configured_mcp_url())
                _print_mcp_startup_help()
                if reachable:
                    print(f"Probe result: endpoint reachable ({probe_detail}).")
                    print("The MCP session was terminated by the server during the request.")
                else:
                    print(f"Probe result: endpoint NOT reachable as MCP ({probe_detail}).")
                    print("A common cause is POST/GET /mcp returning 404.")
                print()
                continue
            if _is_quota_exceeded_error(exc):
                _print_quota_exceeded_help(exc)
                print()
                continue
            if isinstance(exc, InputGuardrailTripwireTriggered):
                print(
                    "\nAgente > Lo siento, solo puedo ayudarte con predicciones inmobiliarias de California. No puedo responder preguntas sobre deportes, cine o meteorología.")
                print()
                continue
            print("\nError ejecutando el agente:")
            print(f"{type(exc).__name__}: {exc}")
            print()


async def main() -> None:
    mcp_server = build_mcp_server()
    agent = build_agent(mcp_server=mcp_server)

    try:
        async with mcp_server:
            await chat_loop(agent)
    except (McpError, UserError) as exc:
        message = str(exc)
        if (
            "Timed out while waiting for response" in message
            or "Could not reach the server" in message
            or "Session terminated" in message
        ):
            _print_mcp_startup_help()
            if "Session terminated" in message:
                reachable, probe_detail = await _probe_mcp_url(_configured_mcp_url())
                if reachable:
                    print(f"Probe result: endpoint reachable ({probe_detail}).")
                    print("The MCP session was terminated by the server during initialization.")
                else:
                    print(f"Probe result: endpoint NOT reachable as MCP ({probe_detail}).")
                    print("A common cause is POST /mcp returning 404.")
            return
        raise


if __name__ == "__main__":
    asyncio.run(main())
