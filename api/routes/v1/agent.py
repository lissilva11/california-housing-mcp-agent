import json

from agents import ItemHelpers, Runner
from agents.exceptions import (
    InputGuardrailTripwireTriggered,
    MaxTurnsExceeded,
    OutputGuardrailTripwireTriggered,
    UserError,
)
from fastapi import APIRouter, HTTPException, Request
from fastapi.encoders import jsonable_encoder

from agent.runtime import get_runtime_model_name
from api.routes.v1.common import AGENT_MAX_PAYLOAD_BYTES
from api.schemas import AgentChatRequest, AgentChatResponse

router = APIRouter()


@router.post(
    "/agent/chat",
    response_model=AgentChatResponse,
    operation_id="chat_with_housing_agent",
    summary="Chat with the housing agent runtime",
    description=(
        "Run one conversational turn using the agent runtime connected via MCP. "
        "The client must keep and resend `input_items` for continuity."
    ),
    tags=["agent"],
)
async def chat_with_housing_agent(
    chat_request: AgentChatRequest,
    request: Request,
) -> AgentChatResponse:
    chat_agent = request.app.state.chat_agent
    chat_mcp_server = request.app.state.chat_mcp_server
    chat_agent_lock = request.app.state.chat_agent_lock

    if chat_agent is None or chat_mcp_server is None:
        raise HTTPException(status_code=503, detail="Agent runtime is not initialized.")

    input_items = list(chat_request.input_items)
    input_items.append(
        {
            "role": "user",
            "content": chat_request.message,
        }
    )

    payload_size_bytes = len(json.dumps(jsonable_encoder(input_items)).encode("utf-8"))
    if payload_size_bytes > AGENT_MAX_PAYLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Payload too large: {payload_size_bytes} bytes (max {AGENT_MAX_PAYLOAD_BYTES}).",
        )

    try:
        async with chat_agent_lock:
            if chat_mcp_server.session is None:
                await chat_mcp_server.connect()

            run_result = await Runner.run(
                starting_agent=chat_agent,
                input=input_items,
                max_turns=chat_request.max_turns,
            )
    except MaxTurnsExceeded as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except UserError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent runtime error: {exc}") from exc

    assistant_message = ItemHelpers.text_message_outputs(run_result.new_items).strip()
    if not assistant_message:
        if run_result.final_output is None:
            assistant_message = "No se obtuvo una respuesta final del agente."
        elif isinstance(run_result.final_output, str):
            assistant_message = run_result.final_output
        else:
            assistant_message = str(run_result.final_output)

    next_input_items = jsonable_encoder(run_result.to_input_list())
    tool_calls = sum(1 for item in run_result.new_items if item.type == "tool_call_item")
    run_result.release_agents()

    return AgentChatResponse(
        assistant_message=assistant_message,
        input_items=next_input_items,
        tool_calls=tool_calls,
        model=getattr(request.app.state, "chat_model_name", get_runtime_model_name()),
    )
