from __future__ import annotations

from dataclasses import dataclass, field

from dotenv import load_dotenv

from relai_simulator.adapter_contract import AdapterRuntime, AgentAdapter
from retail_support import store
from retail_support.agent import stream_agent_response
from retail_support.sessions import ChatMessage


@dataclass
class ProjectAgentAdapter:
    capabilities = frozenset({"run_turn"})
    _messages: list[ChatMessage] = field(default_factory=list)

    def __post_init__(self) -> None:
        load_dotenv()
        store.reset()

    async def run_turn(self, user_input: object, runtime: AdapterRuntime) -> str:
        del runtime
        if not isinstance(user_input, str):
            raise TypeError(
                "retail_support agent simulator expects each turn input to be a string"
            )

        self._messages.append(
            ChatMessage(
                role="user",
                content=user_input,
                created_at="relai-simulator-user-turn",
            )
        )

        chunks: list[str] = []
        async for delta in stream_agent_response(self._messages):
            chunks.append(delta)

        assistant_message = "".join(chunks).strip()
        self._messages.append(
            ChatMessage(
                role="assistant",
                content=assistant_message,
                created_at="relai-simulator-assistant-turn",
            )
        )
        return assistant_message


def build_agent_adapter(
    agent_target: str | None = None,
    runtime: AdapterRuntime | None = None,
) -> AgentAdapter:
    del runtime
    if agent_target is not None:
        raise ValueError(f"Unknown agent target: {agent_target}")
    return ProjectAgentAdapter()
