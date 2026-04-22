"""
arksim adapter for ResearchAgent. arksim calls execute(user_query) once per
turn; we maintain one ResearchAgent instance per chat_id so conversation
history is preserved across turns within a scenario.
"""
import sys
import uuid
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arksim.simulation_engine.agent.base import BaseAgent

from bonus_agent.research_agent import ResearchAgent


class MyAgent(BaseAgent):
    _sessions: Dict[str, ResearchAgent] = {}
    _current_chat_id: str = ""

    async def get_chat_id(self) -> str:
        chat_id = str(uuid.uuid4())
        self._current_chat_id = chat_id
        self._sessions[chat_id] = ResearchAgent()
        return chat_id

    async def execute(self, user_query: str, **kwargs) -> str:
        chat_id = kwargs.get("chat_id") or self._current_chat_id
        if chat_id not in self._sessions:
            self._sessions[chat_id] = ResearchAgent()
        return self._sessions[chat_id].respond(user_query)
