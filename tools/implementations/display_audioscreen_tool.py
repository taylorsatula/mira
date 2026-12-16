"""Push text to the user's watch screen alongside a spoken reply.

The tool is always advertised (ESSENTIAL_TOOLS) so the tools array stays a
byte-stable prompt-cache prefix across audio/text mode switches; callability,
not visibility, is what varies per turn. The gate is the audio-screen sink
(`utils.user_context`): every transport sets a sink only on audio turns — the
HTTP chat boundary, the WebSocket turn, and the streaming voice endpoint — so a
text turn or a sidebar agent finds None and is refused with a structured error
the model can recover from. On the synchronous HTTP path appended text rides
the response as `data.screen` (last call wins); on the streaming transports
each append is sent immediately as a `screen` frame.
"""

import inspect
import logging
from typing import Any, Dict

from pydantic import BaseModel, Field

from tools.repo import Tool
from tools.registry import registry
from utils.user_context import get_audio_screen_sink

logger = logging.getLogger(__name__)


class DisplayAudioScreenToolConfig(BaseModel):
    # Enabled by default: this install's watch contract needs the tool in every
    # turn's advertisement (see ESSENTIAL_TOOLS), and the boot gate refuses a
    # config-disabled essential.
    enabled: bool = Field(default=True, description="Whether enabled by default")


registry.register("display_audioscreen_tool", DisplayAudioScreenToolConfig)


class DisplayAudioScreenTool(Tool):
    name = "display_audioscreen_tool"
    simple_description = "shows text on the user's watch screen during a voice turn"
    # Appends to a shared turn sink where last-call-wins ordering matters.
    parallel_safe = False

    tool_schema = {
        "name": "display_audioscreen_tool",
        "description": (
            "Show text on the user's watch screen beside a spoken reply. "
            "Callable only when the user's message arrived as audio."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["display"],
                    "description": "Operation to perform.",
                },
                "text": {
                    "type": "string",
                    "description": (
                        "Text to show on the watch screen alongside the spoken reply; "
                        "blank values are rejected. Only for 'display'."
                    ),
                },
            },
            "required": ["operation", "text"],
            "additionalProperties": False,
        },
    }

    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(__name__)

    def run(self, operation: str, **kwargs) -> Dict[str, Any]:
        try:
            handlers = {"display": self._display}
            method = handlers.get(operation)
            if method is None:
                raise ValueError(
                    f"Unknown operation: {operation}. Valid: {', '.join(handlers)}"
                )
            # invoke_tool passes every schema-declared param to every operation;
            # filter to what the handler accepts (reminder_tool.run pattern).
            accepted = set(inspect.signature(method).parameters)
            return method(**{k: v for k, v in kwargs.items() if k in accepted})
        except Exception as e:
            self.logger.error(f"Error in {operation}: {e}")
            raise

    def _display(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            raise ValueError("text is required for 'display' and must not be blank")

        sink = get_audio_screen_sink()
        if sink is None:
            self.logger.info("display_audioscreen_tool refused: turn is not audio-origin")
            return {
                "success": False,
                "message": (
                    "This turn did not arrive as audio, so there is no audio screen. "
                    "Reply in text instead; do not call display_audioscreen_tool again this turn."
                ),
            }

        sink.append(text)
        return {
            "success": True,
            "message": "Text is now on the user's watch screen beside your spoken reply.",
        }