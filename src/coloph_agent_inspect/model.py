"""Register the external Codex model identity for Inspect evaluations."""

from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo


class ExternalCodexModel(ModelAPI):
    """Identify the model while the task's Coloph solver runs the agent."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(model_name, base_url, api_key, config=config or GenerateConfig())

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        raise RuntimeError("Use Coloph's codex_solver to execute this model.")


@modelapi(name="codex")
def codex() -> type[ModelAPI]:
    """Expose the provider name used in Inspect log metadata."""
    return ExternalCodexModel
