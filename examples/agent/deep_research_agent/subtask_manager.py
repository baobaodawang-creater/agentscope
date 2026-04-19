# -*- coding: utf-8 -*-
"""Subtask management for deep research agent."""
import json
from typing import Optional, List, Any
from pydantic import BaseModel

from agentscope.message import Msg, TextBlock
from agentscope.tool import ToolResponse
from built_in_prompt.promptmodule import SubtasksDecomposition


class SubTaskItem(BaseModel):
    """Subtask item of deep research agent."""

    objective: str
    working_plan: Optional[str] = None
    knowledge_gaps: Optional[str] = None


class SubtaskManager:
    """Manager for subtask decomposition and expansion.

    This class handles subtask management, including:
    - Subtask list management
    - Subtask decomposition (identifying knowledge gaps and generating working plans)
    - Subtask expansion for deep research
    """

    def __init__(
        self,
        max_depth: int,
        prompt_dict: dict,
        model: Any,
        get_model_output: Any,
    ) -> None:
        """Initialize the subtask manager.

        Args:
            max_depth: Maximum depth of query expansion during deep searching.
            prompt_dict: Dictionary containing all prompts.
            model: The chat model used for generating responses.
            get_model_output: Function to call the model and get output.
        """
        self.max_depth = max_depth
        self.prompt_dict = prompt_dict
        self.model = model
        self._get_model_output = get_model_output
        self.current_subtask: List[SubTaskItem] = []

    def add_subtask(self, objective: str) -> None:
        """Add a new subtask to the subtask list.

        Args:
            objective: The objective of the new subtask.
        """
        self.current_subtask.append(SubTaskItem(objective=objective))

    def pop_subtask(self) -> SubTaskItem:
        """Pop the last subtask from the subtask list.

        Returns:
            The popped subtask item.
        """
        return self.current_subtask.pop()

    def get_current_subtask(self) -> SubTaskItem:
        """Get the current (last) subtask.

        Returns:
            The current subtask item.
        """
        return self.current_subtask[-1]

    def get_root_subtask(self) -> SubTaskItem:
        """Get the root (first) subtask.

        Returns:
            The root subtask item.
        """
        return self.current_subtask[0]

    def get_depth(self) -> int:
        """Get the current depth of subtasks.

        Returns:
            The number of subtasks in the list (current depth).
        """
        return len(self.current_subtask)

    def has_subtasks(self) -> bool:
        """Check if there are any subtasks.

        Returns:
            True if there are subtasks, False otherwise.
        """
        return len(self.current_subtask) > 0

    def clear_subtasks(self) -> None:
        """Clear all subtasks."""
        self.current_subtask = []

    async def decompose_and_expand_subtask(self) -> ToolResponse:
        """Identify the knowledge gaps of the current subtask and generate a
        working plan by subtask decomposition. The working plan includes
        necessary steps for task completion and expanded steps.

        Returns:
            ToolResponse:
                The knowledge gaps and working plan of the current subtask
                in JSON format.
        """
        if len(self.current_subtask) <= self.max_depth:
            decompose_sys_prompt = self.prompt_dict["decompose_sys_prompt"]

            previous_plan = ""
            for i, subtask in enumerate(self.current_subtask):
                previous_plan += f"The {i}-th plan: {subtask.working_plan}\n"
            previous_plan_inst = self.prompt_dict[
                "previous_plan_inst"
            ].format_map(
                {
                    "previous_plan": previous_plan,
                    "objective": self.current_subtask[-1].objective,
                },
            )

            try:
                gaps_and_plan = await self._get_model_output(
                    msgs=[
                        Msg("system", decompose_sys_prompt, "system"),
                        Msg("user", previous_plan_inst, "user"),
                    ],
                    format_template=SubtasksDecomposition,
                    stream=self.model.stream,
                )
                response = json.dumps(
                    gaps_and_plan,
                    indent=2,
                    ensure_ascii=False,
                )
            except Exception:
                gaps_and_plan = {}
                response = self.prompt_dict["retry_hint"].format_map(
                    {"state": "decomposing the subtask"},
                )
            self.current_subtask[-1].knowledge_gaps = gaps_and_plan.get(
                "knowledge_gaps",
                None,
            )
            self.current_subtask[-1].working_plan = gaps_and_plan.get(
                "working_plan",
                None,
            )
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=response,
                    ),
                ],
            )
        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text=self.prompt_dict["max_depth_hint"],
                ),
            ],
        )
