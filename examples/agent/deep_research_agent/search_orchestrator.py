# -*- coding: utf-8 -*-
"""Search orchestration for deep research agent."""
from typing import List, Tuple, Any, Optional
import shortuuid

from agentscope import logger
from agentscope.message import Msg, ToolUseBlock, ToolResultBlock, TextBlock
from agentscope.tool import ToolResponse
from utils import truncate_search_result
from built_in_prompt.promptmodule import WebExtraction, FollowupJudge


class SearchOrchestrator:
    """Orchestrator for search and follow-up extraction.

    This class handles:
    - Calling specific tools
    - Search result processing and truncation
    - Follow-up extraction after search
    - Deeper research decision making
    """

    def __init__(
        self,
        max_depth: int,
        max_tool_results_words: int,
        prompt_dict: dict,
        model: Any,
        toolkit: Any,
        get_model_output: Any,
        print_func: Any,
        summarize_intermediate_results_func: Any,
        subtask_manager: Any,
        tool_resolver: Any,
        intermediate_memory: Optional[List[Msg]] = None,
    ) -> None:
        """Initialize the search orchestrator.

        Args:
            max_depth: Maximum depth of query expansion during deep searching.
            max_tool_results_words: Maximum number of words to keep from tool output.
            prompt_dict: Dictionary containing all prompts.
            model: The chat model used for generating responses.
            toolkit: The toolkit containing registered tools.
            get_model_output: Function to call the model and get output.
            print_func: Function to print messages.
            summarize_intermediate_results_func: Function to summarize intermediate results.
            subtask_manager: The subtask manager instance.
            tool_resolver: The tool resolver instance.
            intermediate_memory: Optional shared list for intermediate memory.
                If not provided, a new list is created.
        """
        self.max_depth = max_depth
        self.max_tool_results_words = max_tool_results_words
        self.prompt_dict = prompt_dict
        self.model = model
        self.toolkit = toolkit
        self._get_model_output = get_model_output
        self._print = print_func
        self._summarize_intermediate_results = summarize_intermediate_results_func
        self._subtask_manager = subtask_manager
        self._tool_resolver = tool_resolver
        self.intermediate_memory: List[Msg] = intermediate_memory if intermediate_memory is not None else []

    async def call_specific_tool(
        self,
        func_name: str,
        params: dict = None,
    ) -> Tuple[Msg, Msg]:
        """Call the specific tool in toolkit.

        Args:
            func_name: Name of the tool.
            params: Input parameters of the tool.

        Returns:
            A tuple of (tool_call_msg, tool_res_msg).
        """
        tool_call = ToolUseBlock(
            id=shortuuid.uuid(),
            type="tool_use",
            name=func_name,
            input=params,
        )
        tool_call_msg = Msg(
            "assistant",
            [tool_call],
            role="assistant",
        )

        tool_res_msg = Msg(
            "system",
            [
                ToolResultBlock(
                    type="tool_result",
                    id=tool_call["id"],
                    name=tool_call["name"],
                    output=[],
                ),
            ],
            "system",
        )
        tool_res = await self.toolkit.call_tool_function(
            tool_call,
        )
        async for chunk in tool_res:
            tool_res_msg.content[0]["output"] = chunk.content

        return tool_call_msg, tool_res_msg

    def truncate_search_result(self, res: list) -> list:
        """Truncate search result.

        Args:
            res: The search result list.

        Returns:
            The truncated search result list.
        """
        return truncate_search_result(
            res,
            self.max_tool_results_words,
            self._tool_resolver.search_function,
            self._tool_resolver.extract_function,
        )

    async def follow_up(
        self,
        search_results: list | str,
        tool_call: ToolUseBlock,
    ) -> ToolResponse:
        """Read the website more intensively to mine more information for
        the task. And generate a follow-up subtask if necessary to perform
        deep search.

        Args:
            search_results: The search results from the search tool.
            tool_call: The original tool use block.

        Returns:
            A ToolResponse containing the follow-up decision.
        """
        if self._subtask_manager.get_depth() < self.max_depth:
            expansion_sys_prompt = self.prompt_dict["expansion_sys_prompt"]
            expansion_inst = self.prompt_dict["expansion_inst"].format_map(
                {
                    "objective": tool_call["input"].get("query", ""),
                    "checklist": self._subtask_manager.get_root_subtask().knowledge_gaps,
                    "knowledge_gaps": self._subtask_manager.get_current_subtask().working_plan,
                    "search_results": search_results,
                },
            )

            try:
                follow_up_subtask = await self._get_model_output(
                    msgs=[
                        Msg("system", expansion_sys_prompt, "system"),
                        Msg("user", expansion_inst, "user"),
                    ],
                    format_template=WebExtraction,
                    stream=self.model.stream,
                )
            except Exception:
                follow_up_subtask = {}

            if follow_up_subtask.get("need_more_information", False):
                expansion_response_msg = Msg(
                    "assistant",
                    follow_up_subtask.get(
                        "reasoning",
                        "I need more information.",
                    ),
                    role="assistant",
                )
                urls = follow_up_subtask.get("url", None)
                logger.info("Reading %s", urls)

                params = {
                    "urls": urls,
                    "extract_depth": "basic",
                }
                (
                    extract_tool_use_msg,
                    extract_tool_res_msg,
                ) = await self.call_specific_tool(
                    func_name=self._tool_resolver.extract_function,
                    params=params,
                )
                self.intermediate_memory.append(extract_tool_use_msg)

                extract_tool_res_msg.content[0][
                    "output"
                ] = self.truncate_search_result(
                    extract_tool_res_msg.content[0]["output"],
                )
                await self._print(extract_tool_res_msg, True)
                self.intermediate_memory.append(extract_tool_res_msg)

                try:
                    follow_up_response = await self._get_model_output(
                        msgs=[
                            Msg("user", expansion_inst, "user"),
                            expansion_response_msg,
                            extract_tool_use_msg,
                            extract_tool_res_msg,
                            Msg(
                                "user",
                                self.prompt_dict["follow_up_judge_sys_prompt"],
                                role="user",
                            ),
                        ],
                        format_template=FollowupJudge,
                        stream=self.model.stream,
                    )
                except Exception:
                    follow_up_response = {}
                if not follow_up_response.get("is_sufficient", True):
                    subtasks = follow_up_subtask.get("subtask", None)
                    logger.info("Figuring out %s", subtasks)
                    intermediate_report = (
                        await self._summarize_intermediate_results()
                    )
                    self._subtask_manager.add_subtask(subtasks)
                    return ToolResponse(
                        content=[
                            TextBlock(
                                type="text",
                                text=follow_up_response.get(
                                    "reasoning",
                                    self.prompt_dict["need_deeper_hint"],
                                ),
                            ),
                        ],
                        metadata={
                            "update_memory": True,
                            "intermediate_report": intermediate_report,
                        },
                    )
                else:
                    return ToolResponse(
                        content=[
                            TextBlock(
                                type="text",
                                text=follow_up_response.get(
                                    "reasoning",
                                    self.prompt_dict["sufficient_hint"],
                                ),
                            ),
                        ],
                    )
            else:
                return ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text=follow_up_subtask.get(
                                "reasoning",
                                self.prompt_dict["sufficient_hint"],
                            ),
                        ),
                    ],
                )
        else:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=self.prompt_dict["max_depth_hint"],
                    ),
                ],
            )
