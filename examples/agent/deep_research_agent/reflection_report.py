# -*- coding: utf-8 -*-
"""Reflection and report generation for deep research agent."""
import json
import os
from typing import List, Tuple, Any, Optional
from datetime import datetime

from agentscope import logger
from agentscope.message import Msg, TextBlock
from agentscope.tool import ToolResponse
from built_in_prompt.promptmodule import ReflectFailure


class ReflectionReportManager:
    """Manager for reflection and report generation.

    This class handles:
    - Summarizing intermediate results
    - Generating final research reports
    - Reflecting on failures
    - Generating responses
    """

    def __init__(
        self,
        name: str,
        tmp_file_storage_dir: str,
        prompt_dict: dict,
        model: Any,
        memory: Any,
        get_model_output: Any,
        subtask_manager: Any,
        tool_resolver: Any,
        call_specific_tool_func: Any,
        intermediate_memory: Optional[List[Msg]] = None,
    ) -> None:
        """Initialize the reflection and report manager.

        Args:
            name: Name of the agent.
            tmp_file_storage_dir: Directory for storing temporary files.
            prompt_dict: Dictionary containing all prompts.
            model: The chat model used for generating responses.
            memory: The memory component.
            get_model_output: Function to call the model and get output.
            subtask_manager: The subtask manager instance.
            tool_resolver: The tool resolver instance.
            call_specific_tool_func: Function to call a specific tool.
            intermediate_memory: Optional shared list for intermediate memory.
                If not provided, a new list is created.
        """
        self.name = name
        self.tmp_file_storage_dir = tmp_file_storage_dir
        self.prompt_dict = prompt_dict
        self.model = model
        self.memory = memory
        self._get_model_output = get_model_output
        self._subtask_manager = subtask_manager
        self._tool_resolver = tool_resolver
        self._call_specific_tool = call_specific_tool_func

        self.intermediate_memory: List[Msg] = intermediate_memory if intermediate_memory is not None else []
        self.report_path_based = self.name + datetime.now().strftime(
            "%y%m%d%H%M%S",
        )
        self.report_index = 1
        self.user_query: Optional[str] = None

    async def summarize_intermediate_results(self) -> ToolResponse:
        """Summarize the intermediate results into a report when a step
        in working plan is completed.

        Returns:
            ToolResponse:
                The summarized draft report.
        """
        if len(self.intermediate_memory) == 0:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=self.prompt_dict["no_result_hint"],
                    ),
                ],
            )

        if (
            self.intermediate_memory[-1].has_content_blocks("tool_use")
            and self.intermediate_memory[-1].get_content_blocks("tool_use")[0][
                "name"
            ]
            == self._tool_resolver.summarize_function
        ):
            blocks = await self._get_model_output(
                msgs=self.intermediate_memory
                + [
                    Msg(
                        "user",
                        self.prompt_dict["summarize_hint"].format_map(
                            {
                                "plan": self._subtask_manager.get_current_subtask().working_plan,
                            },
                        ),
                        role="user",
                    ),
                ],
                stream=self.model.stream,
            )
            self._subtask_manager.get_current_subtask().working_plan = blocks[0][
                "text"
            ]

        report_prefix = "#" * self._subtask_manager.get_depth()
        summarize_sys_prompt = self.prompt_dict[
            "summarize_sys_prompt"
        ].format_map(
            {"report_prefix": report_prefix},
        )

        tool_result = ""
        for item in self.intermediate_memory:
            if isinstance(item.content, str):
                tool_result += item.content + "\n"
            elif isinstance(item.content, list):
                for each in item.content:
                    if each["type"] == "tool_result":
                        tool_result += str(each) + "\n"
            else:
                logger.warning(
                    "Unknown content type: %s!",
                    type(item.content),
                )
                continue

        summarize_instruction = self.prompt_dict["summarize_inst"].format_map(
            {
                "objective": self._subtask_manager.get_root_subtask().objective,
                "knowledge_gaps": self._subtask_manager.get_root_subtask().knowledge_gaps,
                "working_plan": self._subtask_manager.get_current_subtask().working_plan,
                "tool_result": tool_result,
            },
        )

        blocks = await self._get_model_output(
            msgs=[
                Msg("system", summarize_sys_prompt, "system"),
                Msg("user", summarize_instruction, "user"),
            ],
            stream=self.model.stream,
        )
        intermediate_report = blocks[0]["text"]

        intermediate_report_path = os.path.join(
            self.tmp_file_storage_dir,
            f"{self.report_path_based}_"
            f"{self.user_query}_inprocess_report_{self.report_index}.md",
        )
        self.report_index += 1
        params = {
            "file_path": intermediate_report_path,
            "content": intermediate_report,
        }
        await self._call_specific_tool(
            func_name=self._tool_resolver.write_file_function,
            params=params,
        )
        logger.info(
            "Storing the intermediate findings: %s",
            intermediate_report,
        )

        if (
            self.intermediate_memory[-1].has_content_blocks("tool_use")
            and self.intermediate_memory[-1].get_content_blocks("tool_use")[0][
                "name"
            ]
            == self._tool_resolver.summarize_function
        ):
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=self.prompt_dict["update_report_hint"].format_map(
                            {
                                "intermediate_report": intermediate_report,
                                "report_path": intermediate_report_path,
                            },
                        ),
                    ),
                ],
            )
        else:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=self.prompt_dict["save_report_hint"].format_map(
                            {
                                "intermediate_report": intermediate_report,
                            },
                        ),
                    ),
                ],
            )

    async def _generate_deepresearch_report(
        self,
        checklist: str,
    ) -> Tuple[Msg, str]:
        """Collect and polish all draft reports into a final report.

        Args:
            checklist:
                The expected output items of the original task.

        Returns:
            A tuple of (write_report_tool_res_msg, detailed_report_path).
        """
        reporting_sys_prompt = self.prompt_dict["reporting_sys_prompt"]
        reporting_sys_prompt.format_map(
            {
                "original_task": self.user_query,
                "checklist": checklist,
            },
        )

        if self.report_index > 1:
            inprocess_report = ""
            for index in range(self.report_index):
                params = {
                    "file_path": os.path.join(
                        self.tmp_file_storage_dir,
                        f"{self.report_path_based}_"
                        f"{self.user_query}_inprocess_report_{index + 1}.md",
                    ),
                }
                _, read_draft_tool_res_msg = await self._call_specific_tool(
                    func_name=self._tool_resolver.read_file_function,
                    params=params,
                )
                inprocess_report += (
                    read_draft_tool_res_msg.content[0]["output"][0]["text"]
                    + "\n"
                )

            msgs = [
                Msg(
                    "system",
                    content=reporting_sys_prompt,
                    role="system",
                ),
                Msg(
                    "user",
                    content=f"Draft report:\n{inprocess_report}",
                    role="user",
                ),
            ]
        else:
            msgs = [
                Msg(
                    "system",
                    content=reporting_sys_prompt,
                    role="system",
                ),
            ] + self.intermediate_memory

        blocks = await self._get_model_output(
            msgs=msgs,
            stream=self.model.stream,
        )
        final_report_content = blocks[0]["text"]
        logger.info(
            "The final Report is generated: %s",
            final_report_content,
        )

        detailed_report_path = os.path.join(
            self.tmp_file_storage_dir,
            f"{self.report_path_based}_detailed_report.md",
        )

        params = {
            "file_path": detailed_report_path,
            "content": final_report_content,
        }
        _, write_report_tool_res_msg = await self._call_specific_tool(
            func_name=self._tool_resolver.write_file_function,
            params=params,
        )

        return write_report_tool_res_msg, detailed_report_path

    async def summarizing(self) -> Msg:
        """Generate a report based on the existing findings when the
        agent fails to solve the problem in the maximum iterations.

        Returns:
            A message containing the summarized result.
        """
        (
            summarized_content,
            _,
        ) = await self._generate_deepresearch_report(
            checklist=self._subtask_manager.get_root_subtask().knowledge_gaps,
        )
        summarize_result = Msg(
            name=self.name,
            role="assistant",
            content=json.dumps(
                summarized_content.content[0]["output"][0],
                indent=2,
                ensure_ascii=False,
            ),
        )
        await self.memory.add(summarize_result)
        return summarize_result

    async def reflect_failure(self) -> ToolResponse:
        """Reflect on the failure of the action and determine to rephrase
        the plan or deeper decompose the current step.

        Returns:
            ToolResponse:
                The reflection about plan rephrasing and subtask decomposition.
        """
        reflect_sys_prompt = self.prompt_dict["reflect_sys_prompt"]
        conversation_history = ""
        for msg in self.intermediate_memory:
            conversation_history += (
                json.dumps(
                    {"role": "user", "content": msg.content},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
        reflect_inst = self.prompt_dict["reflect_instruction"].format_map(
            {
                "conversation_history": conversation_history,
                "plan": self._subtask_manager.get_current_subtask().working_plan,
            },
        )
        try:
            reflection = await self._get_model_output(
                msgs=[
                    Msg("system", reflect_sys_prompt, "system"),
                    Msg("user", reflect_inst, "user"),
                ],
                format_template=ReflectFailure,
                stream=self.model.stream,
            )
            response = json.dumps(
                reflection,
                indent=2,
                ensure_ascii=False,
            )
        except Exception:
            reflection = {}
            response = self.prompt_dict["retry_hint"].format_map(
                {"state": "making the reflection"},
            )

        if reflection.get("rephrase_subtask", False) and reflection[
            "rephrase_subtask"
        ].get(
            "need_rephrase",
            False,
        ):
            self._subtask_manager.get_current_subtask().working_plan = reflection[
                "rephrase_subtask"
            ][
                "rephrased_plan"
            ]
        elif reflection.get("decompose_subtask", False) and reflection[
            "decompose_subtask"
        ].get(
            "need_decompose",
            False,
        ):
            if self._subtask_manager.get_depth() <= self._subtask_manager.max_depth:
                intermediate_report = (
                    await self.summarize_intermediate_results()
                )
                self._subtask_manager.add_subtask(
                    reflection["decompose_subtask"].get(
                        "failed_subtask",
                        None,
                    ),
                )
                return ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text=response,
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
                            text=self.prompt_dict["max_depth_hint"],
                        ),
                    ],
                )
        else:
            pass
        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text=response,
                ),
            ],
        )

    async def generate_response(
        self,
        response: str,
        finish_function_name: str,
        **_kwargs: Any,
    ) -> ToolResponse:
        """Generate a detailed report as a response.

        Besides, when calling this function, the reasoning-acting memory will
        be cleared, so your response should contain a brief summary of what
        you have done so far.

        Args:
            response:
                Your response to the user.
            finish_function_name:
                The name of the finish function.

        Returns:
            A ToolResponse containing the generated response.
        """
        checklist = self._subtask_manager.get_root_subtask().knowledge_gaps
        completed_subtask = self._subtask_manager.pop_subtask()

        if not self._subtask_manager.has_subtasks():
            (
                summarized_content,
                _,
            ) = await self._generate_deepresearch_report(
                checklist=checklist,
            )
            response_msg = Msg(
                name=self.name,
                role="assistant",
                content=json.dumps(
                    summarized_content.content[0]["output"][0],
                    indent=2,
                    ensure_ascii=False,
                ),
            )
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text="Successfully generated detailed report.",
                    ),
                ],
                metadata={
                    "success": True,
                    "response_msg": response_msg,
                },
                is_last=True,
            )
        else:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=self.prompt_dict[
                            "subtask_complete_hint"
                        ].format_map(
                            {
                                "cur_obj": completed_subtask.objective,
                                "next_obj": self._subtask_manager.get_current_subtask().objective,
                            },
                        ),
                    ),
                ],
                metadata={
                    "success": True,
                },
                is_last=True,
            )
