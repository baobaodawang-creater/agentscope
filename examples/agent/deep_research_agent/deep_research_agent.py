# -*- coding: utf-8 -*-
"""Deep Research Agent"""
# pylint: disable=too-many-lines, no-name-in-module
import os
import json

from typing import Type, Optional, Any, Tuple, List
from datetime import datetime
from copy import deepcopy
from pydantic import BaseModel

from utils import (
    load_prompt_dict,
    get_dynamic_tool_call_json,
    get_structure_output,
)

from agentscope import logger, setup_logger
from agentscope.mcp import StatefulClientBase
from agentscope.agent import ReActAgent
from agentscope.model import ChatModelBase
from agentscope.formatter import FormatterBase
from agentscope.memory import MemoryBase
from agentscope.tool import (
    ToolResponse,
    view_text_file,
    write_text_file,
)
from agentscope.message import (
    Msg,
    ToolUseBlock,
    TextBlock,
    ToolResultBlock,
)

from tool_resolver import ToolResolver
from subtask_manager import SubtaskManager, SubTaskItem
from search_orchestrator import SearchOrchestrator
from reflection_report import ReflectionReportManager


_DEEP_RESEARCH_AGENT_DEFAULT_SYS_PROMPT = "You're a helpful assistant."

_LOG_DIR = os.path.join(os.path.dirname(__file__), "log")
_LOG_PATH = os.path.join(
    _LOG_DIR,
    f"log_{datetime.now().strftime('%y%m%d%H%M%S')}.md",
)
os.makedirs(_LOG_DIR, exist_ok=True)
setup_logger(level="INFO", filepath=_LOG_PATH)


class DeepResearchAgent(ReActAgent):
    """
    Deep Research Agent for sophisticated research tasks.

    Example:
        .. code-block:: python

        agent = DeepResearchAgent(
            name="Friday",
            sys_prompt="You are a helpful assistant named Friday.",
            model=my_chat_model,
            formatter=my_chat_formatter,
            memory=InMemoryMemory(),
            search_mcp_client=my_tavily_search_client,
            tmp_file_storage_dir=agent_working_dir,
        )
        response = await agent(
            Msg(
                name="user",
                content="Please give me a survey of the LLM-empowered agent.",
                role="user"
            )
        )
        ```
    """

    def __init__(
        self,
        name: str,
        model: ChatModelBase,
        formatter: FormatterBase,
        memory: MemoryBase,
        search_mcp_client: StatefulClientBase,
        sys_prompt: str = _DEEP_RESEARCH_AGENT_DEFAULT_SYS_PROMPT,
        max_iters: int = 30,
        max_depth: int = 3,
        max_tool_results_words: int = 10000,
        tmp_file_storage_dir: str = "tmp",
    ) -> None:
        """Initialize the Deep Research Agent.

        Args:
            name (str):
                The unique identifier name for the agent instance.
            model (ChatModelBase):
                The chat model used for generating responses and reasoning.
            formatter (FormatterBase):
                The formatter used to convert messages into the required
                format for the model API.
            memory (MemoryBase):
                The memory component used to store and retrieve dialogue
                history.
            search_mcp_client (StatefulClientBase):
                The mcp client used to provide the tools for deep search.
            sys_prompt (str, optional):
                The system prompt that defines the agent's behavior
                and personality.
                Defaults to _DEEP_RESEARCH_AGENT_DEFAULT_SYS_PROMPT.
            max_iters (int, optional):
                The maximum number of reasoning-acting loop iterations.
                Defaults to 30.
            max_depth (int, optional):
                The maximum depth of query expansion during deep searching.
                Defaults to 3.
            max_tool_results_words (int, optional):
                The maximum number of words to keep from a tool's output before
                truncation to fit the model's context.
                Defaults to 10000.
            tmp_file_storage_dir (str, optional):
                The storage dir for generated files.
                Default to 'tmp'
        Returns:
            None
        """
        self.prompt_dict = load_prompt_dict()

        add_note = self.prompt_dict["add_note"].format_map(
            {"finish_function_name": f"`{self.finish_function_name}`"},
        )
        tool_use_rule = self.prompt_dict["tool_use_rule"].format_map(
            {"tmp_file_storage_dir": tmp_file_storage_dir},
        )
        sys_prompt = f"{sys_prompt}\n{add_note}\n{tool_use_rule}"

        super().__init__(
            name=name,
            sys_prompt=sys_prompt,
            model=model,
            formatter=formatter,
            memory=memory,
            max_iters=max_iters,
        )
        self.max_depth = max_depth
        self.max_tool_results_words = max_tool_results_words
        self.memory = memory
        self.tmp_file_storage_dir = tmp_file_storage_dir

        self.toolkit.register_tool_function(view_text_file)
        self.toolkit.register_tool_function(write_text_file)
        self._search_mcp_client = search_mcp_client
        self._mcp_initialized = False

        self._tool_resolver = ToolResolver()

        self._subtask_manager = SubtaskManager(
            max_depth=self.max_depth,
            prompt_dict=self.prompt_dict,
            model=self.model,
            get_model_output=self.get_model_output,
        )

        self._intermediate_memory: List[Msg] = []

        self._search_orchestrator = SearchOrchestrator(
            max_depth=self.max_depth,
            max_tool_results_words=self.max_tool_results_words,
            prompt_dict=self.prompt_dict,
            model=self.model,
            toolkit=self.toolkit,
            get_model_output=self.get_model_output,
            print_func=self.print,
            summarize_intermediate_results_func=self.summarize_intermediate_results,
            subtask_manager=self._subtask_manager,
            tool_resolver=self._tool_resolver,
            intermediate_memory=self._intermediate_memory,
        )

        self._reflection_report_manager = ReflectionReportManager(
            name=self.name,
            tmp_file_storage_dir=self.tmp_file_storage_dir,
            prompt_dict=self.prompt_dict,
            model=self.model,
            memory=self.memory,
            get_model_output=self.get_model_output,
            subtask_manager=self._subtask_manager,
            tool_resolver=self._tool_resolver,
            call_specific_tool_func=self.call_specific_tool,
            intermediate_memory=self._intermediate_memory,
        )

        self._required_structured_model = None
        self.user_query = None

        self.toolkit.register_tool_function(self.generate_response)
        self.toolkit.register_tool_function(self.reflect_failure)
        self.toolkit.register_tool_function(
            self.summarize_intermediate_results,
        )

    @property
    def search_function(self) -> str:
        """Get the search tool name."""
        return self._tool_resolver.search_function

    @search_function.setter
    def search_function(self, value: str) -> None:
        """Set the search tool name."""
        self._tool_resolver.search_function = value

    @property
    def extract_function(self) -> str:
        """Get the extract tool name."""
        return self._tool_resolver.extract_function

    @extract_function.setter
    def extract_function(self, value: str) -> None:
        """Set the extract tool name."""
        self._tool_resolver.extract_function = value

    @property
    def read_file_function(self) -> str:
        """Get the read file tool name."""
        return self._tool_resolver.read_file_function

    @read_file_function.setter
    def read_file_function(self, value: str) -> None:
        """Set the read file tool name."""
        self._tool_resolver.read_file_function = value

    @property
    def write_file_function(self) -> str:
        """Get the write file tool name."""
        return self._tool_resolver.write_file_function

    @write_file_function.setter
    def write_file_function(self, value: str) -> None:
        """Set the write file tool name."""
        self._tool_resolver.write_file_function = value

    @property
    def summarize_function(self) -> str:
        """Get the summarize tool name."""
        return self._tool_resolver.summarize_function

    @summarize_function.setter
    def summarize_function(self, value: str) -> None:
        """Set the summarize tool name."""
        self._tool_resolver.summarize_function = value

    @property
    def current_subtask(self) -> List[SubTaskItem]:
        """Get the current subtask list."""
        return self._subtask_manager.current_subtask

    @current_subtask.setter
    def current_subtask(self, value: List[SubTaskItem]) -> None:
        """Set the current subtask list."""
        self._subtask_manager.current_subtask = value

    @property
    def intermediate_memory(self) -> List[Msg]:
        """Get the intermediate memory list."""
        return self._intermediate_memory

    @intermediate_memory.setter
    def intermediate_memory(self, value: List[Msg]) -> None:
        """Set the intermediate memory list."""
        self._intermediate_memory = value
        self._reflection_report_manager.intermediate_memory = value
        self._search_orchestrator.intermediate_memory = value

    @property
    def report_path_based(self) -> str:
        """Get the report path base."""
        return self._reflection_report_manager.report_path_based

    @report_path_based.setter
    def report_path_based(self, value: str) -> None:
        """Set the report path base."""
        self._reflection_report_manager.report_path_based = value

    @property
    def report_index(self) -> int:
        """Get the report index."""
        return self._reflection_report_manager.report_index

    @report_index.setter
    def report_index(self, value: int) -> None:
        """Set the report index."""
        self._reflection_report_manager.report_index = value

    async def _ensure_mcp_initialized(self) -> None:
        """Ensure MCP client is properly initialized.

        This method registers MCP tools if not already done.
        """
        if not self._mcp_initialized:
            await self.toolkit.register_mcp_client(self._search_mcp_client)
            self._mcp_initialized = True

    async def reply(
        self,
        msg: Msg | list[Msg] | None = None,
        structured_model: Type[BaseModel] | None = None,
    ) -> Msg:
        """The reply method of the agent."""
        await self._ensure_mcp_initialized()
        if isinstance(msg, list):
            if len(msg) == 0:
                raise ValueError("Message list cannot be empty")
            current_msg = msg[-1]
        else:
            current_msg = msg

        self.user_query = current_msg.get_text_content()
        self._reflection_report_manager.user_query = self.user_query
        self._subtask_manager.add_subtask(self.user_query)

        await self.decompose_and_expand_subtask()
        current_msg.content += (
            f"\nExpected Output:\n{self._subtask_manager.get_root_subtask().knowledge_gaps}"
        )

        await self.memory.add(current_msg)

        if structured_model:
            self._required_structured_model = structured_model
            self.toolkit.set_extended_model(
                self.finish_function_name,
                structured_model,
            )

        for _ in range(self.max_iters):
            if not self._subtask_manager.get_current_subtask().working_plan:
                await self.decompose_and_expand_subtask()

            cur_plan = self._subtask_manager.get_current_subtask().working_plan
            cur_know_gap = self._subtask_manager.get_current_subtask().knowledge_gaps
            reasoning_prompt = self.prompt_dict["reasoning_prompt"].format_map(
                {
                    "objective": self._subtask_manager.get_current_subtask().objective,
                    "plan": cur_plan
                    if cur_plan
                    else "There is no working plan now.",
                    "knowledge_gap": f"## Knowledge Gaps:\n {cur_know_gap}"
                    if cur_know_gap
                    else "",
                    "depth": self._subtask_manager.get_depth(),
                },
            )
            reasoning_prompt_msg = Msg(
                "user",
                content=[
                    TextBlock(
                        type="text",
                        text=reasoning_prompt,
                    ),
                ],
                role="user",
            )
            self.intermediate_memory.append(reasoning_prompt_msg)

            backup_memory = deepcopy(self.memory)
            await self.memory.add(self.intermediate_memory)
            msg_reasoning = await self._reasoning()
            self.memory = backup_memory

            for tool_call in msg_reasoning.get_content_blocks("tool_use"):
                self.intermediate_memory.append(
                    Msg(
                        self.name,
                        content=[tool_call],
                        role="assistant",
                    ),
                )
                msg_response = await self._acting(tool_call)
                if msg_response:
                    await self.memory.add(msg_response)
                    self._subtask_manager.clear_subtasks()
                    return msg_response

        return await self._summarizing()

    async def _acting(self, tool_call: ToolUseBlock) -> Msg | None:
        """
        Execute a tool call and process its response with browser-specific
        handling.

        Args:
            tool_call (ToolUseBlock):
                The tool use block containing the tool name, parameters,
                and unique identifier for execution.
        Returns:
            Msg | None:
                Returns a response message if the finish function is called
                successfully, otherwise returns None to continue the
                reasoning-acting loop.
        """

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
        update_memory = False
        intermediate_report = ""
        chunk = ""
        try:
            tool_res = await self.toolkit.call_tool_function(tool_call)

            async for chunk in tool_res:
                tool_res_msg.content[0][
                    "output"
                ] = chunk.content

                if (
                    tool_call["name"] != self.finish_function_name
                    or tool_call["name"] == self.finish_function_name
                    and not chunk.metadata.get("success")
                ):
                    await self.print(tool_res_msg, chunk.is_last)

                if tool_call[
                    "name"
                ] == self.finish_function_name and chunk.metadata.get(
                    "success",
                    True,
                ):
                    if not self._subtask_manager.has_subtasks():
                        return chunk.metadata.get("response_msg")

                elif tool_call["name"] == self.summarize_function:
                    self.intermediate_memory = []
                    await self.memory.add(
                        Msg(
                            "assistant",
                            [
                                TextBlock(
                                    type="text",
                                    text=chunk.content[0]["text"],
                                ),
                            ],
                            "assistant",
                        ),
                    )

                elif self._tool_resolver.is_search_or_extract_tool(tool_call["name"]):
                    tool_res_msg.content[0]["output"] = self._search_orchestrator.truncate_search_result(
                        tool_res_msg.content[0]["output"],
                    )

                if isinstance(chunk.metadata, dict) and chunk.metadata.get(
                    "update_memory",
                ):
                    update_memory = True
                    intermediate_report = chunk.metadata.get(
                        "intermediate_report",
                    )
            return None

        finally:
            if not self._tool_resolver.is_summarize_tool(tool_call["name"]):
                self.intermediate_memory.append(tool_res_msg)

            if self._tool_resolver.is_search_tool(tool_call["name"]):
                extract_res = await self._search_orchestrator.follow_up(
                    chunk.content, tool_call
                )
                if isinstance(
                    extract_res.metadata,
                    dict,
                ) and extract_res.metadata.get("update_memory"):
                    self.intermediate_memory = []
                    await self.memory.add(
                        Msg(
                            "assistant",
                            content=[
                                TextBlock(
                                    type="text",
                                    text=extract_res.metadata.get(
                                        "intermediate_report",
                                    ).content[0]["text"],
                                ),
                            ],
                            role="assistant",
                        ),
                    )

            if update_memory:
                self.intermediate_memory = []
                await self.memory.add(
                    Msg(
                        "assistant",
                        content=[
                            TextBlock(
                                type="text",
                                text=intermediate_report.content[0]["text"],
                            ),
                        ],
                        role="assistant",
                    ),
                )

    async def get_model_output(
        self,
        msgs: list,
        format_template: Type[BaseModel] = None,
        stream: bool = True,
    ) -> Any:
        """
        Call the model and get output with or without a structured format.

        Args:
            msgs (list): A list of messages.
            format_template (BaseModel): structured format.
            stream (bool): stream-style output.
        """
        blocks = None
        if format_template:
            res = await self.model(
                await self.formatter.format(msgs=msgs),
                tools=get_dynamic_tool_call_json(
                    format_template,
                ),
            )

            if stream:
                async for content_chunk in res:
                    blocks = content_chunk.content
            else:
                blocks = res.content

            return get_structure_output(blocks)
        else:
            res = await self.model(
                await self.formatter.format(msgs=msgs),
            )

            if stream:
                async for content_chunk in res:
                    blocks = content_chunk.content
            else:
                blocks = res.content
            return blocks

    async def call_specific_tool(
        self,
        func_name: str,
        params: dict = None,
    ) -> Tuple[Msg, Msg]:
        """
        Call the specific tool in toolkit.

        Args:
            func_name (str): name of the tool.
            params (dict): input parameters of the tool.
        """
        return await self._search_orchestrator.call_specific_tool(func_name, params)

    async def decompose_and_expand_subtask(self) -> ToolResponse:
        """Identify the knowledge gaps of the current subtask and generate a
        working plan by subtask decomposition. The working plan includes
        necessary steps for task completion and expanded steps.

        Returns:
            ToolResponse:
                The knowledge gaps and working plan of the current subtask
                in JSON format.
        """
        return await self._subtask_manager.decompose_and_expand_subtask()

    async def summarize_intermediate_results(self) -> ToolResponse:
        """Summarize the intermediate results into a report when a step
        in working plan is completed.

        Returns:
            ToolResponse:
                The summarized draft report.
        """
        return await self._reflection_report_manager.summarize_intermediate_results()

    async def _summarizing(self) -> Msg:
        """Generate a report based on the exsisting findings when the
        agent fails to solve the problem in the maximum iterations."""
        return await self._reflection_report_manager.summarizing()

    async def reflect_failure(self) -> ToolResponse:
        """Reflect on the failure of the action and determine to rephrase
        the plan or deeper decompose the current step.

        Returns:
            ToolResponse:
                The reflection about plan rephrasing and subtask decomposition.
        """
        return await self._reflection_report_manager.reflect_failure()

    async def generate_response(
        self,
        response: str,
        **_kwargs: Any,
    ) -> ToolResponse:
        """Generate a detailed report as a response.

        Besides, when calling this function, the reasoning-acting memory will
        be cleared, so your response should contain a brief summary of what
        you have done so far.

        Args:
            response (`str`):
                Your response to the user.
        """
        return await self._reflection_report_manager.generate_response(
            response=response,
            finish_function_name=self.finish_function_name,
            **_kwargs,
        )
