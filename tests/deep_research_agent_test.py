# -*- coding: utf-8 -*-
"""Deep Research Agent unittests for MCP tool name detection."""
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from agentscope.mcp import StatefulClientBase
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg, TextBlock, ToolUseBlock
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.formatter import DashScopeChatFormatter
from agentscope.tool import Toolkit, view_text_file, write_text_file, ToolResponse
from examples.agent.deep_research_agent.utils import detect_mcp_tool_names


class MockModel(ChatModelBase):
    """Mock model class for testing."""

    def __init__(self) -> None:
        """Initialize the mock model."""
        super().__init__("test_model", stream=False)
        self.response_text = "Test response"

    async def __call__(
        self,
        _messages: list[dict],
        **kwargs: Any,
    ) -> ChatResponse:
        """Mock model call."""
        return ChatResponse(
            content=[TextBlock(type="text", text=self.response_text)],
        )


class MockStatefulClient(StatefulClientBase):
    """Mock MCP stateful client for testing."""

    def __init__(self, tool_names: list[str]) -> None:
        """Initialize mock client with given tool names."""
        super().__init__("test_mcp")
        self._tool_names = tool_names
        self.is_connected = True

    async def list_tools(self) -> list:
        """List mock tools."""
        from mcp.types import Tool

        tools = []
        for name in self._tool_names:
            tools.append(
                Tool(
                    name=name,
                    description=f"Test tool: {name}",
                    inputSchema={
                        "type": "object",
                        "properties": {},
                    },
                ),
            )
        return tools

    async def connect(self) -> None:
        """Mock connect."""
        self.is_connected = True

    async def close(self, ignore_errors: bool = True) -> None:
        """Mock close."""
        self.is_connected = False

    async def get_callable_function(
        self,
        func_name: str,
        wrap_tool_result: bool = True,
        execution_timeout: float | None = None,
    ) -> Any:
        """Get mock callable function."""
        from agentscope.mcp import MCPToolFunction
        from mcp.types import Tool

        tool = Tool(
            name=func_name,
            description=f"Mock tool: {func_name}",
            inputSchema={"type": "object", "properties": {}},
        )

        async def mock_func(**kwargs: Any) -> ToolResponse:
            return ToolResponse(
                content=[TextBlock(type="text", text=f"Mock result for {func_name}")],
            )

        mcp_func = MagicMock(spec=MCPToolFunction)
        mcp_func.name = func_name
        mcp_func.description = f"Mock tool: {func_name}"
        mcp_func.json_schema = {
            "type": "function",
            "function": {
                "name": func_name,
                "description": f"Mock tool: {func_name}",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        mcp_func.__call__ = mock_func
        return mcp_func


class ToolNameDetectionTest(IsolatedAsyncioTestCase):
    """Test class for MCP tool name detection logic."""

    def test_tool_name_detection_hyphen(self) -> None:
        """Test tool name detection with hyphenated names (tavily-search)."""
        all_tools = ["tavily-search", "tavily-extract"]
        search_tool, extract_tool = detect_mcp_tool_names(all_tools)

        self.assertEqual(search_tool, "tavily-search")
        self.assertEqual(extract_tool, "tavily-extract")

    def test_tool_name_detection_underscore(self) -> None:
        """Test tool name detection with underscore names (tavily_search)."""
        all_tools = ["tavily_search", "tavily_extract"]
        search_tool, extract_tool = detect_mcp_tool_names(all_tools)

        self.assertEqual(search_tool, "tavily_search")
        self.assertEqual(extract_tool, "tavily_extract")

    def test_tool_name_detection_no_prefix(self) -> None:
        """Test tool name detection without prefix (search, extract)."""
        all_tools = ["search", "extract", "other_tool"]
        search_tool, extract_tool = detect_mcp_tool_names(all_tools)

        self.assertEqual(search_tool, "search")
        self.assertEqual(extract_tool, "extract")

    def test_tool_name_detection_priority(self) -> None:
        """Test that tavily-prefixed tools are prioritized."""
        all_tools = ["search", "extract", "tavily_search", "tavily_extract"]
        search_tool, extract_tool = detect_mcp_tool_names(all_tools)

        self.assertEqual(search_tool, "tavily_search")
        self.assertEqual(extract_tool, "tavily_extract")

    def test_tool_name_override(self) -> None:
        """Test that user-provided tool names override auto-detection."""
        all_tools = ["tavily-search", "tavily-extract"]
        search_tool, extract_tool = detect_mcp_tool_names(
            all_tools,
            search_override="custom_search",
            extract_override="custom_extract",
        )

        self.assertEqual(search_tool, "custom_search")
        self.assertEqual(extract_tool, "custom_extract")

    def test_tool_name_detection_with_multiple_search_tools(self) -> None:
        """Test detection with multiple search tools (excluding Q&A variants)."""
        all_tools = ["tavily_search", "tavily_search_qna", "tavily_news_search", "tavily_extract"]
        search_tool, extract_tool = detect_mcp_tool_names(all_tools)

        self.assertEqual(search_tool, "tavily_search")
        self.assertNotEqual(search_tool, "tavily_search_qna")

    def test_hyphen_preferred_over_underscore(self) -> None:
        """Test that hyphenated names are preferred over underscore names."""
        all_tools = ["tavily_search", "tavily-search", "tavily_extract", "tavily-extract"]
        search_tool, extract_tool = detect_mcp_tool_names(all_tools)

        self.assertEqual(search_tool, "tavily-search")
        self.assertEqual(extract_tool, "tavily-extract")


class TruncateSearchResultTest(IsolatedAsyncioTestCase):
    """Test class for truncate_search_result utility function."""

    def test_truncate_with_valid_input(self) -> None:
        """Test truncation with valid input format."""
        from examples.agent.deep_research_agent.utils import truncate_search_result

        test_result = [
            {"text": "word " * 100, "url": "http://example.com/1"},
            {"text": "word " * 200, "url": "http://example.com/2"},
        ]

        truncated = truncate_search_result(test_result, max_tool_results_words=150)

        self.assertLessEqual(len(truncated[0]["text"].split()), 150)
        self.assertLessEqual(len(truncated[1]["text"].split()), 150)

    def test_truncate_with_non_list_input(self) -> None:
        """Test that non-list input is returned unchanged."""
        from examples.agent.deep_research_agent.utils import truncate_search_result

        self.assertEqual(truncate_search_result("not a list"), "not a list")
        self.assertEqual(truncate_search_result({"key": "value"}), {"key": "value"})

    def test_truncate_without_text_field(self) -> None:
        """Test that items without 'text' field are handled gracefully."""
        from examples.agent.deep_research_agent.utils import truncate_search_result

        test_result = [
            {"url": "http://example.com/1", "title": "Test 1"},
            {"text": "word " * 100, "url": "http://example.com/2"},
        ]

        truncated = truncate_search_result(test_result, max_tool_results_words=50)

        self.assertIn("url", truncated[0])
        self.assertIn("title", truncated[0])
        self.assertLessEqual(len(truncated[1]["text"].split()), 50)
