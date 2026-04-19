# -*- coding: utf-8 -*-
"""Tool name resolver for deep research agent."""
from typing import Optional


class ToolResolver:
    """Tool name resolver for deep research agent.

    This class centralizes tool name definitions and provides utility methods
    for tool name detection and resolution.
    """

    SEARCH_FUNCTION = "tavily-search"
    EXTRACT_FUNCTION = "tavily-extract"
    READ_FILE_FUNCTION = "view_text_file"
    WRITE_FILE_FUNCTION = "write_text_file"
    SUMMARIZE_FUNCTION = "summarize_intermediate_results"

    def __init__(
        self,
        search_function: Optional[str] = None,
        extract_function: Optional[str] = None,
        read_file_function: Optional[str] = None,
        write_file_function: Optional[str] = None,
        summarize_function: Optional[str] = None,
    ) -> None:
        """Initialize the tool resolver.

        Args:
            search_function: Name of the search tool. Defaults to SEARCH_FUNCTION.
            extract_function: Name of the extract tool. Defaults to EXTRACT_FUNCTION.
            read_file_function: Name of the read file tool. Defaults to READ_FILE_FUNCTION.
            write_file_function: Name of the write file tool. Defaults to WRITE_FILE_FUNCTION.
            summarize_function: Name of the summarize tool. Defaults to SUMMARIZE_FUNCTION.
        """
        self.search_function = search_function or self.SEARCH_FUNCTION
        self.extract_function = extract_function or self.EXTRACT_FUNCTION
        self.read_file_function = read_file_function or self.READ_FILE_FUNCTION
        self.write_file_function = write_file_function or self.WRITE_FILE_FUNCTION
        self.summarize_function = summarize_function or self.SUMMARIZE_FUNCTION

    def is_search_tool(self, tool_name: str) -> bool:
        """Check if the tool is a search tool.

        Args:
            tool_name: The name of the tool to check.

        Returns:
            True if the tool is a search tool, False otherwise.
        """
        return tool_name == self.search_function

    def is_extract_tool(self, tool_name: str) -> bool:
        """Check if the tool is an extract tool.

        Args:
            tool_name: The name of the tool to check.

        Returns:
            True if the tool is an extract tool, False otherwise.
        """
        return tool_name == self.extract_function

    def is_summarize_tool(self, tool_name: str) -> bool:
        """Check if the tool is a summarize tool.

        Args:
            tool_name: The name of the tool to check.

        Returns:
            True if the tool is a summarize tool, False otherwise.
        """
        return tool_name == self.summarize_function

    def is_read_file_tool(self, tool_name: str) -> bool:
        """Check if the tool is a read file tool.

        Args:
            tool_name: The name of the tool to check.

        Returns:
            True if the tool is a read file tool, False otherwise.
        """
        return tool_name == self.read_file_function

    def is_write_file_tool(self, tool_name: str) -> bool:
        """Check if the tool is a write file tool.

        Args:
            tool_name: The name of the tool to check.

        Returns:
            True if the tool is a write file tool, False otherwise.
        """
        return tool_name == self.write_file_function

    def is_search_or_extract_tool(self, tool_name: str) -> bool:
        """Check if the tool is a search or extract tool.

        Args:
            tool_name: The name of the tool to check.

        Returns:
            True if the tool is a search or extract tool, False otherwise.
        """
        return self.is_search_tool(tool_name) or self.is_extract_tool(tool_name)
