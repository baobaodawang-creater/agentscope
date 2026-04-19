# -*- coding: utf-8 -*-
"""Unit tests for ToolResolver."""
import pytest
from tool_resolver import ToolResolver


class TestToolResolver:
    """Test cases for ToolResolver class."""

    def test_default_values(self):
        """Test default tool name values."""
        resolver = ToolResolver()
        
        assert resolver.search_function == "tavily-search"
        assert resolver.extract_function == "tavily-extract"
        assert resolver.read_file_function == "view_text_file"
        assert resolver.write_file_function == "write_text_file"
        assert resolver.summarize_function == "summarize_intermediate_results"

    def test_custom_values(self):
        """Test custom tool name values."""
        resolver = ToolResolver(
            search_function="custom-search",
            extract_function="custom-extract",
            read_file_function="custom-read",
            write_file_function="custom-write",
            summarize_function="custom-summarize",
        )
        
        assert resolver.search_function == "custom-search"
        assert resolver.extract_function == "custom-extract"
        assert resolver.read_file_function == "custom-read"
        assert resolver.write_file_function == "custom-write"
        assert resolver.summarize_function == "custom-summarize"

    def test_is_search_tool(self):
        """Test is_search_tool method."""
        resolver = ToolResolver()
        
        assert resolver.is_search_tool("tavily-search") is True
        assert resolver.is_search_tool("tavily-extract") is False
        assert resolver.is_search_tool("other") is False

    def test_is_extract_tool(self):
        """Test is_extract_tool method."""
        resolver = ToolResolver()
        
        assert resolver.is_extract_tool("tavily-extract") is True
        assert resolver.is_extract_tool("tavily-search") is False
        assert resolver.is_extract_tool("other") is False

    def test_is_summarize_tool(self):
        """Test is_summarize_tool method."""
        resolver = ToolResolver()
        
        assert resolver.is_summarize_tool("summarize_intermediate_results") is True
        assert resolver.is_summarize_tool("tavily-search") is False
        assert resolver.is_summarize_tool("other") is False

    def test_is_read_file_tool(self):
        """Test is_read_file_tool method."""
        resolver = ToolResolver()
        
        assert resolver.is_read_file_tool("view_text_file") is True
        assert resolver.is_read_file_tool("write_text_file") is False
        assert resolver.is_read_file_tool("other") is False

    def test_is_write_file_tool(self):
        """Test is_write_file_tool method."""
        resolver = ToolResolver()
        
        assert resolver.is_write_file_tool("write_text_file") is True
        assert resolver.is_write_file_tool("view_text_file") is False
        assert resolver.is_write_file_tool("other") is False

    def test_is_search_or_extract_tool(self):
        """Test is_search_or_extract_tool method."""
        resolver = ToolResolver()
        
        assert resolver.is_search_or_extract_tool("tavily-search") is True
        assert resolver.is_search_or_extract_tool("tavily-extract") is True
        assert resolver.is_search_or_extract_tool("view_text_file") is False
        assert resolver.is_search_or_extract_tool("other") is False

    def test_custom_search_tool_detection(self):
        """Test that custom search tool names are correctly detected."""
        resolver = ToolResolver(search_function="google-search")
        
        assert resolver.is_search_tool("google-search") is True
        assert resolver.is_search_tool("tavily-search") is False
        assert resolver.is_search_or_extract_tool("google-search") is True

    def test_setters(self):
        """Test that tool names can be modified after initialization."""
        resolver = ToolResolver()
        
        resolver.search_function = "new-search"
        resolver.extract_function = "new-extract"
        
        assert resolver.search_function == "new-search"
        assert resolver.extract_function == "new-extract"
        assert resolver.is_search_tool("new-search") is True
        assert resolver.is_extract_tool("new-extract") is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
