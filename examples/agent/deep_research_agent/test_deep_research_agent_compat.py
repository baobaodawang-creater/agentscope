# -*- coding: utf-8 -*-
"""Unit tests for DeepResearchAgent backward compatibility."""
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from deep_research_agent import DeepResearchAgent
from subtask_manager import SubTaskItem


class TestDeepResearchAgentBackwardCompatibility:
    """Test cases for DeepResearchAgent backward compatibility."""

    @pytest.fixture
    def mock_dependencies(self):
        """Create mock dependencies for DeepResearchAgent."""
        model = MagicMock()
        model.stream = False
        
        formatter = MagicMock()
        formatter.format = AsyncMock()
        
        memory = MagicMock()
        memory.add = AsyncMock()
        
        search_mcp_client = MagicMock()
        
        return {
            "model": model,
            "formatter": formatter,
            "memory": memory,
            "search_mcp_client": search_mcp_client,
        }

    @pytest.fixture
    def agent(self, mock_dependencies):
        """Create a DeepResearchAgent instance."""
        with patch.object(DeepResearchAgent, 'print', new_callable=AsyncMock):
            agent = DeepResearchAgent(
                name="TestAgent",
                model=mock_dependencies["model"],
                formatter=mock_dependencies["formatter"],
                memory=mock_dependencies["memory"],
                search_mcp_client=mock_dependencies["search_mcp_client"],
            )
            return agent

    def test_tool_name_properties(self, agent):
        """Test that tool name properties work correctly."""
        assert agent.search_function == "tavily-search"
        assert agent.extract_function == "tavily-extract"
        assert agent.read_file_function == "view_text_file"
        assert agent.write_file_function == "write_text_file"
        assert agent.summarize_function == "summarize_intermediate_results"

    def test_tool_name_properties_setter(self, agent):
        """Test that tool name properties can be modified."""
        agent.search_function = "custom-search"
        agent.extract_function = "custom-extract"
        
        assert agent.search_function == "custom-search"
        assert agent.extract_function == "custom-extract"
        
        assert agent._tool_resolver.search_function == "custom-search"
        assert agent._tool_resolver.extract_function == "custom-extract"

    def test_tool_resolver_sync(self, agent):
        """Test that agent and tool_resolver are in sync."""
        agent._tool_resolver.search_function = "new-search"
        
        assert agent.search_function == "new-search"

    def test_current_subtask_property(self, agent):
        """Test current_subtask property."""
        assert agent.current_subtask == []
        
        agent._subtask_manager.add_subtask("Test objective")
        
        assert len(agent.current_subtask) == 1
        assert agent.current_subtask[0].objective == "Test objective"
        assert agent._subtask_manager.current_subtask[0].objective == "Test objective"

    def test_current_subtask_setter(self, agent):
        """Test current_subtask setter."""
        custom_subtask = [SubTaskItem(objective="Custom")]
        
        agent.current_subtask = custom_subtask
        
        assert agent.current_subtask[0].objective == "Custom"
        assert agent._subtask_manager.current_subtask[0].objective == "Custom"

    def test_intermediate_memory_property(self, agent):
        """Test intermediate_memory property."""
        assert agent.intermediate_memory == []
        
        mock_msg = MagicMock()
        agent.intermediate_memory.append(mock_msg)
        
        assert len(agent.intermediate_memory) == 1
        assert agent._reflection_report_manager.intermediate_memory[0] == mock_msg
        assert agent._search_orchestrator.intermediate_memory[0] == mock_msg

    def test_intermediate_memory_setter(self, agent):
        """Test intermediate_memory setter."""
        mock_msg1 = MagicMock()
        mock_msg2 = MagicMock()
        
        agent.intermediate_memory = [mock_msg1, mock_msg2]
        
        assert len(agent._reflection_report_manager.intermediate_memory) == 2
        assert len(agent._search_orchestrator.intermediate_memory) == 2

    def test_report_path_based_property(self, agent):
        """Test report_path_based property."""
        original = agent.report_path_based
        
        agent.report_path_based = "custom_path"
        
        assert agent.report_path_based == "custom_path"
        assert agent._reflection_report_manager.report_path_based == "custom_path"

    def test_report_index_property(self, agent):
        """Test report_index property."""
        assert agent.report_index == 1
        
        agent.report_index = 5
        
        assert agent.report_index == 5
        assert agent._reflection_report_manager.report_index == 5

    def test_subtask_manager_methods_delegation(self, agent):
        """Test that subtask manager methods are accessible via _subtask_manager."""
        agent._subtask_manager.add_subtask("Root task")
        agent._subtask_manager.add_subtask("Sub task 1")
        
        assert agent._subtask_manager.get_depth() == 2
        assert agent._subtask_manager.has_subtasks() is True
        
        current = agent._subtask_manager.get_current_subtask()
        assert current.objective == "Sub task 1"
        
        root = agent._subtask_manager.get_root_subtask()
        assert root.objective == "Root task"
        
        popped = agent._subtask_manager.pop_subtask()
        assert popped.objective == "Sub task 1"
        assert agent._subtask_manager.get_depth() == 1
        
        agent._subtask_manager.clear_subtasks()
        assert agent._subtask_manager.has_subtasks() is False

    def test_user_query_attribute(self, agent):
        """Test user_query attribute is accessible."""
        agent.user_query = "Test query"
        
        assert agent.user_query == "Test query"
        assert agent._reflection_report_manager.user_query is None
        
        agent._reflection_report_manager.user_query = "Synced query"
        assert agent._reflection_report_manager.user_query == "Synced query"

    def test_max_depth_attribute(self, agent):
        """Test max_depth attribute."""
        assert agent.max_depth == 3
        
        agent.max_depth = 5
        assert agent.max_depth == 5

    def test_max_tool_results_words_attribute(self, agent):
        """Test max_tool_results_words attribute."""
        assert agent.max_tool_results_words == 10000
        
        agent.max_tool_results_words = 5000
        assert agent.max_tool_results_words == 5000

    def test_tmp_file_storage_dir_attribute(self, agent):
        """Test tmp_file_storage_dir attribute."""
        assert agent.tmp_file_storage_dir == "tmp"
        
        agent.tmp_file_storage_dir = "/custom/tmp"
        assert agent.tmp_file_storage_dir == "/custom/tmp"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
