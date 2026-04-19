# -*- coding: utf-8 -*-
"""Unit tests for SubtaskManager."""
import pytest
from unittest.mock import AsyncMock, MagicMock
from subtask_manager import SubtaskManager, SubTaskItem


class TestSubTaskItem:
    """Test cases for SubTaskItem class."""

    def test_creation_with_minimal_args(self):
        """Test creating SubTaskItem with only objective."""
        item = SubTaskItem(objective="Test objective")
        
        assert item.objective == "Test objective"
        assert item.working_plan is None
        assert item.knowledge_gaps is None

    def test_creation_with_all_args(self):
        """Test creating SubTaskItem with all arguments."""
        item = SubTaskItem(
            objective="Test objective",
            working_plan="Step 1: Do A\nStep 2: Do B",
            knowledge_gaps="- [ ] What is A?\n- [ ] What is B?",
        )
        
        assert item.objective == "Test objective"
        assert item.working_plan == "Step 1: Do A\nStep 2: Do B"
        assert item.knowledge_gaps == "- [ ] What is A?\n- [ ] What is B?"


class TestSubtaskManager:
    """Test cases for SubtaskManager class."""

    @pytest.fixture
    def mock_model(self):
        """Create a mock model."""
        model = MagicMock()
        model.stream = False
        return model

    @pytest.fixture
    def prompt_dict(self):
        """Create a sample prompt dictionary."""
        return {
            "decompose_sys_prompt": "Decompose the task",
            "previous_plan_inst": "Previous: {previous_plan}\nCurrent: {objective}",
            "max_depth_hint": "Max depth reached",
            "retry_hint": "Retry: {state}",
        }

    @pytest.fixture
    def manager(self, mock_model, prompt_dict):
        """Create a SubtaskManager instance."""
        get_model_output = AsyncMock()
        return SubtaskManager(
            max_depth=3,
            prompt_dict=prompt_dict,
            model=mock_model,
            get_model_output=get_model_output,
        )

    def test_initialization(self, manager):
        """Test that SubtaskManager is properly initialized."""
        assert manager.max_depth == 3
        assert manager.current_subtask == []

    def test_add_subtask(self, manager):
        """Test adding subtasks."""
        manager.add_subtask("First subtask")
        
        assert len(manager.current_subtask) == 1
        assert manager.current_subtask[0].objective == "First subtask"

        manager.add_subtask("Second subtask")
        
        assert len(manager.current_subtask) == 2
        assert manager.current_subtask[1].objective == "Second subtask"

    def test_pop_subtask(self, manager):
        """Test popping subtasks."""
        manager.add_subtask("First")
        manager.add_subtask("Second")
        
        popped = manager.pop_subtask()
        
        assert popped.objective == "Second"
        assert len(manager.current_subtask) == 1
        assert manager.current_subtask[0].objective == "First"

    def test_get_current_subtask(self, manager):
        """Test getting current (last) subtask."""
        manager.add_subtask("First")
        manager.add_subtask("Second")
        
        current = manager.get_current_subtask()
        
        assert current.objective == "Second"

    def test_get_root_subtask(self, manager):
        """Test getting root (first) subtask."""
        manager.add_subtask("First")
        manager.add_subtask("Second")
        
        root = manager.get_root_subtask()
        
        assert root.objective == "First"

    def test_get_depth(self, manager):
        """Test getting current depth."""
        assert manager.get_depth() == 0
        
        manager.add_subtask("First")
        assert manager.get_depth() == 1
        
        manager.add_subtask("Second")
        assert manager.get_depth() == 2

    def test_has_subtasks(self, manager):
        """Test checking if there are subtasks."""
        assert manager.has_subtasks() is False
        
        manager.add_subtask("First")
        assert manager.has_subtasks() is True

    def test_clear_subtasks(self, manager):
        """Test clearing all subtasks."""
        manager.add_subtask("First")
        manager.add_subtask("Second")
        
        manager.clear_subtasks()
        
        assert manager.has_subtasks() is False
        assert manager.get_depth() == 0

    @pytest.mark.asyncio
    async def test_decompose_and_expand_subtask_within_depth(self, manager):
        """Test decomposing subtask when within max depth."""
        manager.add_subtask("Test objective")
        
        manager._get_model_output.return_value = {
            "knowledge_gaps": "- [ ] Gap 1\n- [ ] Gap 2",
            "working_plan": "1. Do A\n2. Do B",
        }
        
        result = await manager.decompose_and_expand_subtask()
        
        assert manager.get_current_subtask().knowledge_gaps == "- [ ] Gap 1\n- [ ] Gap 2"
        assert manager.get_current_subtask().working_plan == "1. Do A\n2. Do B"

    @pytest.mark.asyncio
    async def test_decompose_and_expand_subtask_max_depth(self, manager):
        """Test that decomposition stops at max depth."""
        manager.max_depth = 1
        manager.add_subtask("First")
        manager.add_subtask("Second")
        
        result = await manager.decompose_and_expand_subtask()
        
        content_text = result.content[0]["text"]
        assert "max_depth_hint" in manager.prompt_dict
        assert manager.get_current_subtask().knowledge_gaps is None
        assert manager.get_current_subtask().working_plan is None

    @pytest.mark.asyncio
    async def test_decompose_and_expand_subtask_exception_handling(self, manager):
        """Test exception handling during decomposition."""
        manager.add_subtask("Test objective")
        
        manager._get_model_output.side_effect = Exception("Model error")
        
        result = await manager.decompose_and_expand_subtask()
        
        assert manager.get_current_subtask().knowledge_gaps is None
        assert manager.get_current_subtask().working_plan is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
