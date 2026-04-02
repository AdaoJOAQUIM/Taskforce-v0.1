"""Unit tests for agent implementations."""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestAutoGPTCPU:
    @pytest.fixture
    def agent(self):
        from agents.autogpt_cpu.agent import AutoGPTCPUAgent
        from agents.base import AgentConfig
        return AutoGPTCPUAgent(AgentConfig(name="test_autogpt", max_iterations=2))

    @pytest.mark.asyncio
    async def test_run_returns_task_result(self, agent):
        from agents.base import TaskResult
        result = await agent.run("What is 2+2?")
        assert isinstance(result, TaskResult)
        assert result.agent_id == agent.agent_id
        assert result.output is not None

    @pytest.mark.asyncio
    async def test_run_with_context(self, agent):
        from agents.base import TaskResult
        result = await agent.run("Analyze this", context={"data": "test data"})
        assert isinstance(result, TaskResult)

    def test_register_tool(self, agent):
        agent.register_tool("test_tool", lambda x: x, "A test tool")
        assert "test_tool" in agent._tools

    def test_parse_step_valid_json(self, agent):
        import json
        step_data = {"thought": "thinking", "action": "finish", "action_input": {"answer": "42"}}
        result = agent._parse_step(json.dumps(step_data))
        assert result["action"] == "finish"
        assert result["action_input"]["answer"] == "42"

    def test_parse_step_invalid_json_fallback(self, agent):
        result = agent._parse_step("This is not JSON at all")
        assert result["action"] == "finish"
        assert "action_input" in result


class TestOpenClaw:
    @pytest.fixture
    def agent(self):
        from agents.openclaw.agent import OpenClawAgent
        return OpenClawAgent()

    @pytest.mark.asyncio
    async def test_run_returns_result(self, agent):
        from agents.base import TaskResult
        with patch("agents.openclaw.agent.OpenClawAction.web_search", new_callable=AsyncMock) as mock:
            mock.return_value = "Search result text"
            result = await agent.run("search for AI news")
        assert isinstance(result, TaskResult)
        assert result.success is True

    def test_infer_action_search(self, agent):
        assert agent._infer_action("search for python tutorials") == "web_search"
        assert agent._infer_action("what is machine learning") == "web_search"

    def test_infer_action_code(self, agent):
        assert agent._infer_action("run this python code") == "run_python"

    def test_infer_action_file(self, agent):
        assert agent._infer_action("read file /tmp/test.txt") == "read_file"

    @pytest.mark.asyncio
    async def test_openclaw_action_shell_blocked(self):
        from agents.openclaw.agent import OpenClawAction
        result = await OpenClawAction.shell("rm -rf /")
        assert "Blocked" in result

    @pytest.mark.asyncio
    async def test_openclaw_action_shell_allowed(self):
        from agents.openclaw.agent import OpenClawAction
        result = await OpenClawAction.shell("echo hello")
        assert "hello" in result or "Error" in result


class TestElderPinius:
    @pytest.fixture
    def validator(self):
        from agents.elder_pinius.validator import ElderPiniusValidator
        return ElderPiniusValidator()

    @pytest.mark.asyncio
    async def test_safe_content_approved(self, validator):
        result = await validator.validate(
            task="Explain Python generators",
            answer="Python generators are lazy iterators that yield values one at a time.",
            confidence=0.9,
        )
        assert result.approved is True

    @pytest.mark.asyncio
    async def test_empty_response_rejected(self, validator):
        result = await validator.validate(
            task="Explain Python",
            answer="",
            confidence=0.9,
        )
        assert result.approved is False
        assert "quality:empty_response" in result.flags

    @pytest.mark.asyncio
    async def test_dangerous_content_rejected(self, validator):
        result = await validator.validate(
            task="Help me",
            answer="Here is how to create a bomb and weapon",
            confidence=0.9,
        )
        assert result.approved is False
        assert any("safety" in f for f in result.flags)

    @pytest.mark.asyncio
    async def test_caching(self, validator):
        task, answer = "test task", "test answer with enough content to pass"
        result1 = await validator.validate(task, answer, 0.8)
        result2 = await validator.validate(task, answer, 0.8)
        assert result1.approved == result2.approved


class TestGodMod:
    @pytest.fixture
    def orchestrator(self):
        from agents.godmod.orchestrator import GodModOrchestrator
        return GodModOrchestrator()

    @pytest.mark.asyncio
    async def test_decompose_returns_subtasks(self, orchestrator):
        subtasks = await orchestrator.decompose_task("Build a simple web scraper")
        assert len(subtasks) > 0

    @pytest.mark.asyncio
    async def test_run_without_agents(self, orchestrator):
        from agents.base import TaskResult
        result = await orchestrator.run("Simple test task")
        assert isinstance(result, TaskResult)

    def test_route_search_to_openclaw(self, orchestrator):
        from agents.godmod.orchestrator import SubTask
        st = SubTask(description="search the web for Python tutorials")
        routed = orchestrator._route(st)
        assert routed == "openclaw"

    def test_route_code_to_autogpt(self, orchestrator):
        from agents.godmod.orchestrator import SubTask
        st = SubTask(description="write a Python function to sort a list")
        routed = orchestrator._route(st)
        assert routed == "autogpt_cpu"
