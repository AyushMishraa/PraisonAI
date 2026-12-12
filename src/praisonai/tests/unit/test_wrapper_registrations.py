from importlib.metadata import EntryPoint
from unittest import TestCase
from unittest.mock import patch


class ExampleAdapter:
    supported_extensions = ["acmedoc", "txt"]

    def __init__(self, **kwargs):
        self.options = kwargs


class TestAdapterDiscovery(TestCase):
    def test_discovery_through_wrapper_setup(self):
        from contextlib import ExitStack

        from praisonai import adapters
        from praisonaiagents.knowledge.readers import ReaderRegistry
        from praisonaiagents.knowledge.rerankers import RerankerRegistry
        from praisonaiagents.knowledge.retrieval import RetrieverRegistry
        from praisonaiagents.knowledge.vector_store import VectorStoreRegistry

        def installed_entry_points(group):
            return [
                EntryPoint("broken", "missing_adapter:Adapter", group),
                EntryPoint("acme", f"{__name__}:ExampleAdapter", group),
                EntryPoint("text", f"{__name__}:ExampleAdapter", group),
            ]

        with ExitStack() as stack:
            for registry in (ReaderRegistry, RerankerRegistry, RetrieverRegistry, VectorStoreRegistry):
                stack.enter_context(patch.object(registry, "_instance", None))
            stack.enter_context(patch.object(adapters, "_defaults_registered", False))
            stack.enter_context(patch("importlib.metadata.entry_points", side_effect=installed_entry_points))
            stack.enter_context(patch(
                "praisonai.adapters.vector_stores.is_available",
                side_effect=lambda name: name == "chromadb",
            ))

            vector_stores = VectorStoreRegistry()
            vector_stores.register("chroma", ExampleAdapter)
            adapters.register_default_adapters()
            readers = ReaderRegistry()
            self.assertIsInstance(readers.get_for_source("handbook.acmedoc"), ExampleAdapter)
            self.assertNotIsInstance(readers.get_for_source("handbook.txt"), ExampleAdapter)
            self.assertNotIsInstance(readers.get("text"), ExampleAdapter)
            self.assertNotIn("broken", readers.list_readers())
            self.assertIsInstance(RetrieverRegistry().get("acme"), ExampleAdapter)
            self.assertIsInstance(RerankerRegistry().get("acme"), ExampleAdapter)
            self.assertIsNone(vector_stores.get("acme"))
            adapters.register_default_vector_stores()
            self.assertIsInstance(vector_stores.get("acme"), ExampleAdapter)
            self.assertIsInstance(vector_stores.get("chroma"), ExampleAdapter)


class TestWrapperToolApproval(TestCase):
    def test_mutating_tools_declare_approval(self):
        from praisonai.tools import KANBAN_TOOLS, multiedit
        from praisonai.tools.kanban_tools import create_kanban_agent_tools
        from praisonai.tools.skill_manage import skill_manage
        from praisonaiagents.approval import is_approval_required, remove_approval_requirement

        mutating = {
            "kanban_create", "kanban_complete", "kanban_block",
            "kanban_comment", "kanban_link", "kanban_heartbeat",
        }
        self.assertTrue(is_approval_required(multiedit.__name__))
        self.assertTrue(is_approval_required(skill_manage.__name__))
        self.assertEqual(
            {tool.__name__ for tool in KANBAN_TOOLS if is_approval_required(tool.__name__)},
            mutating,
        )
        board_tools = create_kanban_agent_tools("issue7349")
        try:
            approved = {tool.__name__ for tool in board_tools if is_approval_required(tool.__name__)}
            expected = {
                bound.__name__ for original, bound in zip(KANBAN_TOOLS, board_tools)
                if original.__name__ in mutating
            }
            self.assertEqual(approved, expected)
        finally:
            for tool in board_tools:
                if tool not in KANBAN_TOOLS:
                    remove_approval_requirement(tool.__name__)

    def test_agent_denial_leaves_file_unchanged(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from praisonai.tools import multiedit
        from praisonaiagents import Agent
        from praisonaiagents.approval import ApprovalConfig, ApprovalDecision, get_approval_registry

        class DenyBackend:
            calls = 0

            def request_approval_sync(self, request):
                self.calls += 1
                return ApprovalDecision(approved=False, reason="test denied the edit")

            async def request_approval(self, request):
                return self.request_approval_sync(request)

        registry = get_approval_registry()
        backend = DenyBackend()
        with TemporaryDirectory() as temp_dir, patch("os.getcwd", return_value=temp_dir):
            target = Path(temp_dir) / "example.txt"
            target.write_text("before", encoding="utf-8")
            with patch.object(registry, "is_env_auto_approve", return_value=False):
                agent = Agent(
                    name="wrapper-approval-test",
                    tools=[multiedit],
                    approval=ApprovalConfig(backend=backend),
                )
                result = agent.execute_tool(
                    "multiedit",
                    {"filepath": str(target), "edits": [{"old": "before", "new": "after"}]},
                )
            self.assertTrue(result.get("approval_denied"), result)
            self.assertEqual(backend.calls, 1)
            self.assertEqual(target.read_text(encoding="utf-8"), "before")


class TestManagedAgentDiscovery(TestCase):
    def test_legacy_factory_discovers_hosted_plugin(self):
        from praisonai import HostedAgent, ManagedAgent
        from praisonai.integrations.backend_registry import ManagedBackendRegistry

        entry = EntryPoint("acme", f"{__name__}:ExampleAdapter", "praisonai.managed_backends")
        with patch("praisonai_code._registry.entry_points", return_value=[entry]):
            registry = ManagedBackendRegistry()
        registry._compute_registered = True
        with patch("praisonai.integrations.backend_registry.get_backend_registry", return_value=registry):
            hosted = HostedAgent(provider="acme", config={"model": "example"})
            with self.assertWarns(DeprecationWarning):
                legacy = ManagedAgent(provider="acme", config={"model": "example"})
        self.assertIs(type(legacy), type(hosted))
        self.assertEqual(legacy.options, hosted.options)
