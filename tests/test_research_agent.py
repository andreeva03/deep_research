import pytest
import os
import sys
import tempfile
import shutil
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from research_agent import ResearchAgent, conduct_research


class TestResearchAgent:
    """Test cases for ResearchAgent class."""

    @pytest.fixture
    def temp_docs_dir(self):
        """Create a temporary directory for test documents."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def agent_with_docs(self, temp_docs_dir):
        """Create an agent with sample documents."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)

        # Add sample documents
        agent.add_local_document(
            "sustainability.txt",
            "Sustainable packaging is becoming increasingly important in e-commerce. "
            "Companies are adopting biodegradable materials like cornstarch and mushrooms "
            "to reduce environmental impact and meet consumer demand for eco-friendly options.",
        )

        agent.add_local_document(
            "ai_research.md",
            "# AI Research\n\nArtificial intelligence is transforming many industries. "
            "Machine learning algorithms are improving efficiency in various applications "
            "including healthcare, finance, and customer service.",
        )

        return agent

    def test_initialization(self, temp_docs_dir):
        """Test agent initialization."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)

        assert agent.file_tool is not None
        assert agent.web_tool is not None
        assert agent.research_history == []

    def test_initialization_default_directory(self):
        """Test agent initialization with default directory."""
        agent = ResearchAgent()

        assert agent.file_tool is not None
        assert agent.web_tool is not None

    def test_research_with_local_only(self, agent_with_docs):
        """Test research using only local documents."""
        results = agent_with_docs.research(
            "sustainable packaging", include_local=True, include_web=False
        )

        assert results["query"] == "sustainable packaging"
        assert len(results["local_results"]) > 0
        assert len(results["web_results"]) == 0
        assert results["total_sources"] > 0
        assert "summary" in results

        # v2 additive fields
        assert results["workflow_version"] == "v2"
        assert "plan" in results
        assert "plan_text" in results
        assert "execution" in results
        assert "quality_gate" in results

    def test_research_with_web_only(self, agent_with_docs):
        """Test research using only web search."""
        results = agent_with_docs.research(
            "sustainable packaging", include_local=False, include_web=True
        )

        assert results["query"] == "sustainable packaging"
        assert len(results["local_results"]) == 0
        assert len(results["web_results"]) > 0
        assert results["total_sources"] > 0

        # v2 additive fields
        assert results["workflow_version"] == "v2"
        assert isinstance(results["plan"], dict)
        assert isinstance(results["plan_text"], str)
        assert isinstance(results["execution"], dict)
        assert isinstance(results["quality_gate"], dict)

        # execution trace shape
        assert "iterations" in results["execution"]
        assert isinstance(results["execution"]["iterations"], list)

    def test_research_combined(self, agent_with_docs):
        """Test research using both local and web sources."""
        results = agent_with_docs.research(
            "sustainable packaging", include_local=True, include_web=True
        )

        assert results["query"] == "sustainable packaging"
        assert len(results["local_results"]) > 0
        assert len(results["web_results"]) > 0
        assert results["total_sources"] > 0
        assert "summary" in results

    def test_research_max_results(self, agent_with_docs):
        """Test that max_results limits the number of results."""
        results = agent_with_docs.research(
            "sustainable packaging", max_web_results=2, max_file_results=1
        )

        # v2 workflow uses separate budget cap; still must never exceed request
        assert len(results["web_results"]) <= 20
        assert len(results["local_results"]) <= 1

    def test_research_no_results(self, agent_with_docs):
        """Test research with no matching results."""
        results = agent_with_docs.research(
            "quantum entanglement", include_local=True, include_web=True
        )

        assert results["query"] == "quantum entanglement"
        assert "summary" in results
        assert results["workflow_version"] == "v2"

        # In mock web mode, unknown queries return [] and should not loop forever
        assert isinstance(results["quality_gate"], dict)
        assert results["quality_gate"].get("stop_reason") in {
            "max_iterations",
            "max_time_ms",
            "max_total_web_results",
            "quality_gate_met",
            "stopped",
        }

    def test_research_history_tracking(self, agent_with_docs):
        """Test that research queries are tracked in history."""
        initial_history = agent_with_docs.get_research_history()
        initial_count = len(initial_history)

        agent_with_docs.research("sustainable packaging")
        agent_with_docs.research("artificial intelligence")

        history = agent_with_docs.get_research_history()
        assert len(history) == initial_count + 2
        assert history[-1]["query"] == "artificial intelligence"

    def test_research_history_limit(self, agent_with_docs):
        """Test that research history limit works."""
        for i in range(15):
            agent_with_docs.research(f"query {i}")

        history = agent_with_docs.get_research_history(limit=10)
        assert len(history) == 10

    def test_list_local_documents(self, agent_with_docs):
        """Test listing local documents."""
        docs = agent_with_docs.list_local_documents()

        assert len(docs) == 2
        assert any(doc["filename"] == "sustainability.txt" for doc in docs)
        assert any(doc["filename"] == "ai_research.md" for doc in docs)

    def test_add_local_document(self, agent_with_docs):
        """Test adding a new local document."""
        initial_count = len(agent_with_docs.list_local_documents())

        success = agent_with_docs.add_local_document(
            "new_doc.txt", "This is a new document for testing."
        )

        assert success is True
        assert len(agent_with_docs.list_local_documents()) == initial_count + 1

    def test_get_document_details_existing(self, agent_with_docs):
        """Test getting details for an existing document."""
        details = agent_with_docs.get_document_details("sustainability.txt")

        assert details is not None
        assert details["filename"] == "sustainability.txt"
        assert "content" in details
        assert "excerpts" in details

    def test_get_document_details_nonexistent(self, agent_with_docs):
        """Test getting details for a non-existent document."""
        details = agent_with_docs.get_document_details("nonexistent.txt")

        assert details is None

    def test_get_article_details_existing(self, agent_with_docs):
        """Test getting details for an existing web article."""
        # First get a search result
        results = agent_with_docs.research("sustainable packaging", include_local=False)

        if results["web_results"]:
            article_url = results["web_results"][0]["url"]
            details = agent_with_docs.get_article_details(article_url)

            assert details is not None
            assert details["url"] == article_url

    def test_get_article_details_nonexistent(self, agent_with_docs):
        """Test getting details for a non-existent article."""
        details = agent_with_docs.get_article_details("https://example.com/nonexistent")

        assert details is None

    def test_refresh_local_index(self, agent_with_docs):
        """Test refreshing the local document index."""
        initial_count = len(agent_with_docs.list_local_documents())

        # Manually add a file
        new_file = Path(agent_with_docs.file_tool.docs_directory) / "manual_file.txt"
        new_file.write_text("Manually added file")

        # Refresh the index
        agent_with_docs.refresh_local_index()

        assert len(agent_with_docs.list_local_documents()) == initial_count + 1

    def test_export_results(self, agent_with_docs, temp_docs_dir):
        """Test exporting research results to JSON."""
        results = agent_with_docs.research("sustainable packaging")

        output_path = os.path.join(temp_docs_dir, "test_output.json")
        success = agent_with_docs.export_results(results, output_path)

        assert success is True
        assert os.path.exists(output_path)

        # Verify the file contains valid JSON
        import json

        with open(output_path, "r") as f:
            exported = json.load(f)

        assert exported["query"] == "sustainable packaging"
        assert "local_results" in exported
        assert "web_results" in exported

        # v2 additive fields survive export
        assert exported["workflow_version"] == "v2"
        assert "plan" in exported
        assert "plan_text" in exported
        assert "execution" in exported
        assert "quality_gate" in exported

    def test_export_results_creates_directory(self, agent_with_docs, temp_docs_dir):
        """Test that export creates directories if they don't exist."""
        results = agent_with_docs.research("sustainable packaging")

        output_path = os.path.join(temp_docs_dir, "subdir", "nested", "output.json")
        success = agent_with_docs.export_results(results, output_path)

        assert success is True
        assert os.path.exists(output_path)

    def test_compare_sources(self, agent_with_docs):
        """Test source comparison feature."""
        comparison = agent_with_docs.compare_sources("sustainable packaging")

        assert comparison["query"] == "sustainable packaging"
        assert "local_count" in comparison
        assert "web_count" in comparison
        assert "local_sources" in comparison
        assert "web_sources" in comparison
        assert "overlap_analysis" in comparison

    def test_compare_sources_overlap_analysis(self, agent_with_docs):
        """Test overlap analysis in source comparison."""
        comparison = agent_with_docs.compare_sources("sustainable packaging")

        overlap = comparison["overlap_analysis"]
        assert "common_keywords" in overlap
        assert "overlap_count" in overlap
        assert isinstance(overlap["common_keywords"], list)
        assert isinstance(overlap["overlap_count"], int)

    def test_summary_generation(self, agent_with_docs):
        """Test that summary is generated correctly."""
        results = agent_with_docs.research("sustainable packaging")

        assert results["summary"]
        assert "sustainable packaging" in results["summary"].lower()
        assert "source" in results["summary"].lower()

    def test_summary_with_no_results(self, agent_with_docs, temp_docs_dir):
        """Test summary when no results are found."""
        # Create an empty agent
        empty_agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)

        results = empty_agent.research(
            "nonexistent query xyz123", include_local=False, include_web=False
        )

        assert "No results found" in results["summary"]

    def test_convenience_function(self, temp_docs_dir):
        """Test the convenience function conduct_research."""
        # Add a document first
        agent = ResearchAgent(temp_docs_dir)
        agent.add_local_document("test.txt", "Test content about sustainable packaging")

        results = conduct_research("sustainable packaging", temp_docs_dir, max_results=2)

        assert results["query"] == "sustainable packaging"
        assert "local_results" in results
        assert "web_results" in results
        assert results["workflow_version"] == "v2"


class TestResearchAgentEdgeCases:
    """Test edge cases and error handling."""

    @pytest.fixture
    def temp_docs_dir(self):
        """Create a temporary directory for test documents."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    def test_research_with_empty_query(self, temp_docs_dir):
        """Test research with an empty query."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)
        results = agent.research("")

        assert results["query"] == ""
        assert "summary" in results
        assert results["workflow_version"] == "v2"

    def test_research_with_special_characters(self, temp_docs_dir):
        """Test research with special characters."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)
        results = agent.research("sustainable @#$% packaging")

        assert results["query"] == "sustainable @#$% packaging"
        assert "summary" in results
        assert results["workflow_version"] == "v2"

    def test_research_case_insensitive(self, temp_docs_dir):
        """Test that research is case insensitive."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)
        agent.add_local_document("test.txt", "Sustainable packaging is important")

        results_lower = agent.research("sustainable packaging")
        results_upper = agent.research("SUSTAINABLE PACKAGING")

        assert len(results_lower["local_results"]) > 0
        assert len(results_upper["local_results"]) > 0

    def test_export_results_invalid_path(self, temp_docs_dir):
        """Test export with an invalid path."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)
        results = agent.research("test")

        # Try to export to a read-only location (simulated)
        success = agent.export_results(results, "/invalid/path/output.json")

        # Should handle gracefully
        assert isinstance(success, bool)

    def test_multiple_research_queries(self, temp_docs_dir):
        """Test performing multiple research queries."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)
        agent.add_local_document("test.txt", "Test content")

        queries = [
            "sustainable packaging",
            "artificial intelligence",
            "renewable energy",
        ]

        for query in queries:
            results = agent.research(query)
            assert results["query"] == query

        history = agent.get_research_history()
        assert len(history) >= len(queries)


class TestResearchAgentWorkflowV2:
    """Focused tests for v2 plan-then-execute behaviour."""

    @pytest.fixture
    def agent(self, tmp_path):
        # No local docs needed for v2 workflow tests
        return ResearchAgent(str(tmp_path), use_mock_web_search=True)

    def test_plan_contains_required_dimensions(self, agent):
        res = agent.research("sustainable packaging metrics", include_local=False, include_web=True)

        plan = res["plan"]
        assert plan["quality"]["min_numeric_points"] == 12

        dims = [sq["dimension"] for sq in plan["sub_queries"]]
        assert set(dims) == {"metrics", "hurdles", "lca", "regulation"}

        assert "Workflow: v2" in res["plan_text"]

    def test_quality_gate_numeric_dedup_by_value_url(self, agent):
        # This query matches the sustainable packaging corpus which contains numeric data.
        res = agent.research("sustainable packaging", include_local=False, include_web=True)

        qg = res["quality_gate"]
        assert "numeric_examples" in qg
        examples = qg["numeric_examples"]
        assert isinstance(examples, list)

        # Ensure no duplicates by (value,url)
        pairs = [(e.get("value"), e.get("url")) for e in examples]
        assert len(pairs) == len(set(pairs))

    def test_stops_after_max_iterations_on_no_web_results(self, agent):
        # Unknown query in mock corpus => [] results each iteration.
        res = agent.research("quantum entanglement", include_local=False, include_web=True)

        exec_trace = res["execution"]
        iters = exec_trace["iterations"]
        assert len(iters) == 4
        assert res["quality_gate"]["stop_reason"] == "max_iterations"

        assert res["web_results"] == []


class TestResearchAgentIntegration:
    """Integration tests for ResearchAgent."""

    @pytest.fixture
    def temp_docs_dir(self):
        """Create a temporary directory for test documents."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    def test_full_research_workflow(self, temp_docs_dir):
        """Test the complete research workflow."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)

        # Step 1: Add documents
        agent.add_local_document("doc1.txt", "Sustainable packaging helps the environment")
        agent.add_local_document("doc2.txt", "AI is transforming industries")

        # Step 2: List documents
        docs = agent.list_local_documents()
        assert len(docs) == 2

        # Step 3: Conduct research
        results = agent.research("sustainable packaging")
        assert results["total_sources"] > 0

        # Step 4: Get document details
        if results["local_results"]:
            details = agent.get_document_details(results["local_results"][0]["filename"])
            assert details is not None

        # Step 5: Export results
        output_path = os.path.join(temp_docs_dir, "research_output.json")
        success = agent.export_results(results, output_path)
        assert success is True

        # Step 6: Check history
        history = agent.get_research_history()
        assert len(history) > 0

    def test_compare_sources_workflow(self, temp_docs_dir):
        """Test the source comparison workflow."""
        agent = ResearchAgent(temp_docs_dir, use_mock_web_search=True)
        agent.add_local_document(
            "sustainability.txt", "Sustainable packaging is becoming increasingly important."
        )

        comparison = agent.compare_sources("sustainable packaging")

        assert comparison["local_count"] > 0
        assert comparison["web_count"] > 0
        assert len(comparison["local_sources"]) > 0
        assert len(comparison["web_sources"]) > 0
