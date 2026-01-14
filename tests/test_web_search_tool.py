"""
Tests for Web Search Tool
"""

import pytest
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.web_search_tool import WebSearchTool, search_web


class TestWebSearchTool:
    """Test cases for WebSearchTool class."""
    
    def test_initialization_with_mock_data(self):
        """Test initialization with mock data enabled."""
        tool = WebSearchTool(use_mock_data=True)
        assert tool.use_mock_data is True
        assert isinstance(tool.mock_database, dict)
        assert len(tool.mock_database) > 0
    
    def test_initialization_without_mock_data(self):
        """Test initialization with mock data disabled."""
        tool = WebSearchTool(use_mock_data=False)
        assert tool.use_mock_data is False
        assert isinstance(tool.mock_database, dict)
    
    def test_mock_database_structure(self):
        """Test that mock database has correct structure."""
        tool = WebSearchTool(use_mock_data=True)
        
        for topic, articles in tool.mock_database.items():
            assert isinstance(topic, str)
            assert isinstance(articles, list)
            assert len(articles) > 0
            
            for article in articles:
                assert "title" in article
                assert "url" in article
                assert "summary" in article
                assert "source" in article
                assert "date" in article
                assert "author" in article
    
    def test_search_web_with_mock_data(self):
        """Test web search with mock data."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("sustainable packaging")
        
        assert isinstance(results, list)
        assert len(results) > 0
        assert all(isinstance(result, dict) for result in results)
    
    def test_search_web_max_results(self):
        """Test that max_results limits the number of results."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("sustainable packaging", max_results=2)
        
        assert len(results) <= 2
    
    def test_search_web_no_matches(self):
        """Test search with no matching topics."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("quantum entanglement")
        
        # Should return empty list for non-matching queries
        assert isinstance(results, list)
    
    def test_search_web_results_structure(self):
        """Test that search results have correct structure."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("sustainable packaging")
        
        if results:
            result = results[0]
            assert "title" in result
            assert "url" in result
            assert "summary" in result
            assert "source" in result
            assert "date" in result
            assert "author" in result
            assert "relevance_score" in result
    
    def test_search_results_sorted_by_relevance(self):
        """Test that results are sorted by relevance score."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("sustainable packaging", max_results=10)
        
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i]["relevance_score"] >= results[i + 1]["relevance_score"]
    
    def test_search_artificial_intelligence(self):
        """Test searching for artificial intelligence topic."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("artificial intelligence")
        
        assert len(results) > 0
        assert any("AI" in result["title"] or "artificial intelligence" in result["title"].lower() 
                   for result in results)
    
    def test_search_renewable_energy(self):
        """Test searching for renewable energy topic."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("renewable energy")
        
        assert len(results) > 0
        assert any("energy" in result["title"].lower() or "solar" in result["title"].lower() 
                   for result in results)
    
    def test_search_with_partial_match(self):
        """Test search with partial keyword match."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("packaging")
        
        # Should find results from "sustainable packaging" topic
        assert len(results) > 0
    
    def test_get_article_details_existing(self):
        """Test getting details for an existing article."""
        tool = WebSearchTool(use_mock_data=True)
        
        # First get a search result
        results = tool.search_web("sustainable packaging", max_results=1)
        
        if results:
            article_url = results[0]["url"]
            details = tool.get_article_details(article_url)
            
            assert details is not None
            assert details["url"] == article_url
            assert "full_content" in details
            assert "word_count" in details
    
    def test_get_article_details_nonexistent(self):
        """Test getting details for a non-existent article."""
        tool = WebSearchTool(use_mock_data=True)
        details = tool.get_article_details("https://example.com/nonexistent")
        
        assert details is None
    
    def test_relevance_score_range(self):
        """Test that relevance scores are within expected range."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("sustainable packaging")
        
        for result in results:
            assert 0 <= result["relevance_score"] <= 1.0
    
    def test_convenience_function(self):
        """Test the convenience function search_web."""
        results = search_web("sustainable packaging", max_results=3)
        
        assert isinstance(results, list)
        assert len(results) <= 3
        assert all(isinstance(result, dict) for result in results)


class TestWebSearchToolEdgeCases:
    """Test edge cases and error handling."""
    
    def test_search_with_empty_query(self):
        """Test search with an empty query."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("")
        
        assert isinstance(results, list)
    
    def test_search_with_special_characters(self):
        """Test search with special characters."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("sustainable @#$% packaging")
        
        # Should still return results based on matching keywords
        assert isinstance(results, list)
    
    def test_search_case_insensitive(self):
        """Test that search is case insensitive."""
        tool = WebSearchTool(use_mock_data=True)
        
        results_lower = tool.search_web("sustainable packaging")
        results_upper = tool.search_web("SUSTAINABLE PACKAGING")
        results_mixed = tool.search_web("SuStAiNaBlE PaCkAgInG")
        
        # All should return results
        assert len(results_lower) > 0
        assert len(results_upper) > 0
        assert len(results_mixed) > 0
    
    def test_search_with_multiple_keywords(self):
        """Test search with multiple keywords."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("sustainable packaging e-commerce")
        
        assert isinstance(results, list)
        if results:
            # Results should have relevance scores
            assert all("relevance_score" in result for result in results)
    
    def test_real_search_not_implemented(self):
        """Test that real search raises NotImplementedError."""
        tool = WebSearchTool(use_mock_data=False)
        
        with pytest.raises(NotImplementedError) as exc_info:
            tool.search_web("test query")
        
        assert "Real search API integration not implemented" in str(exc_info.value)
    
    def test_mock_database_topics(self):
        """Test that mock database contains expected topics."""
        tool = WebSearchTool(use_mock_data=True)
        
        expected_topics = ["sustainable packaging", "artificial intelligence", "renewable energy"]
        
        for topic in expected_topics:
            assert topic in tool.mock_database
            assert len(tool.mock_database[topic]) > 0
    
    def test_article_metadata_completeness(self):
        """Test that all articles have complete metadata."""
        tool = WebSearchTool(use_mock_data=True)
        
        for articles in tool.mock_database.values():
            for article in articles:
                # Check all required fields exist and are non-empty
                assert article["title"]
                assert article["url"]
                assert article["summary"]
                assert article["source"]
                assert article["date"]
                assert article["author"]
                
                # Check URL format
                assert article["url"].startswith("http")
                
                # Check date format (YYYY-MM-DD)
                assert len(article["date"]) == 10
                assert article["date"][4] == "-"
                assert article["date"][7] == "-"
    
    def test_search_returns_unique_results(self):
        """Test that search returns unique results (no duplicates)."""
        tool = WebSearchTool(use_mock_data=True)
        results = tool.search_web("sustainable packaging", max_results=20)
        
        urls = [result["url"] for result in results]
        assert len(urls) == len(set(urls)), "Search results contain duplicates"
    
    def test_word_count_in_article_details(self):
        """Test that word count is calculated correctly in article details."""
        tool = WebSearchTool(use_mock_data=True)
        
        results = tool.search_web("sustainable packaging", max_results=1)
        
        if results:
            details = tool.get_article_details(results[0]["url"])
            expected_count = len(results[0]["summary"].split())
            
            assert details["word_count"] == expected_count


class TestWebSearchToolIntegration:
    """Integration tests for WebSearchTool."""
    
    def test_full_search_workflow(self):
        """Test the complete search workflow."""
        tool = WebSearchTool(use_mock_data=True)
        
        # Step 1: Search for articles
        query = "sustainable packaging"
        results = tool.search_web(query, max_results=3)
        
        assert len(results) > 0
        
        # Step 2: Get details for the first result
        first_result = results[0]
        details = tool.get_article_details(first_result["url"])
        
        assert details is not None
        assert details["title"] == first_result["title"]
        assert details["url"] == first_result["url"]
    
    def test_multiple_searches_same_tool(self):
        """Test performing multiple searches with the same tool instance."""
        tool = WebSearchTool(use_mock_data=True)
        
        results1 = tool.search_web("sustainable packaging")
        results2 = tool.search_web("artificial intelligence")
        results3 = tool.search_web("renewable energy")
        
        assert len(results1) > 0
        assert len(results2) > 0
        assert len(results3) > 0
        
        # Results should be different
        urls1 = {r["url"] for r in results1}
        urls2 = {r["url"] for r in results2}
        urls3 = {r["url"] for r in results3}
        
        assert urls1 != urls2 or urls1 != urls3