"""
Deep Research Agent
Main agent that integrates file retrieval and web search tools for comprehensive research.
"""

import json
from typing import List, Dict, Optional, Any
from datetime import datetime
from pathlib import Path

from file_retrieval_tool import FileRetrievalTool
from web_search_tool import WebSearchTool


class ResearchAgent:
    """
    Main research agent that combines local file retrieval and web search capabilities.
    Provides a unified interface for conducting comprehensive research.
    """
    
    def __init__(self, docs_directory: str = "research_docs", use_mock_web_search: bool = True):
        """
        Initialize the Research Agent.
        
        Args:
            docs_directory: Path to the directory containing local research documents
            use_mock_web_search: If True, uses mock data for web search. If False, would use real APIs.
        """
        self.file_tool = FileRetrievalTool(docs_directory)
        self.web_tool = WebSearchTool(use_mock_data=use_mock_web_search)
        self.research_history: List[Dict] = []
    
    def research(self, query: str, max_web_results: int = 5, 
                 max_file_results: int = 5, include_local: bool = True,
                 include_web: bool = True) -> Dict[str, Any]:
        """
        Perform comprehensive research using both local files and web search.
        
        Args:
            query: The research query
            max_web_results: Maximum number of web search results
            max_file_results: Maximum number of local file results
            include_local: Whether to include local file search
            include_web: Whether to include web search
            
        Returns:
            Dictionary containing research results from all sources
        """
        timestamp = datetime.now().isoformat()
        
        results = {
            "query": query,
            "timestamp": timestamp,
            "local_results": [],
            "web_results": [],
            "summary": "",
            "total_sources": 0
        }
        
        # Search local files
        if include_local:
            local_results = self.file_tool.search_documents(query, max_file_results)
            results["local_results"] = local_results
            results["total_sources"] += len(local_results)
        
        # Search web
        if include_web:
            web_results = self.web_tool.search_web(query, max_web_results)
            results["web_results"] = web_results
            results["total_sources"] += len(web_results)
        
        # Generate summary
        results["summary"] = self._generate_summary(results)
        
        # Save to history
        self.research_history.append({
            "query": query,
            "timestamp": timestamp,
            "result_count": results["total_sources"]
        })
        
        return results
    
    def _generate_summary(self, results: Dict) -> str:
        """
        Generate a summary of the research results.
        
        Args:
            results: Dictionary containing research results
            
        Returns:
            Summary string
        """
        local_count = len(results["local_results"])
        web_count = len(results["web_results"])
        total = results["total_sources"]
        
        summary_parts = []
        
        if total == 0:
            return "No results found for the query."
        
        summary_parts.append(f"Found {total} source(s) for '{results['query']}'.")
        
        if local_count > 0:
            summary_parts.append(f"• {local_count} local document(s)")
        
        if web_count > 0:
            summary_parts.append(f"• {web_count} web article(s)")
        
        # Add top insights
        insights = self._extract_insights(results)
        if insights:
            summary_parts.append("\nKey insights:")
            for insight in insights[:3]:
                summary_parts.append(f"  - {insight}")
        
        return "\n".join(summary_parts)
    
    def _extract_insights(self, results: Dict) -> List[str]:
        """
        Extract key insights from research results.
        
        Args:
            results: Dictionary containing research results
            
        Returns:
            List of insight strings
        """
        insights = []
        
        # Extract from web results
        for result in results["web_results"][:3]:
            if result.get("summary"):
                # Take first sentence of summary
                first_sentence = result["summary"].split(".")[0] + "."
                insights.append(f"{result['title']}: {first_sentence}")
        
        # Extract from local results
        for result in results["local_results"][:2]:
            if result.get("preview"):
                insights.append(f"Local file '{result['filename']}': {result['preview'][:100]}...")
        
        return insights
    
    def get_document_details(self, filename: str) -> Optional[Dict]:
        """
        Get detailed information about a local document.
        
        Args:
            filename: Name of the file to retrieve
            
        Returns:
            Document details or None if not found
        """
        doc = self.file_tool.get_document(filename)
        if doc:
            excerpts = self.file_tool.get_relevant_excerpts("", doc)
            return {
                **doc,
                "excerpts": excerpts
            }
        return None
    
    def get_article_details(self, url: str) -> Optional[Dict]:
        """
        Get detailed information about a web article.
        
        Args:
            url: URL of the article
            
        Returns:
            Article details or None if not found
        """
        return self.web_tool.get_article_details(url)
    
    def list_local_documents(self) -> List[Dict]:
        """
        List all available local documents.
        
        Returns:
            List of document metadata
        """
        return self.file_tool.list_documents()
    
    def add_local_document(self, filename: str, content: str) -> bool:
        """
        Add a new document to the local research directory.
        
        Args:
            filename: Name for the new document
            content: Content of the document
            
        Returns:
            True if successful, False otherwise
        """
        return self.file_tool.add_document(filename, content)
    
    def refresh_local_index(self) -> None:
        """Refresh the local document index."""
        self.file_tool.refresh_index()
    
    def get_research_history(self, limit: int = 10) -> List[Dict]:
        """
        Get the research history.
        
        Args:
            limit: Maximum number of history entries to return
            
        Returns:
            List of research history entries
        """
        return self.research_history[-limit:]
    
    def export_results(self, results: Dict, output_path: str) -> bool:
        """
        Export research results to a JSON file.
        
        Args:
            results: Research results dictionary
            output_path: Path to save the output file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            return True
        except Exception as e:
            print(f"Error exporting results: {e}")
            return False
    
    def compare_sources(self, query: str) -> Dict[str, Any]:
        """
        Compare local and web sources for a given query.
        
        Args:
            query: The research query
            
        Returns:
            Comparison results
        """
        results = self.research(query, include_local=True, include_web=True)
        
        comparison = {
            "query": query,
            "local_count": len(results["local_results"]),
            "web_count": len(results["web_results"]),
            "local_sources": [r["filename"] for r in results["local_results"]],
            "web_sources": [r["title"] for r in results["web_results"]],
            "overlap_analysis": self._analyze_overlap(results)
        }
        
        return comparison
    
    def _analyze_overlap(self, results: Dict) -> Dict:
        """
        Analyze overlap between local and web sources.
        
        Args:
            results: Research results dictionary
            
        Returns:
            Overlap analysis
        """
        local_keywords = set()
        web_keywords = set()
        
        # Extract keywords from local results
        for result in results["local_results"]:
            words = result["content"].lower().split()
            local_keywords.update(words)
        
        # Extract keywords from web results
        for result in results["web_results"]:
            words = result["summary"].lower().split()
            web_keywords.update(words)
        
        # Find common keywords (excluding common words)
        common_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", 
                       "for", "of", "with", "by", "is", "are", "was", "were", "be", 
                       "been", "being", "have", "has", "had", "do", "does", "did"}
        
        overlap = (local_keywords & web_keywords) - common_words
        
        return {
            "common_keywords": list(overlap)[:10],
            "overlap_count": len(overlap)
        }


def conduct_research(query: str, docs_directory: str = "research_docs",
                    max_results: int = 5) -> Dict[str, Any]:
    """
    Convenience function for conducting research.
    
    Args:
        query: The research query
        docs_directory: Path to the research documents directory
        max_results: Maximum number of results per source
        
    Returns:
        Research results dictionary
    """
    agent = ResearchAgent(docs_directory)
    return agent.research(query, max_web_results=max_results, max_file_results=max_results)


if __name__ == "__main__":
    # Test the research agent
    print("Testing Deep Research Agent")
    print("=" * 60)
    
    agent = ResearchAgent("research_docs")
    
    # List available local documents
    print("\nAvailable local documents:")
    docs = agent.list_local_documents()
    if docs:
        for doc in docs:
            print(f"  - {doc['filename']} ({doc['word_count']} words)")
    else:
        print("  No local documents found.")
    
    # Conduct research
    print("\n" + "=" * 60)
    print("Conducting research on 'sustainable packaging'")
    print("=" * 60)
    
    results = agent.research("sustainable packaging", max_web_results=3, max_file_results=3)
    
    print(f"\n{results['summary']}")
    
    # Display web results
    if results["web_results"]:
        print("\nWeb Results:")
        for i, result in enumerate(results["web_results"], 1):
            print(f"\n  {i}. {result['title']}")
            print(f"     Source: {result['source']} | Date: {result['date']}")
            print(f"     {result['summary']}")
    
    # Display local results
    if results["local_results"]:
        print("\nLocal Results:")
        for i, result in enumerate(results["local_results"], 1):
            print(f"\n  {i}. {result['filename']}")
            print(f"     Relevance: {result['relevance_score']:.2f}")
            print(f"     Preview: {result['preview']}")
    
    # Show research history
    print("\n" + "=" * 60)
    print("Research History:")
    print("=" * 60)
    history = agent.get_research_history()
    for entry in history:
        print(f"  - {entry['timestamp']}: '{entry['query']}' ({entry['result_count']} results)")
    
    # Export results
    print("\n" + "=" * 60)
    print("Exporting results to research_output.json")
    print("=" * 60)
    agent.export_results(results, "research_output.json")
    print("Export complete!")