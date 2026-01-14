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
    
    def __init__(self, docs_directory: str = "research_docs", use_mock_web_search: bool = False):
        """Initialize the Research Agent.

        Args:
            docs_directory: Path to the directory containing local research documents
            use_mock_web_search: If True, force the WebSearchTool to use its internal
                                  mock corpus (offline/demo mode). If False (default),
                                  use real web search via DuckDuckGo (DDGS) only.
        """
        self.file_tool = FileRetrievalTool(docs_directory)
        # By default we use real web search so the agent always consults
        # live data unless you explicitly opt into mock mode.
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
        """Generate a structured summary text consumed by the frontend formatter.

        The frontend's formatSummary() groups headings and bullets into
        sections based on simple patterns ("Overview", "Key points", etc.).
        To align with that, this method emits:
          - Plain heading lines (e.g. "Overview")
          - Bullet lines starting with "- " under each heading
          - Blank lines between logical sections

        The logic here is deliberately non-LLM: it relies on counts,
        keyword overlap and simple scoring to surface the most relevant
        signals from both local and web sources.
        """
        local_count = len(results["local_results"])
        web_count = len(results["web_results"])
        total = results["total_sources"]

        if total == 0:
            return "No results found for the query."

        lines: List[str] = []

        # High-level overview section (tests expect the word "source" here)
        lines.append("Overview")
        lines.append(f"- Found {total} source(s) for '{results['query']}'.")
        if web_count:
            lines.append(f"- Web coverage: {web_count} article(s) from the open web.")
        if local_count:
            lines.append(f"- Local coverage: {local_count} document(s) from your research folder.")

        # If we have both kinds of sources, add a short comparison line
        if web_count and local_count:
            lines.append(
                "- Both web and local sources are available; use the comparison "
                "view to see where they reinforce or diverge."
            )

        # Synthesize from web articles (mock summaries)
        if web_count:
            lines.append("")
            lines.append("Key points from web articles")
            web_points = self._extract_web_points(results["web_results"], results["query"])
            for point in web_points:
                lines.append(f"- {point}")

        # Synthesize from local documents
        if local_count:
            lines.append("")
            lines.append("Key points from local documents")
            local_points = self._extract_local_points(results["local_results"], results["query"])
            for point in local_points:
                lines.append(f"- {point}")

        # Lightweight topic hinting across all sources
        topics = self._extract_topics(results)
        if topics:
            lines.append("")
            lines.append("Most frequent keywords and phrases across sources")
            lines.append("- " + ", ".join(topics))

        return "\n".join(lines)
    
    def _extract_web_points(self, web_results: List[Dict], query: str) -> List[str]:
        """Extract synthesized bullet points from web search results.

        This is a heuristic (non-ML) summarizer: it looks at the summaries and
        titles from the top web results, scores them by relevance, and turns
        their leading sentences into concise bullets.
        """
        # Sort by existing relevance_score if present, otherwise leave order
        def score(result: Dict) -> float:
            base = float(result.get("relevance_score", 1.0))
            title = (result.get("title") or "").lower()
            summary = (result.get("summary") or "").lower()
            q = query.lower()
            # Boost if the exact query or key words appear in title/summary
            phrase_boost = 0.3 if q and q in title or q in summary else 0.0
            return base + phrase_boost

        ordered = sorted(list(web_results), key=score, reverse=True)[:5]

        points: List[str] = []
        for result in ordered:
            summary = (result.get("summary") or "").strip()
            title = (result.get("title") or "").strip()
            if not summary and not title:
                continue

            text = summary or title
            # Take the first sentence-like chunk
            first_sentence = text.split(". ")[0].strip()
            if not first_sentence.endswith("."):
                first_sentence += "."

            if title and summary:
                points.append(f"{title}: {first_sentence}")
            else:
                points.append(first_sentence)

        return points

    def _extract_local_points(self, local_results: List[Dict], query: str) -> List[str]:
        """Extract synthesized bullet points from local document previews.

        Local points are weighted toward documents whose filenames or
        previews contain the query terms.
        """
        def score(result: Dict) -> float:
            base = float(result.get("relevance_score", 0.0))
            filename = (result.get("filename") or "").lower()
            preview = (result.get("preview") or result.get("content") or "").lower()
            q = query.lower()
            phrase_boost = 0.3 if q and (q in filename or q in preview) else 0.0
            return base + phrase_boost

        ordered = sorted(list(local_results), key=score, reverse=True)[:5]

        points: List[str] = []
        for result in ordered:
            preview = (result.get("preview") or result.get("content") or "").strip()
            filename = result.get("filename") or ""
            if not preview:
                continue
            snippet = preview.split(". ")[0].strip()
            if not snippet.endswith("."):
                snippet += "."
            if filename:
                points.append(f"{filename}: {snippet}")
            else:
                points.append(snippet)
        return points

    def _extract_topics(self, results: Dict) -> List[str]:
        """Extract the most frequent non-trivial keywords and bigrams.

        This is still a simple frequency-based approach, but by mixing
        single words with the most common two-word phrases we get more
        informative topic hints for deep research.
        """
        from collections import Counter

        text_chunks: List[str] = []
        for r in results.get("web_results", []):
            text_chunks.append(r.get("summary") or "")
            text_chunks.append(r.get("title") or "")
        for r in results.get("local_results", []):
            text_chunks.append(r.get("preview") or r.get("content") or "")

        if not text_chunks:
            return []

        text = " ".join(text_chunks).lower()
        tokens = [t.strip(".,;:!?") for t in text.split() if t.strip(".,;:!?")]

        stopwords = {
            "the","a","an","and","or","but","in","on","at","to","for","of","with","by",
            "is","are","was","were","be","been","being","have","has","had","do","does","did",
            "this","that","these","those","it","its","as","from","about","into","over","after",
            "more","most","other","some","such","no","nor","not","only","own","same","so",
            "than","too","very","can","will","just"
        }

        content_tokens = [t for t in tokens if t and t not in stopwords and len(t) > 2]
        if not content_tokens:
            return []

        # Unigram counts
        unigram_counts = Counter(content_tokens)

        # Bigram counts (two-word phrases) for additional color
        bigrams = [
            f"{content_tokens[i]} {content_tokens[i+1]}"
            for i in range(len(content_tokens) - 1)
        ]
        bigram_counts = Counter(bigrams)

        # Take top unigrams and bigrams, then interleave them
        top_unigrams = [w for w, _ in unigram_counts.most_common(5)]
        top_bigrams = [b for b, _ in bigram_counts.most_common(5)]

        topics: List[str] = []
        for u, b in zip(top_unigrams, top_bigrams):
            if u not in topics:
                topics.append(u)
            if b not in topics:
                topics.append(b)

        # Append any remaining unigrams/bigrams until we have at most 8 items
        for token in top_unigrams + top_bigrams:
            if token not in topics:
                topics.append(token)
            if len(topics) >= 8:
                break

        return topics
    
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
    agent = ResearchAgent(docs_directory, use_mock_web_search=False)
    return agent.research(query, max_web_results=max_results, max_file_results=max_results)


if __name__ == "__main__":
    # Test the research agent
    print("Testing Deep Research Agent")
    print("=" * 60)
    
    agent = ResearchAgent("research_docs", use_mock_web_search=False)
    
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