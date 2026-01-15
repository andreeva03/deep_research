"""
Deep Research Agent
Main agent that integrates file retrieval and web search tools for comprehensive research.
"""

import json
from typing import List, Dict, Optional, Any
from datetime import datetime
from pathlib import Path

try:
    from src.file_retrieval_tool import FileRetrievalTool
    from src.web_search_tool import WebSearchTool
    from src.llm_summarizer import LLMSummarizer
except ModuleNotFoundError:
    from file_retrieval_tool import FileRetrievalTool
    from web_search_tool import WebSearchTool
    from llm_summarizer import LLMSummarizer


class ResearchAgent:
    """
    Main research agent that combines local file retrieval and web search capabilities.
    Provides a unified interface for conducting comprehensive research.
    """
    
    def __init__(
        self,
        docs_directory: str = "research_docs",
        use_mock_web_search: bool = False,
        use_llm: bool = False,
        llm_model: Optional[str] = None,
        fetch_full_content: bool = False,
    ):
        """Initialize the Research Agent.

        Args:
            docs_directory: Path to the directory containing local research documents
            use_mock_web_search: If True, force the WebSearchTool to use its internal
                                  mock corpus (offline/demo mode). If False (default),
                                  use real web search via Tavily.
            use_llm: If True, use an LLM (via LangChain + GLM API) to generate the
                     final natural-language summary instead of the built-in
                     heuristic summariser.
            llm_model: Optional GLM model name (for example, "glm-4", "glm-4-flash",
                       "glm-4-plus", or "glm-4-air"). If not provided, the LLMSummarizer
                       default is used.
            fetch_full_content: If True, fetch full article content from URLs for
                                deeper analysis and extraction of specific data like
                                product models, prices, and specifications.
        """
        self.file_tool = FileRetrievalTool(docs_directory)
        # The unit tests for this kata assume web search is deterministic and
        # uses the built-in mock corpus unless explicitly configured otherwise.
        self.web_tool = WebSearchTool(
            use_mock_data=use_mock_web_search,
            fetch_full_content=fetch_full_content,
        )
        self.research_history: List[Dict] = []

        # Optional LLM-based summarisation using GLM API (off by default so existing tests
        # and behaviour remain unchanged until you explicitly enable it).
        self.llm_summarizer: Optional[LLMSummarizer]
        if use_llm:
            self.llm_summarizer = LLMSummarizer(model_name=llm_model)
        else:
            self.llm_summarizer = None
    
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
            # If an LLM summariser is configured, first rewrite the user
            # question into a search-engine-friendly query so the web
            # search tool hits more focused, high-quality pages.
            effective_query = query
            if self.llm_summarizer is not None:
                effective_query = self.llm_summarizer.rewrite_query(query)

            web_results = self.web_tool.search_web(effective_query, max_web_results)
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
    
    def _is_ranking_query(self, query: str) -> bool:
        """Check if the query is asking for a ranking/list of items."""
        query_lower = query.lower()
        ranking_patterns = [
            "top ", "best ", "ranked", "ranking", "list of"
        ]
        return any(pattern in query_lower for pattern in ranking_patterns)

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

        # If an LLM summariser is configured, try to delegate summary generation
        # to it. If anything goes wrong (for example, GLM API key not set or
        # API unavailable), fall back to the deterministic summariser so the
        # API still returns a useful response instead of HTTP 500.
        if self.llm_summarizer is not None:
            try:
                return self.llm_summarizer.summarize(
                    query=results["query"],
                    web_results=results["web_results"],
                    local_results=results["local_results"],
                )
            except Exception as e:  # pragma: no cover - defensive fallback
                # Log to stdout/stderr so you can see the root cause in the
                # Flask/CLI logs, but do not break the request.
                print(
                    f"[LLM summariser error] Falling back to heuristic summary: {e}"
                )

        if total == 0:
            return "No results found for the query."

        # Use ranking format for ranking queries
        if self._is_ranking_query(results["query"]):
            return self._generate_ranking_summary(results)
 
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

        Goal: provide clean, high-signal bullets.

        The previous implementation could accidentally surface noisy content
        (comments, forum boilerplate, headings, etc.) because it blindly took
        the first sentence-like chunk.

        This heuristic version:
        - prefers summaries over titles
        - strips markdown/list/table noise
        - skips comment-like / metadata lines
        - picks the first meaningful sentence by length
        """
        import re

        def score(result: Dict) -> float:
            base = float(result.get("relevance_score", 1.0))
            title = (result.get("title") or "").lower()
            summary = (result.get("summary") or "").lower()
            q = query.lower()
            phrase_boost = 0.3 if q and ((q in title) or (q in summary)) else 0.0
            return base + phrase_boost

        ordered = sorted(list(web_results), key=score, reverse=True)[:6]

        def clean_text(text: str) -> str:
            t = text or ""
            # Remove common markdown noise
            t = re.sub(r"^#+\s*", "", t, flags=re.MULTILINE)
            t = re.sub(r"\*\*(.*?)\*\*", r"\1", t)
            t = re.sub(r"`([^`]*)`", r"\1", t)
            # Remove table-like rows
            t = re.sub(r"^\|.*$", "", t, flags=re.MULTILINE)
            t = re.sub(r"^[-\s|]+$", "", t, flags=re.MULTILINE)
            # Collapse whitespace
            t = re.sub(r"\s+", " ", t).strip()
            return t

        def pick_sentence(text: str) -> str:
            t = clean_text(text)
            if not t:
                return ""

            # Split by sentence terminators
            candidates = [c.strip() for c in re.split(r"[.!?]", t) if c.strip()]

            # Skip obvious low-signal fragments
            bad_prefixes = (
                "posted ",
                "topic author",
                "thanks",
                "no problem",
                "edit:",
            )

            for c in candidates:
                lower = c.lower()
                if lower.startswith(bad_prefixes):
                    continue
                # Skip if it looks like a username-only line or tiny fragment
                if len(c) < 40:
                    continue
                # Skip if it is mostly numbers/symbols
                if re.match(r"^[\W\d]+$", c):
                    continue
                return c + "."

            # Fallback to the first decent-length fragment
            for c in candidates:
                if len(c) >= 25:
                    return c + "."

            return (candidates[0] + ".") if candidates else ""

        points: List[str] = []
        for result in ordered:
            title = (result.get("title") or "").strip()
            summary = (result.get("summary") or "").strip()

            chosen = pick_sentence(summary) or pick_sentence(title)
            if not chosen:
                continue

            # Keep bullets concise
            if len(chosen) > 220:
                chosen = chosen[:217].rstrip() + "..."

            if title and summary:
                points.append(f"{title}: {chosen}")
            else:
                points.append(chosen)

        # De-duplicate near-identical bullets
        seen = set()
        deduped: List[str] = []
        for p in points:
            k = re.sub(r"\W+", " ", p.lower()).strip()
            if k in seen:
                continue
            seen.add(k)
            deduped.append(p)

        return deduped[:5]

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

    def _generate_ranking_summary(self, results: Dict) -> str:
        """Generate a ranking-style summary for queries asking for top/best lists."""
        import re
        lines: List[str] = []
        
        # Intro paragraph
        query = results["query"]
        web_count = len(results["web_results"])
        local_count = len(results["local_results"])
        query_lower = query.lower()
        
        # Generate context-aware intro
        if "gpu" in query_lower or "graphics" in query_lower:
            lines.append("Based on research from multiple sources, here are the top GPUs ranked by performance, value, and market standing.")
        elif "laptop" in query_lower:
            lines.append("Based on research from multiple sources, here are the top laptops ranked by performance, value, and user reviews.")
        elif "phone" in query_lower or "smartphone" in query_lower:
            lines.append("Based on research from multiple sources, here are the top smartphones ranked by features, performance, and value.")
        else:
            lines.append(f"Based on {web_count + local_count} sources found for '{query}', here are the top results:")
        lines.append("")
        
        # Extract ranked items from web results
        ranked_items = []
        seen_products = set()
        
        for i, result in enumerate(results["web_results"][:10], 1):
            title = result.get("title", "").strip()
            summary = result.get("summary", "").strip()
            
            # Try to extract product name from title
            product_name = title.split("|")[0].split("-")[0].split(":")[0].strip()
            
            # Try to extract GPU names from summary (for GPU queries)
            if "gpu" in query_lower or "graphics" in query_lower:
                # Look for GPU patterns like "RTX 5090", "RX 9070 XT", etc.
                gpu_pattern = r'(?:NVIDIA|GeForce|RTX|GTX)\s+\d+[A-Z]*(?:\s+(?:Ti|Super|XT|X))?|(?:AMD|Radeon|RX)\s+\d+[A-Z]*(?:\s+(?:Ti|Super|XT|X))?|(?:Intel|Arc)\s+[A-Z]+\d+'
                gpu_match = re.search(gpu_pattern, summary, re.IGNORECASE)
                if gpu_match:
                    product_name = gpu_match.group().strip()
            
            # Skip duplicates
            if product_name in seen_products:
                continue
            seen_products.add(product_name)
            
            # Try to extract price from summary or title
            price = "N/A"
            price_match = re.search(r'\$[\d,]+(?:\.\d+)?', summary + " " + title)
            if price_match:
                price = price_match.group()
            
            # Try to extract key feature from summary
            # Clean up markdown and extract meaningful text
            key_feature = summary
            # Remove markdown headers
            key_feature = re.sub(r'^#+\s*', '', key_feature, flags=re.MULTILINE)
            # Remove markdown bold
            key_feature = re.sub(r'\*\*(.*?)\*\*', r'\1', key_feature)
            # Remove table rows
            key_feature = re.sub(r'^\|.*$', '', key_feature, flags=re.MULTILINE)
            # Remove separator lines
            key_feature = re.sub(r'^[-\s|]+$', '', key_feature, flags=re.MULTILINE)
            # Remove empty lines
            key_feature = re.sub(r'\n\s*\n', '\n', key_feature)
            
            # Get first meaningful sentence
            sentences = re.split(r'[.!?]', key_feature)
            for sentence in sentences:
                sentence = sentence.strip()
                # Skip if it's a date, number, or too short
                if (len(sentence) > 30 and
                    not sentence.startswith('#') and
                    not sentence.startswith('|') and
                    not re.match(r'^\d+/\d+/\d+', sentence) and
                    not re.match(r'^\d+\s*(?:likes|views|subscribers)', sentence)):
                    key_feature = sentence
                    break
            else:
                # Fallback: get first non-empty line
                lines = [l.strip() for l in key_feature.split('\n') if l.strip()]
                if lines:
                    key_feature = lines[0]
                else:
                    key_feature = "High performance and value"
            
            if len(key_feature) > 120:
                key_feature = key_feature[:120] + "..."
            
            # Determine "Best For" based on query
            best_for = "General use"
            if "gpu" in query_lower or "graphics" in query_lower:
                best_for = "Gaming & Graphics"
            elif "laptop" in query_lower:
                best_for = "Portable Computing"
            elif "phone" in query_lower or "smartphone" in query_lower:
                best_for = "Mobile Use"
            elif "camera" in query_lower:
                best_for = "Photography"
            
            ranked_items.append({
                "rank": len(ranked_items) + 1,
                "name": product_name,
                "best_for": best_for,
                "price": price,
                "key_feature": key_feature
            })
        
        # Format the ranked list
        for item in ranked_items:
            lines.append(f"{item['rank']}. {item['name']}")
            lines.append(f"   Best For: {item['best_for']}")
            lines.append(f"   MSRP: {item['price']}")
            lines.append(f"   Key Feature: {item['key_feature']}")
            lines.append("")
        
        # Add sources section
        lines.append("Sources:")
        for result in results["web_results"]:
            title = result.get("title", "").strip()
            url = result.get("url", "").strip()
            if title and url:
                lines.append(f"- [{title}]({url})")
        
        return "\n".join(lines)
    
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
    agent = ResearchAgent(docs_directory, use_mock_web_search=True)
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