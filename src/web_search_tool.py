"""
Web Search Tool for Deep Research Agent

Provides a pluggable search layer that can work in two modes:
- Mock web search over a small in-memory corpus (for offline/tests/demo)
- Real web search with full content extraction via Tavily + web scraping

The goal is to keep the tool fully deterministic and non-LLM-driven while
still enabling reasonably deep research when combined with the local
FileRetrievalTool and the ResearchAgent heuristics.
"""

import random
import re
from typing import List, Dict, Optional
from urllib.parse import urlparse
import os

from tavily import TavilyClient
try:
    from src.web_scraper import WebScraper
except ModuleNotFoundError:
    from web_scraper import WebScraper


class WebSearchTool:
    """Tool for performing web searches and retrieving article summaries.

    Two modes:
    - Mock web search over an in-memory corpus (for offline/tests)
    - Real web search via Tavily (for live data)
    """

    def __init__(self, use_mock_data: bool = False, fetch_full_content: bool = False):
        """Initialize the Web Search Tool.

        Args:
            use_mock_data: If True, force use of the built-in mock corpus only.
                           If False (default), use real web search and fall back
                           to the mock corpus only when necessary.
            fetch_full_content: If True, fetch full article content from URLs.
                                If False (default), only use search snippets.
        """
        self.use_mock_data = bool(use_mock_data)
        self.fetch_full_content = bool(fetch_full_content)
        self.mock_database = self._initialize_mock_database()
        self.scraper = WebScraper() if fetch_full_content else None

    def _initialize_mock_database(self) -> Dict[str, List[Dict]]:
        """Initialize mock database of articles for various topics."""
        return {
            "sustainable packaging": [
                {
                    "title": "The Rise of Biodegradable Packaging in E-commerce 2025",
                    "url": "https://example.com/biodegradable-packaging-2025",
                    "summary": "E-commerce companies are increasingly adopting biodegradable packaging solutions made from plant-based materials like cornstarch, mushrooms, and seaweed. Major retailers report 40% reduction in plastic waste since 2023.",
                    "source": "EcoCommerce Weekly",
                    "date": "2025-01-10",
                    "author": "Sarah Green"
                },
                {
                    "title": "Mushroom-Based Packaging: The Future of Sustainable Shipping",
                    "url": "https://example.com/mushroom-packaging",
                    "summary": "Mycelium-based packaging materials are gaining traction as a sustainable alternative to polystyrene. Companies like Ecovative Design report that mushroom packaging decomposes within 45 days in home composting conditions.",
                    "source": "Sustainable Materials Journal",
                    "date": "2024-12-15",
                    "author": "Dr. Michael Chen"
                },
                {
                    "title": "Circular Economy Models Transform E-commerce Packaging",
                    "url": "https://example.com/circular-economy-packaging",
                    "summary": "Reusable packaging programs are being piloted by major e-commerce platforms. Customers can return packaging for reuse, with some programs achieving 85% return rates and reducing single-use packaging by 60%.",
                    "source": "Green Business Review",
                    "date": "2025-01-05",
                    "author": "Emma Rodriguez"
                },
                {
                    "title": "AI-Optimized Packaging Reduces Material Waste by 35%",
                    "url": "https://example.com/ai-packaging-optimization",
                    "summary": "Artificial intelligence is being used to design minimal packaging that still protects products. Algorithms analyze product dimensions and shipping conditions to create optimal packaging solutions.",
                    "source": "Tech Sustainability Report",
                    "date": "2024-11-20",
                    "author": "James Wilson"
                },
                {
                    "title": "Consumer Demand Drives Sustainable Packaging Adoption",
                    "url": "https://example.com/consumer-demand-sustainable",
                    "summary": "Surveys show 78% of consumers prefer sustainable packaging and are willing to pay up to 10% more for eco-friendly options. This consumer pressure is accelerating adoption across all e-commerce sectors.",
                    "source": "Consumer Insights Quarterly",
                    "date": "2025-01-08",
                    "author": "Lisa Park"
                }
            ],
            "artificial intelligence": [
                {
                    "title": "Large Language Models Transform Customer Service",
                    "url": "https://example.com/llm-customer-service",
                    "summary": "LLMs are revolutionizing customer service with 24/7 availability and personalized responses. Companies report 50% reduction in support costs while maintaining 95% customer satisfaction.",
                    "source": "AI Business Review",
                    "date": "2025-01-12",
                    "author": "Alex Kumar"
                },
                {
                    "title": "AI in Healthcare: Diagnostic Accuracy Improvements",
                    "url": "https://example.com/ai-healthcare-diagnostics",
                    "summary": "AI-powered diagnostic tools now achieve 98% accuracy in detecting certain cancers, surpassing human specialists in some cases. Integration with electronic health records is accelerating adoption.",
                    "source": "Medical AI Journal",
                    "date": "2024-12-01",
                    "author": "Dr. Patricia Moore"
                }
            ],
            "renewable energy": [
                {
                    "title": "Solar Panel Efficiency Reaches New Record in 2025",
                    "url": "https://example.com/solar-efficiency-record",
                    "summary": "Perovskite solar cells have achieved 33.7% efficiency in laboratory conditions, bringing commercial viability closer. This could reduce solar energy costs by 40% within the next five years.",
                    "source": "Energy Technology News",
                    "date": "2025-01-15",
                    "author": "Robert Zhang"
                },
                {
                    "title": "Wind Energy Storage Solutions Advance",
                    "url": "https://example.com/wind-energy-storage",
                    "summary": "New compressed air energy storage systems are making wind power more reliable. These systems can store energy for up to 48 hours, addressing intermittency concerns.",
                    "source": "Renewable Energy Weekly",
                    "date": "2024-11-28",
                    "author": "Maria Santos"
                }
            ],
            "small language models on-device inference": [
                {
                    "title": "State of Small Language Models for On-Device Inference in 2025",
                    "url": "https://example.com/slm-on-device-2025-overview",
                    "summary": "By 2025 small language models between 1B and 8B parameters are routinely deployed on consumer hardware, including smartphones and laptops with integrated NPUs. Quantization techniques like 4-bit and 8-bit, plus efficient transformer variants, make on-device inference practical for chat, code assistance, and summarization without a constant network connection.",
                    "source": "Edge AI Review",
                    "date": "2025-02-10",
                    "author": "Nina Patel"
                },
                {
                    "title": "Hardware Trends Enabling On-Device Small Language Models",
                    "url": "https://example.com/slm-hardware-trends-2025",
                    "summary": "Mobile SoCs and consumer GPUs released in 2024–2025 ship with dedicated AI accelerators delivering tens of TOPS at single-digit watt budgets. This hardware, combined with optimized runtimes like GGML and ONNX Runtime, allows real-time inference of small language models for autocomplete, translation, and privacy-preserving assistants.",
                    "source": "On-Device ML Report",
                    "date": "2025-01-22",
                    "author": "Laura Schmidt"
                },
                {
                    "title": "Model Compression Techniques for Edge-Deployed LMs",
                    "url": "https://example.com/slm-compression-techniques",
                    "summary": "To fit language models on edge devices in 2025, practitioners combine quantization, pruning, knowledge distillation, and low-rank adapters. These techniques reduce memory footprint by 4–10x while preserving task accuracy closely enough for autocomplete, classification, and basic reasoning workloads.",
                    "source": "Efficient AI Journal",
                    "date": "2024-12-18",
                    "author": "Dr. Marco Alvarez"
                },
                {
                    "title": "Privacy and Latency Benefits of On-Device Small LMs",
                    "url": "https://example.com/slm-privacy-latency",
                    "summary": "Running small language models directly on user devices in 2025 reduces median latency by 40–70% compared to cloud-only setups and keeps sensitive text local. Product teams use hybrid designs where small on-device models handle routine queries, while larger cloud models are reserved for complex or high-accuracy tasks.",
                    "source": "Applied Privacy Quarterly",
                    "date": "2025-03-01",
                    "author": "James O'Connor"
                }
            ]
        }
    def search_web(self, query: str, max_results: int = 5) -> List[Dict]:
        """Perform a web search for the given query.

        Args:
            query: The search query string
            max_results: Maximum number of results to return

        Returns:
            List of search results with title, url, summary, source, date, and author
        """
        if self.use_mock_data:
            return self._mock_search(query, max_results)

        return self._real_search(query, max_results)
    
    
    def _mock_search(self, query: str, max_results: int) -> List[Dict]:
        """
        Perform a mock search using the internal database.
        
        Args:
            query: The search query string
            max_results: Maximum number of results to return
            
        Returns:
            List of mock search results
        """
        query_lower = query.lower()
        results = []
        
        # Search through mock database for matching topics
        for topic, articles in self.mock_database.items():
            if topic.lower() in query_lower or any(keyword in query_lower for keyword in topic.split()):
                for article in articles:
                    results.append({
                        **article,
                        "relevance_score": self._calculate_relevance(query, article)
                    })

        # If we didn't match any topic at all, return an empty list.
        # The mock corpus is intentionally limited; unknown queries should
        # not fabricate unrelated "web" sources.
        #
        # NOTE: This preserves the test expectation that some unrelated
        # queries (e.g. "quantum entanglement") return [].
        
        # Sort by relevance and limit results
        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return results[:max_results]
    
    def _calculate_relevance(self, query: str, article: Dict) -> float:
        """Calculate a relevance score for an article based on the query."""
        query_words = set(query.lower().split())
        title_words = set(article["title"].lower().split())
        summary_words = set(article["summary"].lower().split())

        title_match = len(query_words & title_words) / max(len(query_words), 1)
        summary_match = len(query_words & summary_words) / max(len(query_words), 1)

        return (title_match * 0.7 + summary_match * 0.3) * random.uniform(0.8, 1.0)

    def _real_search(self, query: str, max_results: int) -> List[Dict]:
        """Perform a real web search using the Tavily API.

        Tavily returns structured results (title, url, content, score, etc.)
        so we can keep rich metadata for deep research and citations while
        still post-processing for English bias and relevance.

        Note on query length:
        - Some providers enforce short query limits (often ~400 chars).
        - If the user types a very long prompt in the UI, we truncate before
          calling Tavily to avoid hard failures.
        """
        raw_results: List[Dict] = []

        # Defensive: avoid upstream query-length hard errors.
        # Keep enough length for real search intent while staying under typical limits.
        max_len = int(os.getenv("WEB_QUERY_MAX_CHARS") or 380)
        if max_len > 0 and len(query) > max_len:
            query = query[:max_len].rstrip()

        # 1) Build a more focused query by extracting any explicit key
        #    phrases inside parentheses, e.g. (GDPR, AI Act).
        effective_query = query

        import re as _re
        paren = _re.findall(r"\(([^)]*)\)", query)
        key_bits: List[str] = []
        for group in paren:
            for part in group.replace("/", " ").replace(",", " ").split():
                cleaned = part.strip()
                if cleaned:
                    key_bits.append(cleaned)

        # Strong terms: things like "GDPR", "AI Act" should have extra weight.
        strong_terms = {kb.lower() for kb in key_bits if len(kb) > 2}

        if key_bits:
            # Combine main query words with extracted key bits to steer the
            # search towards the core entities rather than generic context.
            effective_query = " ".join(sorted(set(
                list(_re.findall(r"\w+", query)) + key_bits
            )))

        # 2) Call Tavily. Prefer environment variable for the API key, but
        # fall back to the provided dev key if not set so the app works
        # out-of-the-box on your machine.
        api_key = os.environ.get("TAVILY_API_KEY", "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")
        client = TavilyClient(api_key=api_key)

        tavily_results = client.search(
            query=effective_query,
            search_depth="advanced",
            max_results=max_results * 2,  # fetch extras for filtering
            include_answer=False,
        )

        # The Tavily client typically returns a dict with a "results" key,
        # but may also return a bare list in some versions. Normalise to a
        # list of dicts and defensively skip any unexpected items.
        if isinstance(tavily_results, dict):
            items = tavily_results.get("results") or []
        else:
            items = tavily_results or []

        for item in items:
            if not isinstance(item, dict):
                continue
            url = item.get("url") or ""
            if not url:
                continue
            title = item.get("title") or query
            # Tavily uses "content" for the main snippet/body text.
            summary = item.get("content") or ""
            # Normalise into our internal schema early so later logic is
            # independent of the upstream provider.
            raw_results.append(
                {
                    "title": title,
                    "url": url,
                    "summary": summary,
                    "source": item.get("source") or urlparse(url).netloc or "tavily",
                    "date": item.get("published_date") or "",
                    "author": "",
                    "relevance_score": float(item.get("score") or 1.0),
                }
            )

        if not raw_results:
            return []

        # 2) Score each result for "English-likeness" using simple heuristics.
        def english_score(r: Dict) -> float:
            text = f"{r.get('title','')} {r.get('summary','')}".lower()
            if not text:
                return 0.0
            # Ratio of basic ASCII letters to total chars. This heavily
            # penalises CJK and other non-Latin scripts so they don't
            # dominate when you're researching in English.
            ascii_letters = sum(1 for ch in text if 'a' <= ch <= 'z' or ch == ' ')
            ratio = ascii_letters / max(len(text), 1)
            # Presence of very common English stopwords
            common_en = ["the", "and", "of", "in", "for", "to"]
            stopword_hits = sum(1 for w in common_en if w in text)
            return ratio + 0.1 * stopword_hits

        # 3) De-duplicate by URL while preserving the best English-biased score.
        seen: Dict[str, Dict] = {}
        for r in raw_results:
            url = r.get("url") or ""
            if not url:
                continue
            score = english_score(r)
            if url not in seen or score > seen[url]["_en_score"]:
                r["_en_score"] = score
                seen[url] = r

        unique_results = list(seen.values())

        # 4) Re-rank results by how well they match the query terms, so that
        # pages explicitly mentioning key phrases (e.g. "GDPR", "AI Act")
        # bubble to the top instead of generic SEO content.
        query_tokens = set(re.findall(r"\w+", query.lower()))

        # Pre-compute a simple term-frequency "query vector" over its tokens.
        query_tf: Dict[str, int] = {}
        for t in query_tokens:
            query_tf[t] = query_tf.get(t, 0) + 1

        def cosine_with_query(text: str) -> float:
            """Compute cosine similarity between the query and a result snippet.

            This is a lightweight vector-space model over the query tokens only:
            we treat the query and the snippet as vectors in the space of
            query words and compute cosine similarity. No external ML
            dependency is required, but we still get a true vector score.
            """
            if not text or not query_tokens:
                return 0.0
            doc_tf: Dict[str, int] = {}
            for tok in re.findall(r"\w+", text.lower()):
                if tok in query_tokens:
                    doc_tf[tok] = doc_tf.get(tok, 0) + 1
            if not doc_tf:
                return 0.0
            # Compute cosine similarity
            num = 0.0
            q_norm = 0.0
            d_norm = 0.0
            for t, qv in query_tf.items():
                dv = doc_tf.get(t, 0)
                num += qv * dv
                q_norm += qv * qv
                d_norm += dv * dv
            if q_norm == 0.0 or d_norm == 0.0:
                return 0.0
            import math
            return num / (math.sqrt(q_norm) * math.sqrt(d_norm))

        def relevance_boost(r: Dict) -> float:
            text = f"{r.get('title','')} {r.get('summary','')}".lower()
            if not text or not query_tokens:
                return 0.0
            doc_tokens = set(re.findall(r"\w+", text))
            overlap = len(query_tokens & doc_tokens) / max(len(query_tokens), 1)
            # Extra boost if the full query (or large parts) appear as a substring
            phrase_boost = 0.3 if query.lower() in text else 0.0
            # Strong boost if key regulatory terms (e.g. "gdpr", "ai act")
            # appear in the title or summary.
            strong_hits = 0
            for term in strong_terms:
                if term and term in text:
                    strong_hits += 1
            strong_boost = strong_hits * 1.5
            # Vector-space cosine similarity between query and snippet
            vector_score = cosine_with_query(text)
            # Heuristic blend: lexical/English signals + vector score
            return overlap * 1.5 + phrase_boost + strong_boost + vector_score * 2.0

        for r in unique_results:
            r["_final_score"] = r.get("_en_score", 0.0) + relevance_boost(r)

        # 5) Filter out clearly non-English / off-topic pages using
        # conservative thresholds so your LLM sees mostly relevant
        # English contexts instead of random SEO or CJK content.
        filtered = [
            r
            for r in unique_results
            if r.get("_en_score", 0.0) >= 0.6  # require mostly ASCII + EN words
            and r.get("_final_score", 0.0) > 0.0  # must mention at least one query term
        ]

        # If filtering is too aggressive and we end up with nothing, fall
        # back to the unfiltered list so the UI still shows *something*.
        ranked = filtered if filtered else unique_results

        ranked.sort(key=lambda r: r.get("_final_score", 0.0), reverse=True)

        # Strip internal scoring fields before returning.
        for r in ranked:
            r.pop("_en_score", None)
            r.pop("_final_score", None)

        # Fetch full content from URLs if enabled
        if self.fetch_full_content and self.scraper:
            for r in ranked[:max_results]:
                url = r.get("url", "")
                if url:
                    scraped = self.scraper.fetch_content(url)
                    if scraped and scraped.get("content"):
                        r["full_content"] = scraped["content"]
                        r["word_count"] = scraped.get("word_count", 0)
                        # Update summary with full content if available
                        if scraped.get("content"):
                            r["summary"] = scraped["content"][:2000]  # Use first 2000 chars as summary

        return ranked[:max_results]

    def _normalize_ddg_result(self, title: str, url: str, summary: str) -> Dict:
        """Deprecated: kept for backwards-compatibility; no longer used.

        Historically, this normalised DuckDuckGo fields into the
        internal result schema. Tavily now provides structured output
        directly, so this helper is unused but left in place in case
        you want to reintroduce DDG as a secondary provider.
        """
        try:
            parsed = urlparse(url)
            source = parsed.netloc or "DuckDuckGo"
        except Exception:
            source = "DuckDuckGo"

        return {
            "title": title,
            "url": url,
            "summary": summary,
            "source": source,
            "date": "",
            "author": "",
            "relevance_score": 1.0,
        }

    def get_article_details(self, url: str) -> Optional[Dict]:
        """Get basic details for a web article URL.

        If ``fetch_full_content=True`` was enabled for this tool instance, we will
        attempt to fetch and return full text; otherwise we return lightweight
        URL-derived metadata.
        """
        if not url:
            return None

        # Mock mode: look up the article in the in-memory corpus.
        if self.use_mock_data:
            for articles in self.mock_database.values():
                for article in articles:
                    if article.get("url") == url:
                        summary = article.get("summary") or ""
                        return {
                            "title": article.get("title", ""),
                            "url": url,
                            "summary": summary,
                            "source": article.get("source", ""),
                            "date": article.get("date", ""),
                            "author": article.get("author", ""),
                            "full_content": summary,
                            "word_count": len(summary.split()) if summary else 0,
                        }
            return None

        # Real mode: fetch full content if enabled.
        if self.fetch_full_content and self.scraper:
            scraped = self.scraper.fetch_content(url)
            if scraped and scraped.get("content"):
                try:
                    source = urlparse(url).netloc or "web"
                except Exception:
                    source = "web"
                content = scraped.get("content") or ""
                return {
                    "title": scraped.get("title") or url,
                    "url": url,
                    "summary": content[:2000],
                    "source": source,
                    "date": scraped.get("date") or "",
                    "author": scraped.get("author") or "",
                    "full_content": content,
                    "word_count": int(scraped.get("word_count") or len(content.split()) or 0),
                }

        # Lightweight fallback.
        try:
            source = urlparse(url).netloc or "web"
        except Exception:
            source = "web"

        return {
            "title": url,
            "url": url,
            "summary": "",
            "source": source,
            "date": "",
            "author": "",
            "full_content": "",
            "word_count": 0,
        }


def search_web(query: str, max_results: int = 5) -> List[Dict]:
    """Convenience function for web search.

    Uses real web search by default.
    """
    tool = WebSearchTool(use_mock_data=False)
    return tool.search_web(query, max_results)


if __name__ == "__main__":
    # Test the web search tool
    print("Testing Web Search Tool")
    print("=" * 50)
    
    results = search_web("sustainable packaging e-commerce 2025", max_results=3)
    
    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"  Title: {result['title']}")
        print(f"  Source: {result['source']}")
        print(f"  Date: {result['date']}")
        print(f"  URL: {result['url']}")
        print(f"  Summary: {result['summary']}")
        print(f"  Relevance: {result['relevance_score']:.2f}")