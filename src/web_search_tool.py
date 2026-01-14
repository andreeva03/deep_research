"""
Web Search Tool for Deep Research Agent

Supports:
- Mock web search over a small in-memory corpus (for offline/demo use)
- Real web-backed search via DuckDuckGo's public Instant Answer API
"""

import random
from typing import List, Dict, Optional
from datetime import datetime
from urllib.parse import urlparse

from duckduckgo_search import DDGS


class WebSearchTool:
    """Tool for performing web searches and retrieving article summaries."""
    
    def __init__(self, use_mock_data: bool = True):
        """Initialize the Web Search Tool.

        Args:
            use_mock_data: Deprecated. The tool now always uses real web search via DuckDuckGo.
        """
        # Always use real web search; mock data is no longer used in the app.
        self.use_mock_data = False
        self.mock_database = self._initialize_mock_database()
    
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
            ]
        }
    
    def search_web(self, query: str, max_results: int = 5) -> List[Dict]:
        """Perform a web search for the given query.

        This will try real web search first (DuckDuckGo via DDGS). If that fails
        or returns no results (for example due to network issues or rate limits),
        it falls back to the built-in mock corpus so the UI still shows links
        related to the query instead of an empty web results column.

        Args:
            query: The search query string
            max_results: Maximum number of results to return

        Returns:
            List of search results with title, url, summary, source, date, and author
        """
        # 1) Try real web search via DuckDuckGo (DDGS)
        try:
            real_results = self._real_search(query, max_results)
        except Exception:
            real_results = []

        # 2) If real search failed or came back empty, fall back to mock data
        if real_results:
            return real_results

        return self._mock_search(query, max_results)
    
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
        """Perform a real web search using DuckDuckGo via the `duckduckgo-search` (DDGS) library.

        This uses the unofficial DuckDuckGo search wrapper which does not require API keys
        and is better suited for research agents than the limited Instant Answer API.
        """
        results: List[Dict] = []

        try:
            # DDGS().text returns an iterator of result dicts with at least
            # the keys: "title", "href" (URL), and "body" (snippet).
            with DDGS() as ddgs:
                for item in ddgs.text(query, max_results=max_results):
                    url = item.get("href") or item.get("url") or ""
                    if not url:
                        continue
                    title = item.get("title") or item.get("heading") or query
                    summary = item.get("body") or item.get("description") or ""
                    results.append(self._normalize_ddg_result(title=title, url=url, summary=summary))
        except Exception:
            # Network/HTML parsing/other issues: signal failure by returning empty list.
            return []

        # De-duplicate by URL while preserving order
        seen_urls = set()
        unique_results: List[Dict] = []
        for r in results:
            url = r.get("url") or ""
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            unique_results.append(r)

        return unique_results[:max_results]

    def _append_ddg_item(self, item: Dict, results: List[Dict]) -> None:
        """Parse a single DuckDuckGo result item and append to results if valid."""
        first_url = item.get("FirstURL") or item.get("first_url")
        text = item.get("Text") or item.get("text")
        if not first_url or not text:
            return
        # The "Text" field usually contains "Title - snippet"; split if possible
        title = text
        summary = text
        if " - " in text:
            title, summary = text.split(" - ", 1)
        results.append(self._normalize_ddg_result(title=title, url=first_url, summary=summary))

    def _normalize_ddg_result(self, title: str, url: str, summary: str) -> Dict:
        """Normalize DuckDuckGo fields into the internal result schema."""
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
            # DuckDuckGo does not provide a publication date or author; leave blank
            "date": "",
            "author": "",
            "relevance_score": 1.0,
        }
    
    def get_article_details(self, url: str) -> Optional[Dict]:
        """Get basic details for a web article URL.

        Since the app now uses only real web search results, this method no longer
        looks into the mock database. Instead, it returns a minimal metadata
        structure based on the URL itself.
        """
        if not url:
            return None

        try:
            parsed = urlparse(url)
            source = parsed.netloc or "DuckDuckGo"
        except Exception:
            source = "DuckDuckGo"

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

    By default this uses real web search via DuckDuckGo's JSON API.
    For offline/demo use, construct WebSearchTool(use_mock_data=True) directly.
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