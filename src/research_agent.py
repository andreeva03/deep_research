"""
Deep Research Agent
Main agent that integrates file retrieval and web search tools for comprehensive research.

v2 workflow additions:
- deterministic planning (sub-queries)
- iterative search with quality gate
- execution trace returned to caller (additive API response fields)
"""

import json
import re
import time
from typing import List, Dict, Optional, Any, Tuple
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

    WORKFLOW_VERSION = "v2"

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

    def research(
        self,
        query: str,
        max_web_results: int = 5,
        max_file_results: int = 5,
        include_local: bool = True,
        include_web: bool = True,
    ) -> Dict[str, Any]:
        """Perform comprehensive research using both local files and web search.

        v2 addition: if include_web=True, we run a deterministic plan-then-execute
        workflow that can iterate searches across sub-queries until a quality
        gate is met or budgets are exhausted.

        Args:
            query: The research query
            max_web_results: Maximum number of web search results (used as a cap in v2)
            max_file_results: Maximum number of local file results
            include_local: Whether to include local file search
            include_web: Whether to include web search

        Returns:
            Dictionary containing research results from all sources
        """
        timestamp = datetime.now().isoformat()

        # Base response fields consumed by UI
        results: Dict[str, Any] = {
            "query": query,
            "timestamp": timestamp,
            "local_results": [],
            "web_results": [],
            "summary": "",
            "total_sources": 0,
            # v2 additive fields (UI can ignore)
            "workflow_version": self.WORKFLOW_VERSION,
            "plan": {},
            "plan_text": "",
            "execution": {},
            "quality_gate": {},
        }

        # Search local files
        if include_local:
            local_results = self.file_tool.search_documents(query, max_file_results)
            results["local_results"] = local_results
            results["total_sources"] += len(local_results)

        # Search web (v2 plan-then-execute)
        if include_web:
            effective_query = query
            if self.llm_summarizer is not None:
                effective_query = self.llm_summarizer.rewrite_query(query)

            plan = self._build_research_plan(user_query=query, effective_query=effective_query)
            plan_text = self._render_plan_text(plan)

            web_results, execution, quality_gate = self._execute_web_plan(
                plan=plan,
                max_web_results=max_web_results,
            )

            results["plan"] = plan
            results["plan_text"] = plan_text
            results["execution"] = execution
            results["quality_gate"] = quality_gate

            results["web_results"] = web_results
            results["total_sources"] += len(web_results)

        # Generate summary
        results["summary"] = self._generate_summary(results)

        # Save to history
        self.research_history.append(
            {
                "query": query,
                "timestamp": timestamp,
                "result_count": results["total_sources"],
            }
        )

        return results

    # -------------------------
    # v2 plan-then-execute flow
    # -------------------------

    def _build_research_plan(self, user_query: str, effective_query: str) -> Dict[str, Any]:
        """Create a deterministic plan that expands the query into sub-queries.

        Dimensions requested by the task:
        - metrics
        - hurdles
        - lca
        - regulation
        """
        uq = (user_query or "").strip()
        eq = (effective_query or uq).strip()
        uq_lower = uq.lower()

        def wants_metrics_or_lca() -> bool:
            tokens = [
                "metric",
                "metrics",
                "kpi",
                "kpis",
                "lca",
                "life cycle",
                "lifecycle",
                "carbon",
                "co2",
                "ghg",
                "emissions",
                "footprint",
                "energy",
                "water",
                "waste",
                "reduction",
                "%",
            ]
            return any(t in uq_lower for t in tokens)

        min_numeric_points_default = 12 if wants_metrics_or_lca() else 8

        # Deterministic sub-queries
        base = eq or uq
        sub_queries: List[Dict[str, str]] = [
            {
                "dimension": "metrics",
                "query": f"{base} metrics benchmark % reduction cost performance",
            },
            {
                "dimension": "hurdles",
                "query": f"{base} challenges hurdles barriers adoption supply chain cost",
            },
            {
                "dimension": "lca",
                "query": f"{base} LCA life cycle assessment CO2e carbon footprint results",
            },
            {
                "dimension": "regulation",
                "query": f"{base} regulation policy compliance EU US standards",
            },
        ]

        return {
            "user_query": uq,
            "effective_query": base,
            "sub_queries": sub_queries,
            "budgets": {
                "max_iterations": 4,
                "max_total_web_results": 20,
                "max_time_ms": 45000,
            },
            "quality": {
                "min_numeric_points": min_numeric_points_default,
            },
        }

    def _render_plan_text(self, plan: Dict[str, Any]) -> str:
        subs = plan.get("sub_queries") or []
        lines = [
            f"Workflow: {self.WORKFLOW_VERSION}",
            f"Effective query: {plan.get('effective_query','')}",
            "Sub-queries:",
        ]
        for idx, sq in enumerate(subs, start=1):
            lines.append(f"{idx}. ({sq.get('dimension')}) {sq.get('query')}")
        q = plan.get("quality") or {}
        budgets = plan.get("budgets") or {}
        lines.append(
            f"Quality gate: min_numeric_points={q.get('min_numeric_points')}"
        )
        lines.append(
            "Budgets: "
            f"max_iterations={budgets.get('max_iterations')}, "
            f"max_total_web_results={budgets.get('max_total_web_results')}, "
            f"max_time_ms={budgets.get('max_time_ms')}"
        )
        return "\n".join(lines)

    def _execute_web_plan(
        self,
        plan: Dict[str, Any],
        max_web_results: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
        """Iteratively search across plan sub-queries until quality gate or budgets."""
        start = time.time()

        budgets = plan.get("budgets") or {}
        quality = plan.get("quality") or {}
        max_iterations = int(budgets.get("max_iterations", 4))
        max_total_web_results = int(budgets.get("max_total_web_results", 20))
        max_time_ms = int(budgets.get("max_time_ms", 45000))

        min_numeric_points = int(quality.get("min_numeric_points", 8))

        sub_queries = list(plan.get("sub_queries") or [])
        if not sub_queries:
            sub_queries = [{"dimension": "web", "query": plan.get("effective_query") or ""}]

        # Cap each call to avoid huge bursts.
        per_call = max(1, min(int(max_web_results or 5), 5))

        accumulated: List[Dict[str, Any]] = []
        seen_urls: set[str] = set()

        numeric_examples: List[Dict[str, Any]] = []
        numeric_seen_pairs: set[Tuple[str, str]] = set()

        iterations: List[Dict[str, Any]] = []

        def elapsed_ms() -> int:
            return int((time.time() - start) * 1000)

        def budget_exhausted() -> Optional[str]:
            if elapsed_ms() >= max_time_ms:
                return "max_time_ms"
            if len(accumulated) >= max_total_web_results:
                return "max_total_web_results"
            if len(iterations) >= max_iterations:
                return "max_iterations"
            return None

        def numeric_count() -> int:
            return len(numeric_seen_pairs)

        # Iterate round-robin over sub-queries
        sq_index = 0
        while True:
            reason = budget_exhausted()
            if reason is not None:
                break
            if numeric_count() >= min_numeric_points:
                break

            sq = sub_queries[sq_index % len(sub_queries)]
            sq_index += 1

            q = (sq.get("query") or "").strip()
            dim = (sq.get("dimension") or "").strip()
            if not q:
                # Still consume an iteration to avoid infinite loop on empty plans.
                iterations.append(
                    {
                        "iteration": len(iterations) + 1,
                        "dimension": dim,
                        "query": q,
                        "new_results": 0,
                        "total_results": len(accumulated),
                        "numeric_points": numeric_count(),
                        "elapsed_ms": elapsed_ms(),
                        "note": "empty_query",
                    }
                )
                continue

            # remaining budget for results
            remaining = max_total_web_results - len(accumulated)
            call_max = max(1, min(per_call, remaining))

            raw = self.web_tool.search_web(q, call_max)

            new_results = 0
            for r in raw:
                url = (r.get("url") or r.get("link") or "").strip()
                if not url:
                    continue
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                accumulated.append(r)
                new_results += 1

                # Extract numeric points from summary/full_content
                text_bits = []
                if r.get("summary"):
                    text_bits.append(str(r.get("summary")))
                if r.get("full_content"):
                    text_bits.append(str(r.get("full_content")))
                extracted = self._extract_numeric_points("\n".join(text_bits))

                for ex in extracted:
                    pair = (ex["value"], url)
                    if pair in numeric_seen_pairs:
                        continue
                    numeric_seen_pairs.add(pair)
                    numeric_examples.append(
                        {
                            "value": ex["value"],
                            "unit": ex.get("unit", ""),
                            "context": ex.get("context", ""),
                            "url": url,
                            "dimension": dim,
                        }
                    )

                if len(accumulated) >= max_total_web_results:
                    break

            iterations.append(
                {
                    "iteration": len(iterations) + 1,
                    "dimension": dim,
                    "query": q,
                    "new_results": new_results,
                    "total_results": len(accumulated),
                    "numeric_points": numeric_count(),
                    "elapsed_ms": elapsed_ms(),
                }
            )

        stop_reason = "quality_gate_met" if numeric_count() >= min_numeric_points else budget_exhausted() or "stopped"

        quality_gate = {
            "min_numeric_points": min_numeric_points,
            "numeric_points_found": numeric_count(),
            "numeric_examples": numeric_examples[:25],
            "stop_reason": stop_reason,
            "elapsed_ms": elapsed_ms(),
        }

        execution = {
            "iterations": iterations,
            "budgets": {
                "max_iterations": max_iterations,
                "max_total_web_results": max_total_web_results,
                "max_time_ms": max_time_ms,
                "per_call_max_results": per_call,
            },
        }

        return accumulated, execution, quality_gate

    def _extract_numeric_points(self, text: str) -> List[Dict[str, str]]:
        """Extract numeric datapoints from free text.

        Tracks common patterns like:
        - 40% reduction
        - 33.7% efficiency
        - 48 hours
        - 4–10x
        - $10,000

        Returns dicts with {value, unit, context} where value is a normalized
        string representation to support dedup by (value, url).
        """
        if not text:
            return []

        t = re.sub(r"\s+", " ", str(text))

        patterns = [
            # Percentages like 33.7% / 40 %
            (r"\b(\d{1,3}(?:\.\d+)?)\s*%\b", "percent"),
            # Ranges like 4-10x / 4–10x
            (r"\b(\d+(?:\.\d+)?)\s*(?:-|–|—)\s*(\d+(?:\.\d+)?)\s*(x)\b", "multiplier_range"),
            # Multipliers like 10x
            (r"\b(\d+(?:\.\d+)?)\s*(x)\b", "multiplier"),
            # Time like 45 days / 48 hours
            (r"\b(\d+(?:\.\d+)?)\s*(days?|hours?|hrs?|minutes?|mins?|seconds?|secs?)\b", "time"),
            # Currency like $10,000 / $10.5
            (r"\$(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\b", "usd"),
        ]

        out: List[Dict[str, str]] = []

        def add(value: str, unit: str, span: Tuple[int, int]) -> None:
            s, e = span
            left = max(0, s - 60)
            right = min(len(t), e + 60)
            context = t[left:right].strip()
            out.append({"value": value, "unit": unit, "context": context})

        for pat, unit in patterns:
            for m in re.finditer(pat, t, flags=re.IGNORECASE):
                if unit == "percent":
                    value = f"{m.group(1)}%"
                    add(value=value, unit="%", span=m.span())
                elif unit == "multiplier_range":
                    value = f"{m.group(1)}-{m.group(2)}x"
                    add(value=value, unit="x", span=m.span())
                elif unit == "multiplier":
                    value = f"{m.group(1)}x"
                    add(value=value, unit="x", span=m.span())
                elif unit == "time":
                    value = f"{m.group(1)} {m.group(2)}"
                    add(value=value, unit=m.group(2), span=m.span())
                elif unit == "usd":
                    value = f"${m.group(1)}"
                    add(value=value, unit="$", span=m.span())

        # De-dup within the same text chunk
        seen = set()
        deduped: List[Dict[str, str]] = []
        for item in out:
            k = (item.get("value") or "", item.get("unit") or "")
            if k in seen:
                continue
            seen.add(k)
            deduped.append(item)

        return deduped

    def _is_ranking_query(self, query: str) -> bool:
        """Check if the query is asking for a ranking/list of items."""
        query_lower = query.lower()
        ranking_patterns = ["top ", "best ", "ranked", "ranking", "list of"]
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
                print(f"[LLM summariser error] Falling back to heuristic summary: {e}")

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
            lines.append(
                f"- Local coverage: {local_count} document(s) from your research folder."
            )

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
            local_points = self._extract_local_points(
                results["local_results"], results["query"]
            )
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
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "this",
            "that",
            "these",
            "those",
            "it",
            "its",
            "as",
            "from",
            "about",
            "into",
            "over",
            "after",
            "more",
            "most",
            "other",
            "some",
            "such",
            "no",
            "nor",
            "not",
            "only",
            "own",
            "same",
            "so",
            "than",
            "too",
            "very",
            "can",
            "will",
            "just",
        }

        content_tokens = [t for t in tokens if t and t not in stopwords and len(t) > 2]
        if not content_tokens:
            return []

        # Unigram counts
        unigram_counts = Counter(content_tokens)

        # Bigram counts (two-word phrases) for additional color
        bigrams = [
            f"{content_tokens[i]} {content_tokens[i + 1]}" for i in range(len(content_tokens) - 1)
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
        """Generate a ranking-style summary for queries asking for top/best lists.

        User-facing issues this method addresses:
        - Ranking must be exact (e.g. "top 5" -> output 1..5, no extras).
        - Avoid repeating/duplicating sources and show *web sources only* in the
          sources list (local docs are already shown separately by the UI).

        Note: This is a heuristic summariser. It does not claim the items are
        ranked by a global benchmark unless the sources explicitly state so.
        """
        import re

        query = (results.get("query") or "").strip()
        query_lower = query.lower()

        web_results = list(results.get("web_results") or [])
        local_results = list(results.get("local_results") or [])

        web_count = len(web_results)
        local_count = len(local_results)

        def desired_rank_count() -> int:
            """Infer requested N from the query. Default to 5."""
            m = re.search(r"\btop\s*(\d{1,2})\b", query_lower)
            if m:
                try:
                    n = int(m.group(1))
                    if 1 <= n <= 20:
                        return n
                except ValueError:
                    pass

            m = re.search(r"\b(\d{1,2})\s*(?:best|top)\b", query_lower)
            if m:
                try:
                    n = int(m.group(1))
                    if 1 <= n <= 20:
                        return n
                except ValueError:
                    pass

            return 5

        target_n = desired_rank_count()

        # Intro paragraph: keep it generic and avoid asserting a specific ranking basis
        # unless we can detect a clear one.
        if "supercomputer" in query_lower or "supercomputers" in query_lower:
            intro = (
                f"Based on {web_count + local_count} sources found for '{query}', "
                f"here is an exact top {target_n} list of supercomputers mentioned across the results."
            )
        else:
            intro = (
                f"Based on {web_count + local_count} sources found for '{query}', "
                f"here is an exact top {target_n} list of items surfaced across the results."
            )

        lines: List[str] = [intro, ""]

        # Extract ranked items from web results (prefer web for ranking queries).
        ranked_items: List[Dict[str, str]] = []
        seen = set()

        def clean_name(name: str) -> str:
            n = (name or "").strip()
            n = re.sub(r"\s+", " ", n)
            return n

        # Basic entity extraction for supercomputer queries.
        def extract_supercomputer_name(title: str, summary: str) -> str:
            """Heuristic: try to pull the system name from title/summary."""
            t = (title or "").strip()
            s = (summary or "").strip()

            # Common patterns: "1. Frontier", "Frontier (ORNL)", etc.
            # Try numbered list in title
            m = re.search(r"^\s*\d+\.\s*([^\-\|:]+)", t)
            if m:
                return clean_name(m.group(1))

            # Try "Name — ..." / "Name | ..." / "Name: ..."
            head = re.split(r"\s*[\-|\||:]\s*", t, maxsplit=1)[0]
            if head and len(head) >= 3:
                return clean_name(head)

            # Fallback: attempt to find a capitalized token sequence from summary
            m = re.search(
                r"\b([A-Z][A-Za-z0-9+\-]*(?:\s+[A-Z][A-Za-z0-9+\-]*){0,3})\b", s
            )
            if m:
                return clean_name(m.group(1))

            return clean_name(t) or "Unknown"

        def pick_key_feature(title: str, summary: str) -> str:
            text = (summary or title or "").strip()
            if not text:
                return ""
            # strip markdown-ish noise
            text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
            text = re.sub(r"`([^`]*)`", r"\1", text)
            text = re.sub(r"\s+", " ", text).strip()
            # take first ~140 chars sentence-ish
            parts = [p.strip() for p in re.split(r"[.!?]", text) if p.strip()]
            chosen = ""
            for p in parts:
                if len(p) >= 25:
                    chosen = p
                    break
            if not chosen:
                chosen = text
            if len(chosen) > 140:
                chosen = chosen[:137].rstrip() + "..."
            return chosen

        for r in web_results[:20]:
            if len(ranked_items) >= target_n:
                break

            title = (r.get("title") or "").strip()
            summary = (r.get("summary") or "").strip()

            if "supercomputer" in query_lower or "supercomputers" in query_lower:
                name = extract_supercomputer_name(title, summary)
                best_for = "HPC / scientific computing"
            else:
                # generic fallback: title header as name
                name = clean_name(re.split(r"\s*[\-|\||:]\s*", title, maxsplit=1)[0]) or "Unknown"
                best_for = "General use"

            if not name or name.lower() in {"unknown", "source"}:
                continue

            key = re.sub(r"\W+", " ", name.lower()).strip()
            if not key or key in seen:
                continue
            seen.add(key)

            ranked_items.append(
                {
                    "rank": str(len(ranked_items) + 1),
                    "name": name,
                    "best_for": best_for,
                    "price": "N/A",
                    "key_feature": pick_key_feature(title, summary)
                    or "Mentioned as a leading system in current lists.",
                }
            )

        # If we couldn't find enough unique items, fill with placeholders so the
        # user still gets exactly N ranks.
        while len(ranked_items) < target_n:
            ranked_items.append(
                {
                    "rank": str(len(ranked_items) + 1),
                    "name": "(insufficient unique names in sources)",
                    "best_for": "N/A",
                    "price": "N/A",
                    "key_feature": "Not enough distinct system names were extracted from the returned web results to fill this slot.",
                }
            )

        for item in ranked_items[:target_n]:
            lines.append(f"{item['rank']}. {item['name']}")
            lines.append(f"   Best For: {item['best_for']}")
            lines.append(f"   MSRP: {item['price']}")
            lines.append(f"   Key Feature: {item['key_feature']}")
            lines.append("")

        # Add sources section: WEB ONLY, deduped by URL.
        lines.append("Web sources")
        seen_urls = set()
        for r in web_results:
            title = (r.get("title") or "").strip()
            url = (r.get("url") or r.get("link") or "").strip()
            if not title or not url:
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            lines.append(f"- [{title}]({url})")

        return "\n".join(lines)

    def get_document_details(self, filename: str) -> Optional[Dict]:
        """Get detailed information about a local document."""
        doc = self.file_tool.get_document(filename)
        if doc:
            excerpts = self.file_tool.get_relevant_excerpts("", doc)
            return {**doc, "excerpts": excerpts}
        return None

    def get_article_details(self, url: str) -> Optional[Dict]:
        """Get detailed information about a web article."""
        return self.web_tool.get_article_details(url)

    def list_local_documents(self) -> List[Dict]:
        """List all available local documents."""
        return self.file_tool.list_documents()

    def add_local_document(self, filename: str, content: str) -> bool:
        """Add a new document to the local research directory."""
        return self.file_tool.add_document(filename, content)

    def refresh_local_index(self) -> None:
        """Refresh the local document index."""
        self.file_tool.refresh_index()

    def get_research_history(self, limit: int = 10) -> List[Dict]:
        """Get the research history."""
        return self.research_history[-limit:]

    def export_results(self, results: Dict, output_path: str) -> bool:
        """Export research results to a JSON file."""
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            return True
        except Exception as e:
            print(f"Error exporting results: {e}")
            return False

    def compare_sources(self, query: str) -> Dict[str, Any]:
        """Compare local and web sources for a given query."""
        results = self.research(query, include_local=True, include_web=True)

        comparison = {
            "query": query,
            "local_count": len(results["local_results"]),
            "web_count": len(results["web_results"]),
            "local_sources": [r["filename"] for r in results["local_results"]],
            "web_sources": [r["title"] for r in results["web_results"]],
            "overlap_analysis": self._analyze_overlap(results),
        }

        return comparison

    def _analyze_overlap(self, results: Dict) -> Dict:
        """Analyze overlap between local and web sources."""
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
        common_words = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
        }

        overlap = (local_keywords & web_keywords) - common_words

        return {"common_keywords": list(overlap)[:10], "overlap_count": len(overlap)}


def conduct_research(query: str, docs_directory: str = "research_docs", max_results: int = 5) -> Dict[str, Any]:
    """Convenience function for conducting research."""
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
