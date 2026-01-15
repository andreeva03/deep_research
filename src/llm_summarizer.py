"""LLM-powered summarisation for Deep Research Agent using LangChain + GLM API.

This module is optional: it is only used when ``ResearchAgent`` is created with
``use_llm=True``. By default, the agent still uses its deterministic
(non-ML) summariser to keep behaviour and tests stable.

Requirements (already added to requirements.txt):
- langchain
- langchain-openai
- python-dotenv

You can use either:

A) Zhipu AI / GLM (default)
- Set:
    GLM_API_KEY=your_api_key_here
- Optional:
    LLM_PROVIDER=glm
    LLM_MODEL=glm-4

B) OpenAI (recommended for deep research)
- Set:
    OPENAI_API_KEY=your_api_key_here
- Optional:
    LLM_PROVIDER=openai
    LLM_MODEL=o4-mini-deep-research
    OPENAI_BASE_URL=https://api.openai.com/v1

"""

from __future__ import annotations

import os
from typing import List, Dict, Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file
load_dotenv()


class LLMSummarizer:
    """Small LangChain wrapper that talks to GLM API (Zhipu AI).

    The goal is to mirror the structure expected by the frontend formatter:
    headings like "Overview" and bullet points under those headings. That
    way you can simply toggle ``use_llm=True`` on ``ResearchAgent`` without
    having to change the UI code.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        """Configure the underlying LLM client.

        This project started with GLM-only support. It now supports a small
        provider switch so you can run high-quality summarisation (e.g.
        `o4-mini-deep-research`) without changing the rest of the agent.

        Provider selection order:
        - `provider` param
        - `LLM_PROVIDER` env var
        - default: `glm`

        Model selection order:
        - `model_name` param
        - `LLM_MODEL` env var
        - provider default

        Key selection:
        - `api_key` param
        - provider-specific env var

        Supported providers:
        - `glm`    (Zhipu BigModel)
        - `openai` (OpenAI-compatible API)
        """

        provider = (provider or os.getenv("LLM_PROVIDER") or "glm").strip().lower()

        if model_name is None:
            model_name = os.getenv("LLM_MODEL")

        if provider == "openai":
            if model_name is None:
                model_name = "o4-mini-deep-research"

            if base_url is None:
                base_url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"

            if api_key is None:
                api_key = os.getenv("OPENAI_API_KEY")

            if not api_key:
                raise ValueError(
                    "OpenAI API key not found. Please set OPENAI_API_KEY "
                    "environment variable or pass api_key parameter."
                )

            self.llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                api_key=api_key,
                base_url=base_url,
            )

        else:
            # Default to GLM
            if model_name is None:
                model_name = "glm-4"

            if base_url is None:
                base_url = "https://open.bigmodel.cn/api/paas/v4/"

            if api_key is None:
                api_key = os.getenv("GLM_API_KEY")

            if not api_key:
                raise ValueError(
                    "GLM API key not found. Please set GLM_API_KEY "
                    "environment variable or pass api_key parameter."
                )

            self.llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                api_key=api_key,
                base_url=base_url,
            )

        # Standard prompt for normal research queries
        template = """You are a research assistant.

User query: {query}

Collected sources (web + local):
{sources}

Create a structured answer with these sections:

Overview
- Found X source(s) for 'query'.
- Web coverage: X article(s) from the open web.
- Local coverage: X document(s) from your research folder.

Key points from web articles
- [bullet points]

Key points from local documents
- [bullet points]

Most frequent keywords and phrases across sources
- [keywords]

RULES:
- Always answer in English
- Use facts from sources, don't invent
"""

        # Specialized prompt for ranking queries
        ranking_template = """You are a research assistant that creates ranked product lists.

User query: {query}

Collected sources (web + local):
{sources}

Create a ranked list with this EXACT format:

[Intro paragraph: 2-3 sentences about market context, recent developments, and ranking criteria]

1. [PRODUCT NAME]
Best For: [use case] [detailed description paragraph about the product's performance, positioning, and notable aspects - 2-3 sentences]

MSRP: $[price or range]

Key Feature: [standout feature]

2. [PRODUCT NAME]
Best For: [use case] [detailed description paragraph about the product's performance, positioning, and notable aspects - 2-3 sentences]

MSRP: $[price or range]

Key Feature: [standout feature]

[Continue numbered list for 5-10 items]

Sources:
- [Article Title](URL)
- [Article Title](URL)

RULES:
- Always answer in English
- Use facts from sources, don't invent
- Include URLs only from the sources provided
- The description should be on the same line as "Best For:"
- Include specific performance metrics when available
- Mention recent market developments in the intro
"""

        # Prompt used for long-form research summaries
        self.prompt = PromptTemplate.from_template(template)
        
        # Prompt used for ranking queries
        self.ranking_prompt = PromptTemplate.from_template(ranking_template)

        # Prompt used to rewrite the user's natural-language question into
        # a concise, search-engine-friendly query that works well with
        # DuckDuckGo. This lets the LLM act as a smart query router so the
        # agent hits more relevant pages and avoids vague SERP noise.
        query_template = """You are optimising queries for an English web search engine.

Rewrite the user's research question into a concise search query that a
developer would type into DuckDuckGo to find high-quality, technical
articles and documentation.

Constraints:
- Answer ONLY with the rewritten query, no explanations.
- Prefer English terms and well-known entities.
- Expand important acronyms (e.g. "GDPR data processing obligations 2024").
- Include 3–8 key phrases maximum.

User question: {query}

Search query:"""

        self.query_prompt = PromptTemplate.from_template(query_template)
        self.parser = StrOutputParser()

    def _format_sources(
        self, web_results: List[Dict], local_results: List[Dict]
    ) -> str:
        """Turn raw web/local result dicts into a compact text block.

        The idea is to stay light: just enough detail for the LLM to
        understand the main points without exceeding context limits.
        When full_content is available, use it for deeper analysis.
        """

        lines: List[str] = []

        if web_results:
            lines.append("[Web sources]")
            for idx, r in enumerate(web_results[:10], start=1):
                title = (r.get("title") or "").strip()
                url = (r.get("url") or r.get("link") or "").strip()
                
                # Use full content if available, otherwise use summary
                if r.get("full_content"):
                    content = r.get("full_content", "").strip()
                    # Limit content to avoid exceeding context limits
                    # Use first 3000 characters for detailed analysis
                    snippet = content[:3000] if len(content) > 3000 else content
                else:
                    snippet = (r.get("summary") or "").strip()
                
                lines.append(f"{idx}. {title}")
                lines.append(f"   Content: {snippet}")
                if url:
                    lines.append(f"   URL: {url}")

        if local_results:
            if lines:
                lines.append("")
            lines.append("[Local documents]")
            for idx, r in enumerate(local_results[:10], start=1):
                filename = (r.get("filename") or "").strip()
                preview = (r.get("preview") or r.get("content") or "").strip()
                snippet = preview.split(". ")[0].strip()
                lines.append(f"{idx}. {filename}: {snippet}")

        return "\n".join(lines) if lines else "(no additional sources)"

    def rewrite_query(self, query: str) -> str:
        """Rewrite a user question into a search-engine-friendly query.

        This uses the GLM API via LangChain to turn a
        verbose or ambiguous research question into a compact query string
        that works better with DDG/other search engines. The backend can
        call this before hitting the web search tool.
        """

        try:
            chain = self.query_prompt | self.llm | self.parser
            rewritten = chain.invoke({"query": query}).strip()
            # Be conservative: if the LLM returns something empty or
            # obviously broken, fall back to the original query.
            if not rewritten:
                return query
            # Use only the first line to avoid any accidental extra text.
            first_line = rewritten.splitlines()[0].strip()
            return first_line or query
        except Exception as e:  # pragma: no cover - defensive path
            print(f"[LLM query rewrite error] Using original query: {e}")
            return query

    def _is_ranking_query(self, query: str) -> bool:
        """Check if the query is asking for a ranking/list of items."""
        query_lower = query.lower()
        ranking_patterns = [
            "top ", "best ", "ranked", "ranking", "list of"
        ]
        return any(pattern in query_lower for pattern in ranking_patterns)
    
    def summarize(
        self,
        query: str,
        web_results: List[Dict],
        local_results: List[Dict],
    ) -> str:
        """Generate a structured natural-language summary with the LLM."""

        sources_text = self._format_sources(web_results, local_results)
        
        # Use ranking prompt for ranking queries, standard prompt otherwise
        if self._is_ranking_query(query):
            chain = self.ranking_prompt | self.llm | self.parser
        else:
            chain = self.prompt | self.llm | self.parser
            
        return chain.invoke({"query": query, "sources": sources_text})
