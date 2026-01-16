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
# Use override=True so edits to `.env` always take effect even if the process
# already has env vars set from a parent shell/session.
load_dotenv(override=True)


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
        request_timeout_s: Optional[float] = None,
        max_retries: Optional[int] = None,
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

        # Network safety: some gateways can hang without a default timeout.
        # Deep research runs can take 2–10 minutes, so the deep-research model
        # gets a larger default even when the env var is not set.
        if request_timeout_s is None:
            env_timeout = os.getenv("LLM_REQUEST_TIMEOUT_S")
            if env_timeout is not None and env_timeout.strip() != "":
                try:
                    request_timeout_s = float(env_timeout)
                except Exception:
                    request_timeout_s = 30
            else:
                # model_name may not be known yet; resolve it from env if needed.
                model_hint = model_name or os.getenv("LLM_MODEL")
                model_hint_norm = (model_hint or "").strip().lower()

                # Accept both plain and namespaced model identifiers.
                # Example in `.env`: `openai.openai/o4-mini-deep-research`
                is_deep_research = (
                    provider == "openai"
                    and (
                        model_hint_norm == "o4-mini-deep-research"
                        or model_hint_norm.endswith("/o4-mini-deep-research")
                    )
                )
                request_timeout_s = 600 if is_deep_research else 30

        if max_retries is None:
            try:
                max_retries = int(os.getenv("LLM_MAX_RETRIES") or 2)
            except Exception:
                max_retries = 2

        # Debug diagnostics (do not leak secrets): log the key source and a short fingerprint.
        # This helps catch common config issues like leading/trailing whitespace in .env.
        if os.getenv("DEBUG_LLM_CONFIG") == "1":
            env_openai_key = os.getenv("OPENAI_API_KEY")
            env_glm_key = os.getenv("GLM_API_KEY")

            def _fingerprint(k: Optional[str]) -> str:
                if not k:
                    return "(missing)"
                k2 = k.strip()
                if not k2:
                    return "(blank-after-strip)"
                return f"len={len(k)} strip_len={len(k2)} prefix={k2[:3]} suffix={k2[-4:]}"

            print(
                "[LLM config] provider=%s model_env=%s openai_base_url_env=%s openai_key=%s glm_key=%s"
                % (
                    provider,
                    os.getenv("LLM_MODEL"),
                    os.getenv("OPENAI_BASE_URL"),
                    _fingerprint(env_openai_key),
                    _fingerprint(env_glm_key),
                )
            )

        if model_name is None:
            model_name = os.getenv("LLM_MODEL")

        if provider == "openai":
            if model_name is None:
                model_name = "o4-mini-deep-research"

            if base_url is None:
                base_url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"

            if api_key is None:
                # Be forgiving: .env often ends up with a leading space after '='.
                api_key = (os.getenv("OPENAI_API_KEY") or "").strip() or None

            if not api_key:
                raise ValueError(
                    "OpenAI API key not found. Please set OPENAI_API_KEY "
                    "environment variable or pass api_key parameter."
                )

            # Split models:
            # - `rewrite_llm` should be fast/cheap and broadly supported by gateways.
            # - `llm` can be the heavy deep-research model.
            rewrite_model = (os.getenv("LLM_REWRITE_MODEL") or "gpt-4o-mini").strip()

            model_norm = (model_name or "").strip().lower()
            is_deep_research_model = (
                model_norm == "o4-mini-deep-research"
                or model_norm.endswith("/o4-mini-deep-research")
            )

            # Query rewriter: always use the rewrite_model (never deep research)
            self.rewrite_llm = ChatOpenAI(
                model=rewrite_model,
                temperature=0,
                api_key=api_key,
                base_url=base_url,
                timeout=min(float(request_timeout_s), 60.0),
                max_retries=max_retries,
                model_kwargs={"stream": False},
            )

            # Summarizer:
            # For deep-research models via LiteLLM/gateways, avoid unsupported params
            # and explicitly disable streaming.
            summarizer_kwargs = {"stream": False} if is_deep_research_model else {"stream": False}

            if is_deep_research_model:
                self.llm = ChatOpenAI(
                    model=model_name,
                    api_key=api_key,
                    base_url=base_url,
                    timeout=request_timeout_s,
                    max_retries=max_retries,
                    model_kwargs=summarizer_kwargs,
                )
            else:
                self.llm = ChatOpenAI(
                    model=model_name,
                    temperature=temperature,
                    api_key=api_key,
                    base_url=base_url,
                    timeout=request_timeout_s,
                    max_retries=max_retries,
                    model_kwargs=summarizer_kwargs,
                )

        else:
            # Default to GLM
            if model_name is None:
                model_name = "glm-4"

            if base_url is None:
                base_url = "https://open.bigmodel.cn/api/paas/v4/"

            if api_key is None:
                api_key = (os.getenv("GLM_API_KEY") or "").strip() or None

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
                timeout=request_timeout_s,
                max_retries=max_retries,
            )

        # Standard prompt for normal research queries
        template = """You are a research assistant.

User query: {query}

Collected sources (web + local):
{sources}

SYSTEM INSTRUCTION: After the research is complete, you MUST synthesize the findings into this format:

Executive Summary (3 sentences)

Compliance Table (Columns: Requirement, Deadline, Impact)

Gap Analysis (List 3 risks)

Sources (List URLs)

Do not output raw search data. Output only the final report.

RULES:
- Always answer in English.
- Do NOT include tool output, JSON dumps, or debugging traces.
- Do NOT invent facts; if something is unknown, say so.
- Be concise and structured.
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

    def _extract_text_from_chain_output(self, output: object) -> str:
        """Normalize LangChain outputs to a plain string.

        Some LLM backends can return message objects or nested structures.
        This function ensures we always return the final assistant text.
        """
        # Common case: already a string
        if isinstance(output, str):
            return output

        # LangChain message types often expose `.content`
        content = getattr(output, "content", None)
        if isinstance(content, str):
            return content

        # Fallbacks: dict-like
        if isinstance(output, dict):
            for k in ("content", "text", "output_text"):
                v = output.get(k)
                if isinstance(v, str):
                    return v

        return str(output)

    def _strip_tool_logs(self, text: str) -> str:
        """Strip raw tool/search logs if the model emits them.

        When using reasoning/deep-research models via some gateways, the model
        may include intermediate tool traces or debug blocks. The UI expects a
        clean final summary, so we conservatively remove obvious trace blocks.
        """
        if not text:
            return text

        t = str(text)

        # Drop fenced blocks that look like logs
        # e.g. ```log ...```, ```json ...``` that contain tool/search traces.
        import re

        def _remove_fenced(m: re.Match) -> str:
            body = m.group(2) or ""
            # Keep code blocks that look like actual user-facing snippets.
            # Remove if it contains typical trace markers.
            markers = [
                "tool:",
                "tavily",
                "search results",
                "web_search",
                "execution",
                "quality_gate",
                "raw",
                "trace",
            ]
            b = body.lower()
            if any(x in b for x in markers):
                return ""
            return m.group(0)

        t = re.sub(r"```(\w+)?\n([\s\S]*?)```", _remove_fenced, t)

        # Remove inline trace prefixes like: "[tool] ..." lines.
        lines = []
        for line in t.splitlines():
            ll = line.strip().lower()
            if ll.startswith("[tool") or ll.startswith("tool:") or ll.startswith("[search"):
                continue
            lines.append(line)

        return "\n".join(lines).strip()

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

        This is an optional helper step. It MUST NOT block research execution.

        If ANY exception occurs (model not found, auth errors, rate limits,
        timeouts, gateway issues), we log a warning and proceed with the
        original query.
        """

        try:
            chain = self.query_prompt | self.rewrite_llm | self.parser
            rewritten = chain.invoke({"query": query}).strip()

            # Be conservative: if the LLM returns something empty or
            # obviously broken, fall back to the original query.
            if not rewritten:
                return query

            # Use only the first line to avoid any accidental extra text.
            first_line = rewritten.splitlines()[0].strip()
            return first_line or query
        except Exception as e:  # pragma: no cover - soft-fail by design
            print(f"Query rewrite failed: {e}. Proceeding with original query.")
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

        out = chain.invoke({"query": query, "sources": sources_text})
        text = self._extract_text_from_chain_output(out)
        text = self._strip_tool_logs(text)

        # Defensive: if the model/gateway returned an empty string (often happens
        # when only tool traces are emitted), surface a minimal fallback.
        if not text.strip():
            return "Overview\n- No final summary text was returned by the model."

        return text
