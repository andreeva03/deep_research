"""LLM-powered summarisation for Deep Research Agent using LangChain + GLM API.

This module is optional: it is only used when ``ResearchAgent`` is created with
``use_llm=True``. By default, the agent still uses its deterministic
(non-ML) summariser to keep behaviour and tests stable.
"""

from __future__ import annotations

import os
from typing import List, Dict, Optional

from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage

# Load environment variables from .env file
load_dotenv(override=True)


class LLMSummarizer:
    """Small LangChain wrapper that talks to GLM API (Zhipu AI) or OpenAI/Gemini."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = None,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        request_timeout_s: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        """Configure the underlying LLM client."""

        provider = (provider or os.getenv("LLM_PROVIDER") or "glm").strip().lower()

        # Network safety defaults
        if request_timeout_s is None:
            env_timeout = os.getenv("LLM_REQUEST_TIMEOUT_S")
            if env_timeout and env_timeout.strip():
                try:
                    request_timeout_s = float(env_timeout)
                except Exception:
                    request_timeout_s = 30
            else:
                model_hint = model_name or os.getenv("LLM_MODEL") or ""
                # Give deep research models more time (10 mins)
                is_deep = "deep-research" in model_hint.lower()
                request_timeout_s = 600 if is_deep else 30

        if max_retries is None:
            max_retries = int(os.getenv("LLM_MAX_RETRIES") or 2)

        if model_name is None:
            model_name = os.getenv("LLM_MODEL")

        # Provider Logic
        if provider == "openai":
            if model_name is None:
                model_name = "o4-mini-deep-research"

            if base_url is None:
                base_url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"

            if api_key is None:
                api_key = (os.getenv("OPENAI_API_KEY") or "").strip() or None

            if not api_key:
                raise ValueError("OpenAI API key not found.")

            rewrite_model = (os.getenv("LLM_REWRITE_MODEL") or "gpt-4o-mini").strip()

            # --- TEMPERATURE LOGIC ---
            # Gemini and o1 models often crash if you send temperature=0 via proxy.
            # We set it to None to omit the parameter entirely.
            def _needs_null_temperature(m: str) -> bool:
                mm = (m or "").strip().lower()
                return ("gemini" in mm) or ("o1" in mm) or ("deep-research" in mm)

            if _needs_null_temperature(rewrite_model):
                rewrite_temp = None
            else:
                rewrite_temp = 0

            if _needs_null_temperature(model_name):
                summary_temp = None
            else:
                summary_temp = temperature if temperature is not None else 0

            # 1. Query Rewriter
            self.rewrite_llm = ChatOpenAI(
                model=rewrite_model,
                temperature=rewrite_temp,
                api_key=api_key,
                base_url=base_url,
                timeout=min(float(request_timeout_s), 60.0),
                max_retries=max_retries,
                model_kwargs={"stream": False},
            )

            # 2. Main Summarizer
            self.llm = ChatOpenAI(
                model=model_name,
                temperature=summary_temp,
                api_key=api_key,
                base_url=base_url,
                timeout=request_timeout_s,
                max_retries=max_retries,
                model_kwargs={"stream": False},
            )

        else:
            # Default fallback (GLM)
            if model_name is None: model_name = "glm-4"
            if base_url is None: base_url = "https://open.bigmodel.cn/api/paas/v4/"
            if api_key is None: api_key = (os.getenv("GLM_API_KEY") or "").strip()
            
            self.llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                api_key=api_key,
                base_url=base_url,
                timeout=request_timeout_s,
                max_retries=max_retries,
            )
            # Use same model for rewrite if not specified
            self.rewrite_llm = self.llm

        # --- PROMPTS ---
        
        # 1. Elite Analyst Prompt (The "Gold Standard")
        template = """You are an elite Research Analyst and Technical Writer.
Your goal is to synthesize the provided search results into a professional Executive Briefing.

User query: {query}

Collected sources (web + local):
{sources}

### INSTRUCTIONS
1. **Executive Summary**:
   - Provide a high-level synthesis of the answer (Bottom Line Up Front).
   - Distinguish between confirmed facts, official deadlines, and rumors.
   - **Bold** key dates and critical entities.

2. **Key Data Table** (CRITICAL):
   - You MUST create a Markdown table to organize the core findings.
   - If the user asks for **requirements/compliance**: Columns should be | Requirement | Deadline | Action/Impact |.
   - If the user asks for **comparison**: Columns should be | Item | Key Feature | Pros/Cons |.
   - If the user asks for a **list**: Organize it into a structured table appropriate for the data.

3. **Detailed Findings**:
   - Use bullet points to expand on the table.
   - Cite your sources inline using [Source X] format where possible.

4. **Gap Analysis / Risks**:
   - Briefly mention any missing data, conflicting reports, or regulatory risks.

5. **Sources**:
   - List the URLs used.

RULES:
- Format the table using standard Markdown syntax (e.g. | Header |).
- Do NOT output internal tool logs or JSON.
- If the sources do not contain the answer, state that clearly.
- Be concise, professional, and direct.
"""

        # 2. Ranking Prompt
        ranking_template = """You are a research assistant that creates ranked product lists.

User query: {query}
Collected sources: {sources}

Create a ranked list with this EXACT format:
[Intro paragraph]

1. [PRODUCT NAME]
Best For: [use case]
MSRP: $[price]
Key Feature: [feature]
[Description]

Sources:
- [Title](URL)
"""

        # 3. Query Rewrite Prompt
        query_template = """You are optimising queries for an English web search engine.
Rewrite the user's research question into a concise search query.
Constraints: Answer ONLY with the rewritten query. Include 3-8 key phrases.

User question: {query}
Search query:"""

        self.prompt = PromptTemplate.from_template(template)
        self.ranking_prompt = PromptTemplate.from_template(ranking_template)
        self.query_prompt = PromptTemplate.from_template(query_template)
        self.parser = StrOutputParser()

    def _extract_text_from_chain_output(self, output: object) -> str:
        if isinstance(output, str): return output
        content = getattr(output, "content", None)
        if isinstance(content, str): return content
        return str(output)

    def _strip_tool_logs(self, text: str) -> str:
        if not text: return text
        import re
        # Remove fenced code blocks that look like logs
        t = re.sub(r"```(\w+)?\n([\s\S]*?)```", 
                   lambda m: "" if any(x in (m.group(2) or "").lower() for x in ["tool:", "search results", "trace"]) else m.group(0), 
                   str(text))
        return t.strip()

    def _format_sources(self, web_results: List[Dict], local_results: List[Dict]) -> str:
        lines = []
        if web_results:
            lines.append("[Web sources]")
            for idx, r in enumerate(web_results[:10], start=1):
                title = (r.get("title") or "").strip()
                url = (r.get("url") or r.get("link") or "").strip()
                content = (r.get("full_content") or r.get("summary") or "").strip()
                snippet = content[:3000] if len(content) > 3000 else content
                lines.append(f"{idx}. {title}\n   Content: {snippet}\n   URL: {url}")
        
        return "\n".join(lines) if lines else "(no additional sources)"

    def rewrite_query(self, query: str) -> str:
        try:
            chain = self.query_prompt | self.rewrite_llm | self.parser
            rewritten = chain.invoke({"query": query}).strip()
            return rewritten.splitlines()[0].strip() or query
        except Exception as e:
            print(f"Query rewrite failed: {e}")
            return query

    def _is_ranking_query(self, query: str) -> bool:
        """Check if the query is asking for a ranking."""
        query_lower = query.lower()
        # FIXED: Removed "list of" so it doesn't hijack compliance lists
        ranking_patterns = ["top ", "best ", "ranked", "ranking", "vs ", "versus "]
        return any(pattern in query_lower for pattern in ranking_patterns)

    def _clean_gemini_request(self, query: str, sources: str) -> str:
        """Silver Bullet: Creates a fresh, direct connection to bypass LangChain completely."""
        try:
            # 1. Setup a direct client using the raw env vars
            client = OpenAI(
                base_url=os.getenv("OPENAI_BASE_URL"),
                api_key=os.getenv("OPENAI_API_KEY"),
            )

            # 2. Format the prompt manually
            formatted_prompt = self.prompt.format(query=query, sources=sources)

            # 3. Send raw request (No LangChain wrappers)
            response = client.chat.completions.create(
                model=os.getenv("LLM_MODEL"),  # Ensure we use the env var directly
                messages=[
                    {"role": "system", "content": "You are a helpful research assistant."},
                    {"role": "user", "content": formatted_prompt},
                ],
                temperature=None,  # CRITICAL: Send null/nothing
                stream=False,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"!!! GEMINI SILVER BULLET FAILED !!! Error: {e}")
            return ""

    def summarize(self, query: str, web_results: List[Dict], local_results: List[Dict]) -> str:
        """Generate summary."""
        sources_text = self._format_sources(web_results, local_results)

        # 1. Ranking Check
        if self._is_ranking_query(query):
            chain = self.ranking_prompt | self.llm | self.parser
            out = chain.invoke({"query": query, "sources": sources_text})
            return self._strip_tool_logs(self._extract_text_from_chain_output(out))

        # 2. Gemini Special Handling (The Nuclear Fix)
        model_name = (self.llm.model_name or "").lower()
        if "gemini" in model_name or "deep-research" in model_name:
            # Use the clean request override
            text = self._clean_gemini_request(query, sources_text)
            if text:
                return self._strip_tool_logs(text)
            # If it returned empty, fall through to standard method as backup

        # 3. Standard LangChain Execution (OpenAI / GLM)
        chain = self.prompt | self.llm | self.parser
        out = chain.invoke({"query": query, "sources": sources_text})
        text = self._extract_text_from_chain_output(out)
        
        if not text.strip():
            return "Overview\n- No final summary text was returned by the model."

        return self._strip_tool_logs(text)