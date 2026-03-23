# Deep Research Agent

An AI-powered research agent that autonomously searches the web, scrapes content, and generates comprehensive research summaries using large language models.

## Features

- **Web Search**: Real-time web search using Tavily API
- **Content Scraping**: Extracts content from web pages
- **AI Summarization**: Generates structured summaries using LLMs
- **Research Agent**: Orchestrates multi-step research workflows
- **Web Interface**: User-friendly interface for research tasks
- **Multiple LLM Support**: Works with OpenAI, Google GenAI, and other providers

## Project Structure

```
├── src/
│   ├── app.py              # Main Flask application
│   ├── research_agent.py   # Core research orchestration
│   ├── web_search_tool.py  # Web search functionality
│   ├── web_scraper.py      # Content extraction
│   ├── llm_summarizer.py   # LLM integration
│   └── file_retrieval_tool.py
├── static/
│   ├── index.html          # Web interface
│   ├── app.js              # Frontend JavaScript
│   └── style.css           # Styles
├── templates/
│   ├── index.html
│   └── layout.html
├── tests/                  # Test suite
├── research_docs/          # Sample research documents
├── screenshots/           # UI screenshots
└── .env.example           # Environment template

## Setup

1. **Clone the repository**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```
4. **Run the application**:
   ```bash
   python src/app.py
   ```
5. **Open** http://localhost:5000 in your browser

## Configuration

Edit `.env` with your API keys:

| Variable | Description |
|----------|-------------|
| `LLM_PROVIDER` | LLM provider (openai, anthropic, google) |
| `OPENAI_API_KEY` | Your API key for the LLM provider |
| `OPENAI_BASE_URL` | API endpoint URL (if using a proxy) |
| `LLM_MODEL` | Model for main research tasks |
| `LLM_REWRITE_MODEL` | Faster model for content rewriting |
| `LOG_LEVEL` | Logging level (INFO, DEBUG, etc.) |

## API Keys Required

- **OpenAI API Key** or compatible provider (Velocity, OpenRouter, etc.)
- **Tavily API Key** (for web search)

## Usage

### Web Interface

1. Enter a research topic in the input field
2. Click "Research" to start the agent
3. View real-time progress and results
4. Download or export findings

### Command Line

```python
from src.research_agent import ResearchAgent

agent = ResearchAgent()
results = agent.research("your topic here")
```

## Testing

```bash
pytest tests/
```

## License

MIT
