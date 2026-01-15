"""
Flask Web Server for Deep Research Agent
Provides REST API endpoints for the research agent functionality.
"""

from flask import Flask, request, jsonify, send_from_directory, send_file, make_response, render_template
from flask_cors import CORS
import os
from pathlib import Path
from werkzeug.utils import secure_filename

try:
    # When running as a module (e.g. `python -m src.app`) or importing from tooling
    from src.research_agent import ResearchAgent
    from src.file_retrieval_tool import FileRetrievalTool
    from src.web_search_tool import WebSearchTool
except ModuleNotFoundError:
    # When running as a script from the repo root (e.g. `python src/app.py`)
    from research_agent import ResearchAgent
    from file_retrieval_tool import FileRetrievalTool
    from web_search_tool import WebSearchTool

# Initialize Flask app
# templates live at project root: ./templates
# static lives at project root: ./static
app = Flask(
    __name__,
    template_folder=str((Path(__file__).parent.parent / 'templates').resolve()),
    static_folder=str((Path(__file__).parent.parent / 'static').resolve()),
    static_url_path='/static',
)
CORS(app)

# Initialize the research agent
# To enable LLM-powered summaries via LangChain + GLM API, set use_llm=True.
# You can also override the default GLM model via llm_model, for example
# llm_model="glm-4", "glm-4-flash", "glm-4-plus", or "glm-4-air".
# Note: Requires GLM_API_KEY to be set in .env file or environment variable.
#
# To enable full content fetching from websites (for extracting specific data like
# product models, prices, and specifications), set fetch_full_content=True.
# IMPORTANT: LLM mode requires a valid `GLM_API_KEY`. If the key is missing or
# invalid/expired, the app will fall back to heuristic summarisation.
try:
    agent = ResearchAgent(
        docs_directory="research_docs",
        use_llm=True,
        llm_model=None,  # use default from LLMSummarizer (currently "glm-4")
        fetch_full_content=True,  # Fetch full article content for deeper analysis
        use_mock_web_search=False,  # Real Tavily web search
    )
    print("LLM summarization enabled with GLM API")
    print("Full content fetching enabled for web search")
except Exception as e:
    # GLM can throw runtime auth errors (401) on first use if the token is
    # expired/invalid. Don't crash the server; just disable LLM features.
    print(f"Warning: LLM unavailable ({e})")
    print("Falling back to heuristic summarization (LLM disabled)")
    agent = ResearchAgent(
        docs_directory="research_docs",
        use_llm=False,
        fetch_full_content=True,  # Still enable full content fetching
        use_mock_web_search=False,  # Real Tavily web search
    )
    print("Full content fetching enabled for web search")

# Base directory for the project
BASE_DIR = Path(__file__).parent.parent


@app.route('/')
def index():
    """Serve the main app shell via Jinja2."""
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "Deep Research Agent API"
    })


@app.route('/api/research', methods=['POST'])
def research():
    """
    Perform research on a given query.
    
    Request body:
    {
        "query": "search query",
        "max_web_results": 5,
        "max_file_results": 5,
        "include_local": true,
        "include_web": true
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({"error": "Query is required"}), 400
        
        query = data['query']
        max_web_results = data.get('max_web_results', 5)
        max_file_results = data.get('max_file_results', 5)
        include_local = data.get('include_local', True)
        include_web = data.get('include_web', True)
        
        results = agent.research(
            query=query,
            max_web_results=max_web_results,
            max_file_results=max_file_results,
            include_local=include_local,
            include_web=include_web
        )
        
        return jsonify(results)
    
    except Exception as e:
        # Avoid Windows console encoding issues (cp1252) leaking into JSON error
        # responses. Force a UTF-8-safe string.
        try:
            msg = str(e)
        except Exception:
            msg = repr(e)
        msg = msg.encode('utf-8', errors='backslashreplace').decode('utf-8')
        return jsonify({"error": msg}), 500


@app.route('/api/documents', methods=['GET'])
def list_documents():
    """List all local documents."""
    try:
        docs = agent.list_local_documents()
        return jsonify({"documents": docs})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/documents/<filename>', methods=['GET'])
def get_document(filename):
    """Get details of a specific document."""
    try:
        doc = agent.get_document_details(filename)
        if doc:
            return jsonify(doc)
        return jsonify({"error": "Document not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/documents', methods=['POST'])
def add_document():
    """Add a new document.

    Supports two modes:
    1. JSON body (backwards compatible):
       {
           "filename": "document.txt",
           "content": "Document content"
       }

    2. Multipart form upload (recommended for UI):
       - form-data field "file": the uploaded file
    """
    try:
        # Prefer file upload if present
        if 'file' in request.files:
            upload = request.files['file']
            if upload.filename == '':
                return jsonify({"error": "No file selected"}), 400

            filename = secure_filename(upload.filename)
            # Read file content as text (UTF-8). For binary formats this may fail.
            try:
                content = upload.read().decode('utf-8')
            except Exception:
                return jsonify({
                    "error": "Failed to read file as UTF-8 text. Please upload a UTF-8 encoded text file."
                }), 400

            success = agent.add_local_document(filename, content)

            if success:
                return jsonify({"message": "Document added successfully", "filename": filename})
            return jsonify({"error": "Failed to add document"}), 500

        # Fallback: JSON payload (original behavior)
        data = request.get_json()
        
        if not data or 'filename' not in data or 'content' not in data:
            return jsonify({"error": "Filename and content are required"}), 400
        
        success = agent.add_local_document(data['filename'], data['content'])
        
        if success:
            return jsonify({"message": "Document added successfully"})
        return jsonify({"error": "Failed to add document"}), 500
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/documents/refresh', methods=['POST'])
def refresh_documents():
    """Refresh the local document index."""
    try:
        agent.refresh_local_index()
        return jsonify({"message": "Document index refreshed"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/articles/<path:url>', methods=['GET'])
def get_article(url):
    """Get details of a web article."""
    try:
        article = agent.get_article_details(url)
        if article:
            return jsonify(article)
        return jsonify({"error": "Article not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get research history."""
    try:
        limit = request.args.get('limit', 10, type=int)
        history = agent.get_research_history(limit)
        return jsonify({"history": history})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/compare', methods=['POST'])
def compare_sources():
    """
    Compare local and web sources for a query.
    
    Request body:
    {
        "query": "search query"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({"error": "Query is required"}), 400
        
        comparison = agent.compare_sources(data['query'])
        return jsonify(comparison)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/export', methods=['POST'])
def export_results():
    """
    Export research results to a JSON file.
    
    Request body:
    {
        "results": {...},
        "filename": "output.json"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'results' not in data:
            return jsonify({"error": "Results are required"}), 400
        
        filename = data.get('filename', 'research_output.json')
        output_path = BASE_DIR / 'output' / filename
        
        success = agent.export_results(data['results'], str(output_path))
        
        if success:
            return jsonify({
                "message": "Results exported successfully",
                "path": str(output_path)
            })
        return jsonify({"error": "Failed to export results"}), 500
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/search/web', methods=['POST'])
def search_web():
    """
    Search the web only.
    
    Request body:
    {
        "query": "search query",
        "max_results": 5
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({"error": "Query is required"}), 400
        
        query = data['query']
        max_results = data.get('max_results', 5)
        
        results = agent.web_tool.search_web(query, max_results)
        return jsonify({"results": results})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/search/local', methods=['POST'])
def search_local():
    """
    Search local documents only.
    
    Request body:
    {
        "query": "search query",
        "max_results": 5
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({"error": "Query is required"}), 400
        
        query = data['query']
        max_results = data.get('max_results', 5)
        
        results = agent.file_tool.search_documents(query, max_results)
        return jsonify({"results": results})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({"error": "Internal server error"}), 500


if __name__ == '__main__':
    # Create output directory if it doesn't exist
    output_dir = BASE_DIR / 'output'
    output_dir.mkdir(exist_ok=True)
    
    # Run the Flask app
    print("=" * 60)
    print("Deep Research Agent - Web Server")
    print("=" * 60)
    print(f"Server running at: http://localhost:5080")
    print(f"API documentation: http://localhost:5080/api/health")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5080, debug=True)