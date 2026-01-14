"""
Tests for File Retrieval Tool
"""

import pytest
import os
import tempfile
import shutil
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.file_retrieval_tool import FileRetrievalTool, retrieve_files


class TestFileRetrievalTool:
    """Test cases for FileRetrievalTool class."""
    
    @pytest.fixture
    def temp_docs_dir(self):
        """Create a temporary directory for test documents."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_documents(self, temp_docs_dir):
        """Create sample documents in the temporary directory."""
        docs = {
            "sustainability.txt": "Sustainable packaging is becoming increasingly important in e-commerce. "
                                "Companies are adopting biodegradable materials to reduce environmental impact.",
            "ai_research.md": "# AI Research\n\nArtificial intelligence is transforming many industries. "
                            "Machine learning algorithms are improving efficiency in various applications.",
            "data.json": '{"title": "Research Data", "findings": "Key insights from recent studies"}'
        }
        
        for filename, content in docs.items():
            filepath = Path(temp_docs_dir) / filename
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
        
        return docs
    
    def test_initialization_with_existing_directory(self, temp_docs_dir):
        """Test initialization with an existing directory."""
        tool = FileRetrievalTool(temp_docs_dir)
        assert tool.docs_directory == Path(temp_docs_dir)
        assert isinstance(tool.index, dict)
    
    def test_initialization_creates_directory(self):
        """Test that initialization creates the directory if it doesn't exist."""
        temp_dir = tempfile.mkdtemp()
        new_dir = os.path.join(temp_dir, "new_docs")
        
        try:
            tool = FileRetrievalTool(new_dir)
            assert os.path.exists(new_dir)
            assert tool.index == {}
        finally:
            shutil.rmtree(temp_dir)
    
    def test_build_index(self, temp_docs_dir, sample_documents):
        """Test building the document index."""
        tool = FileRetrievalTool(temp_docs_dir)
        
        assert len(tool.index) == 3
        assert "sustainability.txt" in tool.index
        assert "ai_research.md" in tool.index
        assert "data.json" in tool.index
    
    def test_index_metadata(self, temp_docs_dir, sample_documents):
        """Test that index contains correct metadata."""
        tool = FileRetrievalTool(temp_docs_dir)
        
        doc = tool.index["sustainability.txt"]
        assert doc["filename"] == "sustainability.txt"
        assert doc["extension"] == ".txt"
        assert "path" in doc
        assert "size" in doc
        assert "content" in doc
        assert "word_count" in doc
        assert "preview" in doc
        assert doc["word_count"] > 0
    
    def test_list_documents(self, temp_docs_dir, sample_documents):
        """Test listing all documents."""
        tool = FileRetrievalTool(temp_docs_dir)
        docs = tool.list_documents()
        
        assert len(docs) == 3
        assert all(isinstance(doc, dict) for doc in docs)
    
    def test_get_document_existing(self, temp_docs_dir, sample_documents):
        """Test getting an existing document."""
        tool = FileRetrievalTool(temp_docs_dir)
        doc = tool.get_document("sustainability.txt")
        
        assert doc is not None
        assert doc["filename"] == "sustainability.txt"
        assert "sustainable packaging" in doc["content"].lower()
    
    def test_get_document_nonexistent(self, temp_docs_dir, sample_documents):
        """Test getting a non-existent document."""
        tool = FileRetrievalTool(temp_docs_dir)
        doc = tool.get_document("nonexistent.txt")
        
        assert doc is None
    
    def test_search_documents(self, temp_docs_dir, sample_documents):
        """Test searching documents."""
        tool = FileRetrievalTool(temp_docs_dir)
        results = tool.search_documents("sustainable packaging")
        
        assert len(results) > 0
        assert all("relevance_score" in result for result in results)
        assert results[0]["relevance_score"] >= results[-1]["relevance_score"]
    
    def test_search_documents_max_results(self, temp_docs_dir, sample_documents):
        """Test that max_results limits the number of results."""
        tool = FileRetrievalTool(temp_docs_dir)
        results = tool.search_documents("packaging", max_results=1)
        
        assert len(results) <= 1
    
    def test_search_documents_no_matches(self, temp_docs_dir, sample_documents):
        """Test search with no matching documents."""
        tool = FileRetrievalTool(temp_docs_dir)
        results = tool.search_documents("quantum physics")
        
        assert len(results) == 0
    
    def test_get_relevant_excerpts(self, temp_docs_dir, sample_documents):
        """Test extracting relevant excerpts."""
        tool = FileRetrievalTool(temp_docs_dir)
        doc = tool.get_document("sustainability.txt")
        
        excerpts = tool.get_relevant_excerpts("sustainable packaging", doc)
        
        assert isinstance(excerpts, list)
        assert len(excerpts) <= 5
        assert all(isinstance(excerpt, str) for excerpt in excerpts)
    
    def test_add_document(self, temp_docs_dir, sample_documents):
        """Test adding a new document."""
        tool = FileRetrievalTool(temp_docs_dir)
        initial_count = len(tool.index)
        
        success = tool.add_document("new_doc.txt", "This is a new document for testing.")
        
        assert success is True
        assert len(tool.index) == initial_count + 1
        assert "new_doc.txt" in tool.index
    
    def test_add_document_refreshes_index(self, temp_docs_dir, sample_documents):
        """Test that adding a document refreshes the index."""
        tool = FileRetrievalTool(temp_docs_dir)
        
        # Manually add a file to the directory
        new_file = Path(temp_docs_dir) / "manual_file.txt"
        new_file.write_text("Manually added file")
        
        # Refresh the index
        tool.refresh_index()
        
        assert "manual_file.txt" in tool.index
    
    def test_refresh_index(self, temp_docs_dir, sample_documents):
        """Test refreshing the document index."""
        tool = FileRetrievalTool(temp_docs_dir)
        initial_count = len(tool.index)
        
        # Add a new file
        new_file = Path(temp_docs_dir) / "refresh_test.txt"
        new_file.write_text("Test file for refresh")
        
        tool.refresh_index()
        
        assert len(tool.index) == initial_count + 1
        assert "refresh_test.txt" in tool.index
    
    def test_read_json_file(self, temp_docs_dir, sample_documents):
        """Test reading JSON files."""
        tool = FileRetrievalTool(temp_docs_dir)
        doc = tool.get_document("data.json")
        
        assert doc is not None
        assert "Research Data" in doc["content"]
    
    def test_read_markdown_file(self, temp_docs_dir, sample_documents):
        """Test reading Markdown files."""
        tool = FileRetrievalTool(temp_docs_dir)
        doc = tool.get_document("ai_research.md")
        
        assert doc is not None
        assert "# AI Research" in doc["content"]
    
    def test_empty_directory(self, temp_docs_dir):
        """Test behavior with an empty directory."""
        tool = FileRetrievalTool(temp_docs_dir)
        
        assert len(tool.index) == 0
        assert tool.list_documents() == []
    
    def test_convenience_function(self, temp_docs_dir, sample_documents):
        """Test the convenience function retrieve_files."""
        results = retrieve_files("sustainable", temp_docs_dir, max_results=2)
        
        assert isinstance(results, list)
        assert len(results) <= 2


class TestFileRetrievalToolEdgeCases:
    """Test edge cases and error handling."""
    
    @pytest.fixture
    def temp_docs_dir(self):
        """Create a temporary directory for test documents."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    def test_search_with_empty_query(self, temp_docs_dir):
        """Test search with an empty query."""
        tool = FileRetrievalTool(temp_docs_dir)
        results = tool.search_documents("")
        
        assert results == []
    
    def test_search_with_special_characters(self, temp_docs_dir):
        """Test search with special characters."""
        # Create a document with special characters
        test_file = Path(temp_docs_dir) / "special.txt"
        test_file.write_text("Test with special chars: @#$%^&*()")
        
        tool = FileRetrievalTool(temp_docs_dir)
        results = tool.search_documents("special")
        
        assert len(results) > 0
    
    def test_large_document(self, temp_docs_dir):
        """Test handling of a large document."""
        # Create a large document
        large_content = "word " * 10000
        test_file = Path(temp_docs_dir) / "large.txt"
        test_file.write_text(large_content)
        
        tool = FileRetrievalTool(temp_docs_dir)
        doc = tool.get_document("large.txt")
        
        assert doc is not None
        assert doc["word_count"] == 10000
    
    def test_unicode_content(self, temp_docs_dir):
        """Test handling of Unicode content."""
        unicode_content = "Test with unicode: café résumé"
        test_file = Path(temp_docs_dir) / "unicode.txt"
        test_file.write_text(unicode_content, encoding='utf-8')
        
        tool = FileRetrievalTool(temp_docs_dir)
        doc = tool.get_document("unicode.txt")
        
        assert doc is not None
        assert "café" in doc["content"]
    
    def test_nested_directory_structure(self, temp_docs_dir):
        """Test handling of nested directory structure."""
        # Create nested directories
        nested_dir = Path(temp_docs_dir) / "subdir" / "nested"
        nested_dir.mkdir(parents=True)
        
        # Create a file in the nested directory
        test_file = nested_dir / "nested_file.txt"
        test_file.write_text("Content in nested directory")
        
        tool = FileRetrievalTool(temp_docs_dir)
        
        assert "nested_file.txt" in tool.index