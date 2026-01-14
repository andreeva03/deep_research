"""
File Retrieval Tool for Deep Research Agent
Provides access to local research documents (PDF, text files) for deeper reference.
"""

import os
import re
from typing import List, Dict, Optional
from pathlib import Path
import json


class FileRetrievalTool:
    """Tool for retrieving and searching local research documents."""
    
    def __init__(self, docs_directory: str = "research_docs"):
        """
        Initialize the File Retrieval Tool.
        
        Args:
            docs_directory: Path to the directory containing research documents
        """
        self.docs_directory = Path(docs_directory)
        self.index = self._build_index()
    
    def _build_index(self) -> Dict[str, Dict]:
        """
        Build an index of all documents in the research directory.
        
        Returns:
            Dictionary mapping filenames to document metadata
        """
        index = {}
        
        if not self.docs_directory.exists():
            self.docs_directory.mkdir(parents=True, exist_ok=True)
            return index
        
        for file_path in self.docs_directory.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.md', '.json']:
                try:
                    content = self._read_file(file_path)
                    index[file_path.name] = {
                        "path": str(file_path),
                        "filename": file_path.name,
                        "extension": file_path.suffix.lower(),
                        "size": file_path.stat().st_size,
                        "content": content,
                        "word_count": len(content.split()),
                        "preview": content[:200] + "..." if len(content) > 200 else content
                    }
                except Exception as e:
                    print(f"Warning: Could not read {file_path}: {e}")
        
        return index
    
    def _read_file(self, file_path: Path) -> str:
        """
        Read content from a file based on its extension.
        
        Args:
            file_path: Path to the file
            
        Returns:
            File content as string
        """
        if file_path.suffix.lower() == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return json.dumps(data, indent=2)
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
    
    def list_documents(self) -> List[Dict]:
        """
        List all available documents in the research directory.
        
        Returns:
            List of document metadata
        """
        return list(self.index.values())
    
    def get_document(self, filename: str) -> Optional[Dict]:
        """
        Get a specific document by filename.
        
        Args:
            filename: Name of the file to retrieve
            
        Returns:
            Document metadata and content, or None if not found
        """
        return self.index.get(filename)
    
    def search_documents(self, query: str, max_results: int = 5) -> List[Dict]:
        """
        Search for documents matching the query.
        
        Args:
            query: Search query string
            max_results: Maximum number of results to return
            
        Returns:
            List of matching documents with relevance scores
        """
        query_lower = query.lower()
        query_words = set(re.findall(r'\w+', query_lower))
        
        results = []
        
        for filename, doc in self.index.items():
            content_lower = doc["content"].lower()
            content_words = set(re.findall(r'\w+', content_lower))
            
            # Calculate relevance score
            title_match = 1.0 if query_lower in filename.lower() else 0.0
            content_match = len(query_words & content_words) / max(len(query_words), 1)
            
            # Count exact phrase matches
            phrase_matches = content_lower.count(query_lower)
            
            relevance_score = (title_match * 0.4 + content_match * 0.4 + 
                             min(phrase_matches * 0.1, 0.2))
            
            if relevance_score > 0:
                results.append({
                    **doc,
                    "relevance_score": relevance_score,
                    "matched_phrases": phrase_matches
                })
        
        # Sort by relevance and limit results
        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return results[:max_results]
    
    def get_relevant_excerpts(self, query: str, document: Dict, 
                             context_length: int = 100) -> List[str]:
        """
        Extract relevant excerpts from a document based on the query.
        
        Args:
            query: Search query string
            document: Document dictionary
            context_length: Number of words to include before and after matches
            
        Returns:
            List of relevant text excerpts
        """
        content = document["content"]
        query_words = set(re.findall(r'\w+', query.lower()))
        
        excerpts = []
        sentences = re.split(r'[.!?]+', content)
        
        for sentence in sentences:
            sentence_words = set(re.findall(r'\w+', sentence.lower()))
            if len(query_words & sentence_words) > 0:
                excerpts.append(sentence.strip())
        
        return excerpts[:5]  # Return top 5 matching excerpts
    
    def add_document(self, filename: str, content: str) -> bool:
        """
        Add a new document to the research directory.
        
        Args:
            filename: Name for the new document
            content: Content of the document
            
        Returns:
            True if successful, False otherwise
        """
        try:
            file_path = self.docs_directory / filename
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            # Rebuild index
            self.index = self._build_index()
            return True
        except Exception as e:
            print(f"Error adding document: {e}")
            return False
    
    def refresh_index(self) -> None:
        """Refresh the document index by scanning the directory again."""
        self.index = self._build_index()


def retrieve_files(query: str, docs_directory: str = "research_docs", 
                   max_results: int = 5) -> List[Dict]:
    """
    Convenience function for file retrieval.
    
    Args:
        query: Search query string
        docs_directory: Path to the research documents directory
        max_results: Maximum number of results to return
        
    Returns:
        List of matching documents
    """
    tool = FileRetrievalTool(docs_directory)
    return tool.search_documents(query, max_results)


if __name__ == "__main__":
    # Test the file retrieval tool
    print("Testing File Retrieval Tool")
    print("=" * 50)
    
    tool = FileRetrievalTool("research_docs")
    
    print("\nAvailable documents:")
    docs = tool.list_documents()
    if docs:
        for doc in docs:
            print(f"  - {doc['filename']} ({doc['word_count']} words)")
    else:
        print("  No documents found. Add some to the research_docs directory.")
    
    print("\nSearching for 'sustainable packaging':")
    results = tool.search_documents("sustainable packaging", max_results=3)
    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"  File: {result['filename']}")
        print(f"  Relevance: {result['relevance_score']:.2f}")
        print(f"  Preview: {result['preview']}")