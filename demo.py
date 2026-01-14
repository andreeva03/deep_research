"""
Demo script for testing the Deep Research Agent
Run this script to see the agent in action.
"""

import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from research_agent import ResearchAgent
from file_retrieval_tool import FileRetrievalTool
from web_search_tool import WebSearchTool


def demo_file_retrieval():
    """Demo the file retrieval tool."""
    print("\n" + "=" * 60)
    print("DEMO: File Retrieval Tool")
    print("=" * 60)
    
    # Create some sample documents
    tool = FileRetrievalTool("research_docs")
    
    # Add sample documents if directory is empty
    if len(tool.list_documents()) == 0:
        print("\nAdding sample documents...")
        tool.add_document("sustainability.txt", 
                         "Sustainable packaging is becoming increasingly important in e-commerce. "
                         "Companies are adopting biodegradable materials like cornstarch and mushrooms "
                         "to reduce environmental impact and meet consumer demand for eco-friendly options.")
        
        tool.add_document("ai_research.md",
                         "# AI Research\n\nArtificial intelligence is transforming many industries. "
                         "Machine learning algorithms are improving efficiency in various applications "
                         "including healthcare, finance, and customer service.")
        
        tool.add_document("renewable_energy.json",
                         '{"topic": "Renewable Energy", "findings": "Solar panel efficiency has reached new records in 2025, '
                         'with perovskite cells achieving 33.7% efficiency in laboratory conditions."}')
    
    # List all documents
    print("\nAvailable local documents:")
    docs = tool.list_documents()
    for doc in docs:
        print(f"  - {doc['filename']} ({doc['word_count']} words)")
    
    # Search for documents
    print("\nSearching for 'sustainable packaging':")
    results = tool.search_documents("sustainable packaging", max_results=3)
    for i, result in enumerate(results, 1):
        print(f"\n  Result {i}:")
        print(f"    File: {result['filename']}")
        print(f"    Relevance: {result['relevance_score']:.2f}")
        print(f"    Preview: {result['preview']}")


def demo_web_search():
    """Demo the web search tool."""
    print("\n" + "=" * 60)
    print("DEMO: Web Search Tool")
    print("=" * 60)
    
    tool = WebSearchTool(use_mock_data=True)
    
    # Search for articles
    print("\nSearching for 'sustainable packaging':")
    results = tool.search_web("sustainable packaging", max_results=3)
    
    for i, result in enumerate(results, 1):
        print(f"\n  Result {i}:")
        print(f"    Title: {result['title']}")
        print(f"    Source: {result['source']} | Date: {result['date']}")
        print(f"    Author: {result['author']}")
        print(f"    Relevance: {result['relevance_score']:.2f}")
        print(f"    Summary: {result['summary']}")


def demo_research_agent():
    """Demo the main research agent."""
    print("\n" + "=" * 60)
    print("DEMO: Research Agent (Combined)")
    print("=" * 60)
    
    agent = ResearchAgent("research_docs")
    
    # Ensure we have some local documents
    if len(agent.list_local_documents()) == 0:
        print("\nAdding sample documents...")
        agent.add_local_document("sustainability.txt", 
                                "Sustainable packaging is becoming increasingly important in e-commerce. "
                                "Companies are adopting biodegradable materials like cornstarch and mushrooms "
                                "to reduce environmental impact and meet consumer demand for eco-friendly options.")
    
    # Conduct research
    print("\nConducting research on 'sustainable packaging':")
    results = agent.research("sustainable packaging", max_web_results=3, max_file_results=3)
    
    print(f"\n{results['summary']}")
    
    # Display web results
    if results["web_results"]:
        print("\n" + "-" * 60)
        print("Web Results:")
        print("-" * 60)
        for i, result in enumerate(results["web_results"], 1):
            print(f"\n  {i}. {result['title']}")
            print(f"     Source: {result['source']} | Date: {result['date']}")
            print(f"     {result['summary']}")
    
    # Display local results
    if results["local_results"]:
        print("\n" + "-" * 60)
        print("Local Results:")
        print("-" * 60)
        for i, result in enumerate(results["local_results"], 1):
            print(f"\n  {i}. {result['filename']}")
            print(f"     Relevance: {result['relevance_score']:.2f}")
            print(f"     Preview: {result['preview']}")
    
    # Show research history
    print("\n" + "-" * 60)
    print("Research History:")
    print("-" * 60)
    history = agent.get_research_history()
    for entry in history:
        print(f"  - {entry['timestamp']}: '{entry['query']}' ({entry['result_count']} results)")


def demo_source_comparison():
    """Demo source comparison feature."""
    print("\n" + "=" * 60)
    print("DEMO: Source Comparison")
    print("=" * 60)
    
    agent = ResearchAgent("research_docs")
    
    # Ensure we have some local documents
    if len(agent.list_local_documents()) == 0:
        agent.add_local_document("sustainability.txt", 
                                "Sustainable packaging is becoming increasingly important in e-commerce. "
                                "Companies are adopting biodegradable materials like cornstarch and mushrooms "
                                "to reduce environmental impact and meet consumer demand for eco-friendly options.")
    
    comparison = agent.compare_sources("sustainable packaging")
    
    print(f"\nQuery: {comparison['query']}")
    print(f"Local sources found: {comparison['local_count']}")
    print(f"Web sources found: {comparison['web_count']}")
    
    if comparison['local_sources']:
        print("\nLocal sources:")
        for source in comparison['local_sources']:
            print(f"  - {source}")
    
    if comparison['web_sources']:
        print("\nWeb sources:")
        for source in comparison['web_sources']:
            print(f"  - {source}")
    
    overlap = comparison['overlap_analysis']
    if overlap['common_keywords']:
        print(f"\nCommon keywords: {', '.join(overlap['common_keywords'][:5])}")


def main():
    """Run all demos."""
    print("\n" + "=" * 60)
    print("DEEP RESEARCH AGENT - DEMO")
    print("=" * 60)
    
    try:
        # Run individual demos
        demo_file_retrieval()
        demo_web_search()
        demo_research_agent()
        demo_source_comparison()
        
        print("\n" + "=" * 60)
        print("DEMO COMPLETE")
        print("=" * 60)
        print("\nTo run the unit tests, execute:")
        print("  pytest tests/")
        print("\nTo run tests with coverage:")
        print("  pytest tests/ --cov=src --cov-report=html")
        
    except Exception as e:
        print(f"\nError during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()