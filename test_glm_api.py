"""Test script to verify GLM API integration."""

from src.llm_summarizer import LLMSummarizer

def test_glm_api():
    """Test the GLM API integration with a simple query."""
    print("Testing GLM API integration...")
    print("=" * 60)

    try:
        # Initialize the summarizer with GLM
        summarizer = LLMSummarizer(model_name="glm-4")
        print("[OK] LLMSummarizer initialized successfully with GLM-4")

        # Test query rewrite
        test_query = "what is artificial intelligence"
        rewritten = summarizer.rewrite_query(test_query)
        print("[OK] Query rewrite test passed:")
        print(f"  Original: {test_query}")
        print(f"  Rewritten: {rewritten}")

        # Test summarization with mock data
        web_results = [
            {
                "title": "Introduction to AI",
                "summary": "Artificial intelligence is a branch of computer science that aims to create intelligent machines.",
                "url": "https://example.com/ai-intro"
            }
        ]
        local_results = []

        summary = summarizer.summarize(
            query=test_query,
            web_results=web_results,
            local_results=local_results
        )
        print("\n[OK] Summarization test passed:")
        print(f"  Generated summary preview: {summary[:200]}...")

        print("\n" + "=" * 60)
        print("All GLM API tests passed successfully!")
        return True

    except Exception as e:
        print(f"\n[FAIL] Test failed with error: {e}")
        print("\nPlease ensure:")
        print("1. You have a valid GLM API key")
        print("2. The GLM_API_KEY environment variable is set")
        print("3. You have internet connectivity")
        return False

if __name__ == "__main__":
    test_glm_api()