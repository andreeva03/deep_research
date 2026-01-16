"""
Web Scraper for Deep Research Agent

Fetches and extracts full article content from URLs to enable
deep analysis and extraction of specific data like product models,
prices, and specifications.
"""

import re
from typing import Optional, Dict, List
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup


class WebScraper:
    """Fetches and extracts clean article content from web pages."""

    def __init__(self, timeout: int = 10, user_agent: Optional[str] = None):
        """Initialize the web scraper.

        Args:
            timeout: Request timeout in seconds
            user_agent: Custom user agent string (uses a default if None)
        """
        self.timeout = timeout
        self.session = requests.Session()
        
        # Set a realistic user agent to avoid being blocked
        if user_agent is None:
            self.user_agent = (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        else:
            self.user_agent = user_agent
        
        self.session.headers.update({"User-Agent": self.user_agent})

    def fetch_content(self, url: str) -> Optional[Dict]:
        """Fetch and extract content from a URL.

        Args:
            url: The URL to fetch content from

        Returns:
            Dictionary with title, content, and metadata, or None if failed
        """
        if not url or not self._is_valid_url(url):
            return None

        try:
            # Stealth Mode: mimic a real Chrome browser on Windows to reduce 403 blocks.
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
                "Accept-Encoding": "gzip, deflate, br",
                "Referer": "https://www.google.com/",
            }

            response = self.session.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()

            # Parse the HTML
            soup = BeautifulSoup(response.content, "lxml")
            
            # Extract content
            title = self._extract_title(soup)
            content = self._extract_article_content(soup)
            author = self._extract_author(soup)
            publish_date = self._extract_publish_date(soup)
            
            # Clean up the content
            content = self._clean_content(content)
            
            return {
                "url": url,
                "title": title or self._get_fallback_title(soup, url),
                "content": content,
                "author": author or "",
                "publish_date": publish_date or "",
                "word_count": len(content.split()) if content else 0,
                "source": urlparse(url).netloc,
            }
            
        except requests.exceptions.SSLError as e:
            # Keep TLS verification enabled, but handle SSL issues gracefully.
            print(f"[WebScraper] SSL error fetching {url}: {e}")
            return None
        except requests.RequestException as e:
            print(f"[WebScraper] Failed to fetch {url}: {e}")
            return None
        except Exception as e:
            print(f"[WebScraper] Error processing {url}: {e}")
            return None

    def _is_valid_url(self, url: str) -> bool:
        """Check if URL is valid and accessible."""
        try:
            parsed = urlparse(url)
            return bool(parsed.scheme) and bool(parsed.netloc)
        except Exception:
            return False

    def _extract_title(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract the article title from the page."""
        # Try common title selectors in order of preference
        selectors = [
            ("h1", {}),
            ("meta[property='og:title']", {"content"}),
            ("meta[name='twitter:title']", {"content"}),
            ("title", {}),
        ]
        
        for selector, attr in selectors:
            element = soup.select_one(selector)
            if element:
                if attr:
                    return element.get(attr.pop())
                return element.get_text(strip=True)
        
        return None

    def _get_fallback_title(self, soup: BeautifulSoup, url: str) -> str:
        """Get a fallback title if extraction fails."""
        title = soup.title.get_text(strip=True) if soup.title else ""
        return title or urlparse(url).netloc

    def _extract_article_content(self, soup: BeautifulSoup) -> str:
        """Extract the main article content from the page."""
        # Remove unwanted elements
        for element in soup.find_all([
            "script", "style", "nav", "header", "footer",
            "aside", "iframe", "noscript", "form", "button",
            "svg", "path", "use"
        ]):
            element.decompose()
        
        # Remove elements with common ad/sidebar classes
        for element in soup.find_all(class_=re.compile(
            r"(ad|advertisement|sidebar|comment|related|share|social|cookie|popup)",
            re.IGNORECASE
        )):
            element.decompose()
        
        # Try to find the main article content
        content_selectors = [
            "article",
            "main",
            '[role="main"]',
            ".article-content",
            ".post-content",
            ".entry-content",
            ".content",
            "#content",
            "#main-content",
            ".article-body",
            ".post-body",
        ]
        
        for selector in content_selectors:
            element = soup.select_one(selector)
            if element:
                return self._extract_text_from_element(element)
        
        # Fallback: extract from body
        body = soup.find("body")
        if body:
            return self._extract_text_from_element(body)
        
        return ""

    def _extract_text_from_element(self, element) -> str:
        """Extract clean text from an element."""
        paragraphs = []
        
        # Get all paragraphs and list items
        for tag in element.find_all(["p", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
            text = tag.get_text(strip=True)
            if text and len(text) > 20:  # Filter out very short elements
                paragraphs.append(text)
        
        return "\n\n".join(paragraphs)

    def _extract_author(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract the author name from the page."""
        selectors = [
            ("meta[name='author']", {"content"}),
            ("meta[property='article:author']", {"content"}),
            ("[rel='author']", {}),
            (".author", {}),
            (".byline", {}),
            (".post-author", {}),
        ]
        
        for selector, attr in selectors:
            element = soup.select_one(selector)
            if element:
                if attr:
                    return element.get(attr.pop())
                return element.get_text(strip=True)
        
        return None

    def _extract_publish_date(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract the publish date from the page."""
        selectors = [
            ("meta[property='article:published_time']", {"content"}),
            ("meta[name='date']", {"content"}),
            ("meta[name='pubdate']", {"content"}),
            ("time", {"datetime"}),
            (".publish-date", {}),
            (".post-date", {}),
            (".date", {}),
        ]
        
        for selector, attr in selectors:
            element = soup.select_one(selector)
            if element:
                if attr:
                    return element.get(attr.pop())
                return element.get_text(strip=True)
        
        return None

    def _clean_content(self, content: str) -> str:
        """Clean up the extracted content."""
        if not content:
            return ""
        
        # Remove excessive whitespace
        content = re.sub(r"\n{3,}", "\n\n", content)
        content = re.sub(r" +", " ", content)
        
        # Remove common boilerplate
        boilerplate_patterns = [
            r"Click here to read more",
            r"Read the full article",
            r"Subscribe to our newsletter",
            r"Follow us on",
            r"Share this article",
            r"Related articles?",
            r"Also read:",
            r"Continue reading",
        ]
        
        for pattern in boilerplate_patterns:
            content = re.sub(pattern, "", content, flags=re.IGNORECASE)
        
        return content.strip()

    def fetch_multiple(self, urls: List[str], max_concurrent: int = 5) -> List[Dict]:
        """Fetch content from multiple URLs.

        Args:
            urls: List of URLs to fetch
            max_concurrent: Maximum number of concurrent requests

        Returns:
            List of content dictionaries (failed URLs are omitted)
        """
        results = []
        
        for url in urls:
            content = self.fetch_content(url)
            if content:
                results.append(content)
        
        return results


def scrape_url(url: str) -> Optional[Dict]:
    """Convenience function to scrape a single URL."""
    scraper = WebScraper()
    return scraper.fetch_content(url)


if __name__ == "__main__":
    # Test the web scraper
    print("Testing Web Scraper")
    print("=" * 50)
    
    test_url = "https://example.com"
    result = scrape_url(test_url)
    
    if result:
        print(f"\nTitle: {result['title']}")
        print(f"Source: {result['source']}")
        print(f"Author: {result['author']}")
        print(f"Date: {result['publish_date']}")
        print(f"Word count: {result['word_count']}")
        print(f"\nContent preview:\n{result['content'][:500]}...")
    else:
        print("Failed to fetch content")