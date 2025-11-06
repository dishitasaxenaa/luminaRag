"""
Test client for RAG System API
Usage: python test_client.py
"""

import requests
import json
from pathlib import Path

BASE_URL = "http://localhost:8000"

def test_health():
    """Test health check endpoint"""
    print("\n=== Testing Health Check ===")
    response = requests.get(f"{BASE_URL}/")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

def test_upload_pdf(pdf_path: str):
    """Test PDF upload"""
    print(f"\n=== Testing PDF Upload: {pdf_path} ===")
    if not Path(pdf_path).exists():
        print(f"File not found: {pdf_path}")
        return
    
    with open(pdf_path, 'rb') as f:
        files = {'file': (Path(pdf_path).name, f, 'application/pdf')}
        response = requests.post(f"{BASE_URL}/upload/pdf", files=files)
    
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

def test_upload_url(url: str, title: str = None):
    """Test URL upload"""
    print(f"\n=== Testing URL Upload: {url} ===")
    data = {"url": url}
    if title:
        data["title"] = title
    
    response = requests.post(f"{BASE_URL}/upload/url", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

def test_upload_note(content: str, title: str = None):
    """Test text note upload"""
    print(f"\n=== Testing Text Note Upload ===")
    data = {"content": content}
    if title:
        data["title"] = title
    
    response = requests.post(f"{BASE_URL}/upload/note", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

def test_query(question: str, k: int = 6):
    """Test query endpoint"""
    print(f"\n=== Testing Query: {question} ===")
    data = {"question": question, "k": k}
    response = requests.post(f"{BASE_URL}/query", json=data)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\nQuestion: {result['question']}")
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\n--- Sources ({len(result['sources'])}) ---")
        for i, source in enumerate(result['sources'], 1):
            print(f"\n[{i}] Source: {source['source']}")
            if source.get('page'):
                print(f"    Page: {source['page']}")
            print(f"    Content: {source['content'][:200]}...")
    else:
        print(f"Error: {response.text}")

def test_stats():
    """Test stats endpoint"""
    print("\n=== Testing Stats ===")
    response = requests.get(f"{BASE_URL}/stats")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

def main():
    """Run all tests"""
    print("=" * 60)
    print("RAG System API Test Client")
    print("=" * 60)
    
    # Test health
    test_health()
    
    # Test uploading a text note
    test_upload_note(
        content="""
        Python is a high-level, interpreted programming language. 
        It was created by Guido van Rossum and first released in 1991. 
        Python emphasizes code readability and uses significant indentation.
        It supports multiple programming paradigms including procedural, 
        object-oriented, and functional programming.
        """,
        title="Python Programming Language Overview"
    )
    
    # Test uploading a URL
    test_upload_url(
        url="https://en.wikipedia.org/wiki/Artificial_intelligence",
        title="AI Wikipedia Article"
    )
    
    # Test uploading a PDF (you need to provide a PDF file)
    # test_upload_pdf("sample.pdf")
    
    # Check stats
    test_stats()
    
    # Test queries
    test_query("What is Python?", k=3)
    test_query("Who created Python and when?", k=3)
    test_query("What is artificial intelligence?", k=4)
    
    print("\n" + "=" * 60)
    print("Tests completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()