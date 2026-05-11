#!/usr/bin/env python3
"""
Test script for RAG Service endpoints
"""

import requests
import json
import time
from typing import Dict, Any

# Configuration
BASE_URL = "http://localhost:8001"
TIMEOUT = 30

def test_endpoint(method: str, endpoint: str, data: Dict[str, Any] = None, 
                 files: Dict[str, Any] = None, description: str = "") -> bool:
    """Test a specific endpoint"""
    url = f"{BASE_URL}{endpoint}"
    
    try:
        print(f"🔍 Testing {description or endpoint}...")
        
        if method.upper() == "GET":
            response = requests.get(url, timeout=TIMEOUT)
        elif method.upper() == "POST":
            if files:
                response = requests.post(url, data=data, files=files, timeout=TIMEOUT)
            else:
                response = requests.post(url, json=data, timeout=TIMEOUT)
        else:
            print(f"❌ Unsupported method: {method}")
            return False
        
        if response.status_code == 200:
            print(f"✅ {description or endpoint} - PASSED")
            if response.headers.get('content-type', '').startswith('application/json'):
                result = response.json()
                if 'total_documents' in result:
                    print(f"   📊 Documents: {result.get('total_documents', 'N/A')}")
                if 'total_results' in result:
                    print(f"   🔍 Results: {result.get('total_results', 'N/A')}")
                if 'confidence' in result:
                    print(f"   🤖 Confidence: {result.get('confidence', 'N/A'):.3f}")
                if 'answer' in result and result['answer']:
                    print(f"   📄 Has Answer: True")
            return True
        else:
            print(f"❌ {description or endpoint} - FAILED")
            print(f"   Status: {response.status_code}")
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ {description or endpoint} - FAILED")
        print(f"   Error: {str(e)}")
        return False

def wait_for_service():
    """Wait for service to be ready"""
    print("⏳ Waiting for service to be ready...")
    
    for i in range(30):  # Wait up to 30 seconds
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                print("✅ Service is ready!")
                return True
        except:
            pass
        
        time.sleep(1)
        print(f"   Attempt {i+1}/30...")
    
    print("❌ Service failed to start")
    return False

def main():
    """Run all tests"""
    print("🐳 RAG Service Testing")
    print("=" * 50)
    
    # Wait for service
    if not wait_for_service():
        return
    
    print("\n🐳 Testing RAG Service Endpoints")
    print("=" * 50)
    
    tests = [
        ("GET", "/health", None, None, "Basic Health"),
        ("GET", "/", None, None, "Root Endpoint"),
        ("GET", "/rag/health", None, None, "RAG Health"),
        ("GET", "/rag/stats", None, None, "RAG Stats"),
        ("POST", "/rag/search", {
            "query": "экологическая безопасность",
            "top_k": 3
        }, None, "Search"),
        ("POST", "/rag/qa", {
            "question": "Что такое экологическая безопасность?",
            "top_k": 3
        }, None, "Question Answering"),
        ("GET", "/ocr/engines", None, None, "OCR Engines"),
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test_endpoint(*test):
            passed += 1
        time.sleep(0.5)  # Small delay between tests
    
    # Summary
    print("\n📊 Test Summary")
    print("=" * 50)
    print(f"Passed: {passed}/{total}")
    print(f"Success Rate: {(passed/total)*100:.1f}%")
    
    if passed == total:
        print("🎉 All tests passed!")
    else:
        print("⚠️ Some tests failed.")
    
    # Save results
    results = {
        "timestamp": time.time(),
        "total_tests": total,
        "passed_tests": passed,
        "success_rate": (passed/total)*100,
        "base_url": BASE_URL
    }
    
    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Test results saved to: test_results.json")

if __name__ == "__main__":
    main()
