"""
Verification script to check if EHR Agent setup is correct
"""
import os
import sys
from pathlib import Path

def check_imports():
    """Check if all required packages can be imported"""
    print("Checking imports...")
    errors = []
    
    try:
        import smolagents
        print("  ✓ smolagents")
    except ImportError as e:
        errors.append(f"  ✗ smolagents: {e}")
        print(f"  ✗ smolagents: {e}")
    
    try:
        from sentence_transformers import SentenceTransformer
        print("  ✓ sentence-transformers")
    except ImportError as e:
        errors.append(f"  ✗ sentence-transformers: {e}")
        print(f"  ✗ sentence-transformers: {e}")
    
    try:
        import chromadb
        print("  ✓ chromadb")
    except ImportError as e:
        errors.append(f"  ✗ chromadb: {e}")
        print(f"  ✗ chromadb: {e}")
    
    try:
        import pandas
        print("  ✓ pandas")
    except ImportError as e:
        errors.append(f"  ✗ pandas: {e}")
        print(f"  ✗ pandas: {e}")
    
    try:
        from tavily import TavilyClient
        print("  ✓ tavily-python")
    except ImportError:
        print("  ⚠ tavily-python (optional, for web search)")
    
    try:
        from openai import OpenAI
        print("  ✓ openai")
    except ImportError as e:
        errors.append(f"  ✗ openai: {e}")
        print(f"  ✗ openai: {e}")
    
    return len(errors) == 0

def check_env_vars():
    """Check environment variables"""
    print("\nChecking environment variables...")
    issues = []
    
    if os.getenv("OPENAI_API_KEY"):
        print("  ✓ OPENAI_API_KEY is set")
    else:
        issues.append("  ⚠ OPENAI_API_KEY not set (required)")
        print("  ⚠ OPENAI_API_KEY not set (required)")
    
    if os.getenv("TAVILY_API_KEY"):
        print("  ✓ TAVILY_API_KEY is set")
    else:
        print("  ⚠ TAVILY_API_KEY not set (optional, for web search)")
    
    return len(issues) == 0

def check_textbook_data():
    """Check if the medical textbook knowledge base exists"""
    print("\nChecking medical textbook knowledge base...")
    
    textbooks_root = Path(__file__).parent.parent / "textbooks"
    text_files = list(textbooks_root.rglob("*.txt"))
    
    if textbooks_root.exists() and text_files:
        print(f"  ✓ Found {len(text_files)} textbook files under {textbooks_root}")
        return True
    elif textbooks_root.exists():
        print(f"  ✗ No .txt files found under {textbooks_root}")
        print("    Please ensure the textbooks directory contains the expected content.")
        return False
    else:
        print(f"  ✗ Textbook directory not found at {textbooks_root}")
        print("    Expected structure: textbooks/<language>/<book>.txt")
        return False

def check_tools():
    """Check if tools can be imported"""
    print("\nChecking EHR agent tools...")
    try:
        from ehr_agent_tools import DenseRetrievalTool, SparseRetrievalTool, TavilyWebSearchTool
        print("  ✓ DenseRetrievalTool")
        print("  ✓ SparseRetrievalTool")
        print("  ✓ TavilyWebSearchTool")
        return True
    except Exception as e:
        print(f"  ✗ Error importing tools: {e}")
        return False

def check_agent():
    """Check if agent can be initialized"""
    print("\nChecking EHR agent...")
    try:
        from ehr_agent_tools.ehr_agent import EHRAgent
        # Just check if class exists, don't actually initialize (requires API key)
        print("  ✓ EHRAgent class available")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def main():
    """Run all checks"""
    print("="*60)
    print("EHR Agent Setup Verification")
    print("="*60)
    
    results = []
    results.append(("Imports", check_imports()))
    results.append(("Environment Variables", check_env_vars()))
    results.append(("Textbook Knowledge Base", check_textbook_data()))
    results.append(("Tools", check_tools()))
    results.append(("Agent", check_agent()))
    
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name}: {status}")
        if not passed:
            all_passed = False
    
    print("="*60)
    if all_passed:
        print("✓ All checks passed! Setup looks good.")
    else:
        print("⚠ Some checks failed. Please review the issues above.")
        print("\nFor help, see:")
        print("  - ehr_agent_tools/SETUP.md")
        print("  - ehr_agent_tools/README.md")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

