"""
Demo script for EHR Agent
Demonstrates usage of the EHR agent with three retrieval tools
"""
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from ehr_agent_tools.ehr_agent import EHRAgent
from ehr_agent_tools.evaluation import EHREvaluator, load_test_dataset


def demo_basic_usage():
    """Demo basic agent usage"""
    print("="*60)
    print("EHR Agent Demo - Basic Usage")
    print("="*60)
    
    # Initialize agent
    print("\n1. Initializing EHR Agent...")
    agent = EHRAgent()  # Uses DEFAULT_AGENT_MODEL from config
    print("   ✓ Agent initialized with four tools:")
    print("     - Dense Retrieval (bge-m3)")
    print("     - Sparse Retrieval (BM25)")
    print("     - Structured Query (SQL)")
    print("     - Web Search (Tavily)")
    
    # Example queries
    queries = [
        "Find cases of patients with chest pain",
        "What are the latest diabetes treatment guidelines?",
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n{i}. Query: {query}")
        print("-" * 60)
        try:
            response = agent.run(query)
            print(f"Response:\n{response[:500]}...")
        except Exception as e:
            print(f"Error: {e}")


def demo_index_building():
    """Demo index building"""
    print("\n" + "="*60)
    print("EHR Agent Demo - Index Building")
    print("="*60)
    
    agent = EHRAgent()  # Uses DEFAULT_AGENT_MODEL from config
    
    print("\nBuilding indices (this may take a while)...")
    print("Note: This only needs to be done once or when rebuilding")
    
    # Uncomment to actually build indices
    # agent.build_indices(sample_size=1000, rebuild=False)
    print("(Skipping actual index building for demo)")


def demo_evaluation():
    """Demo evaluation framework"""
    print("\n" + "="*60)
    print("EHR Agent Demo - Evaluation")
    print("="*60)
    
    # Try to load from data directory
    data_dir = Path(__file__).parent.parent / "data"
    
    if data_dir.exists():
        print(f"\nLoading samples from datasets under {data_dir}")
        from ehr_agent_tools.evaluation import load_combined_test_cases
        test_cases = load_combined_test_cases(str(data_dir), num_samples_per_dataset=5)
        print(f"Loaded {len(test_cases)} test cases from combined datasets")
    else:
        # Fallback to JSON test dataset
        test_dataset_path = Path(__file__).parent / "test_dataset.json"
        if test_dataset_path.exists():
            print("\nLoading test dataset from JSON...")
            test_cases = load_test_dataset(str(test_dataset_path))
            print(f"Loaded {len(test_cases)} test cases")
        else:
            print(f"Test dataset not found at {test_dataset_path} or datasets in {data_dir}")
            return
    
    # Run evaluation
    print("\nRunning evaluation (this may take a while)...")
    evaluator = EHREvaluator()
    # Uncomment to run actual evaluation
    # results = evaluator.evaluate_dataset(test_cases, output_file="evaluation_results.json")
    # evaluator.print_statistics(results)
    print("(Skipping actual evaluation for demo)")


def main():
    """Main demo function"""
    print("\n" + "="*60)
    print("EHR Agent for Electronic Health Records")
    print("Tools: Dense Retrieval | Sparse Retrieval | Web Search")
    print("="*60)
    
    # Check for required environment variables
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️  Warning: OPENAI_API_KEY not set")
        print("   Some features may not work without API key")
    
    if not os.getenv("TAVILY_API_KEY"):
        print("\n⚠️  Warning: TAVILY_API_KEY not set")
        print("   Web search tool will not work without API key")
    
    # Run demos
    try:
        demo_basic_usage()
        demo_index_building()
        demo_evaluation()
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("Demo completed!")
    print("="*60)


if __name__ == "__main__":
    main()

