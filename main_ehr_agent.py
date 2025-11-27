"""
Main entry point for EHR Agent
"""
import os
import sys
from pathlib import Path

# Add ehr_agent_tools to path
sys.path.append(str(Path(__file__).parent))

from ehr_agent_tools.ehr_agent import EHRAgent
from ehr_agent_tools.evaluation import EHREvaluator, load_test_dataset


def main():
    """Main function"""
    print("EHR Agent - Electronic Health Record Query Agent")
    print("=" * 60)
    
    # Check environment
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not set")
        print("   Please set it to use the agent")
        return
    
    # Initialize agent
    print("\nInitializing agent...")
    agent = EHRAgent()  # Uses DEFAULT_AGENT_MODEL from config
    
    # Check if indices exist, offer to build if not
    print("\nAgent ready!")
    print("\nUsage examples:")
    print("1. Build indices: agent.build_indices(sample_size=10000)")
    print("2. Query: agent.run('your question')")
    print("3. Evaluate: python -m ehr_agent_tools.evaluation")
    
    # Interactive mode
    print("\n" + "-" * 60)
    print("Interactive Mode (type 'quit' to exit)")
    print("-" * 60)
    
    while True:
        try:
            query = input("\nEnter your query: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                break
            if not query:
                continue
            
            print("\nProcessing...")
            response = agent.run(query)
            print("\nResponse:")
            print(response)
            
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()

