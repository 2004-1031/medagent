"""
Generate open-ended answers from JSONL dataset
This script reads questions from the JSONL file and generates agent responses
"""
import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from ehr_agent_tools.ehr_agent import EHRAgent
from ehr_agent_tools.evaluation import load_test_dataset_from_jsonl, load_combined_test_cases


def generate_results(
    input_jsonl: str,
    output_file: str,
    num_samples: int = 50,
    agent_model: str = None,
    data_dir: str = None,
    num_samples_per_dataset: int = 200
):
    """
    Generate open-ended answers from JSONL dataset
    
    Args:
        input_jsonl: Path to input JSONL file
        output_file: Path to output JSON file
        num_samples: Number of samples to process
        agent_model: Model to use for agent (defaults to DEFAULT_AGENT_MODEL from config)
    """
    # Use default model from config if not specified
    from ehr_agent_tools.config import DEFAULT_AGENT_MODEL
    if agent_model is None:
        agent_model = DEFAULT_AGENT_MODEL
    
    print("="*80)
    print("EHR Agent - Generate Open-ended Results")
    print("="*80)
    
    # Load test cases
    if data_dir:
        print(f"\n1. Loading test cases from data directory: {data_dir}")
        test_cases = load_combined_test_cases(
            data_dir=data_dir,
            num_samples_per_dataset=num_samples_per_dataset
        )
        print(f"   ✓ Loaded {len(test_cases)} test cases ({num_samples_per_dataset} per dataset)")
    else:
        print(f"\n1. Loading test cases from: {input_jsonl}")
        test_cases = load_test_dataset_from_jsonl(input_jsonl, num_samples=num_samples)
        print(f"   ✓ Loaded {len(test_cases)} test cases")

    total_samples = len(test_cases)
    
    # Initialize agent
    print(f"\n2. Initializing EHR Agent (model: {agent_model})...")
    agent = EHRAgent(model_name=agent_model)
    print("   ✓ Agent initialized with four tools:")
    print("     - Dense Retrieval (Textbook Embeddings)")
    print("     - Sparse Retrieval (Textbook BM25)")
    print("     - Structured Query (Textbook Metadata)")
    print("     - Web Search (Tavily)")
    
    # Generate responses
    print(f"\n3. Generating responses for {len(test_cases)} questions...")
    print("   This may take a while depending on complexity of questions")
    print("-" * 80)
    
    results = []
    for i, test_case in enumerate(test_cases, 1):
        question = test_case.get('question', '')
        conversation_history = test_case.get('conversation_history', None)
        prompt_id = test_case.get('prompt_id', f'sample_{i}')
        
        print(f"\n[{i}/{len(test_cases)}] Processing question:")
        print(f"   ID: {prompt_id}")
        print(f"   Question: {question[:100]}..." if len(question) > 100 else f"   Question: {question}")
        if conversation_history and len(conversation_history) > 1:
            print(f"   Multi-turn conversation: {len(conversation_history)} turns")
        
        try:
            # Generate response using agent with conversation history if available
            agent_response = agent.run(question, conversation_history=conversation_history)
            
            # Create result entry
            result = {
                'prompt_id': prompt_id,
                'question': question,
                'agent_response': agent_response,
                'timestamp': datetime.now().isoformat(),
                'model': agent_model,
                'status': 'success'
            }
            
            # Add metadata if available
            if 'tags' in test_case:
                result['tags'] = test_case['tags']
            if 'expected_answer' in test_case:
                result['expected_answer'] = test_case['expected_answer']
            
            results.append(result)
            
            print(f"   ✓ Success - Generated {len(agent_response)} characters")
            
        except Exception as e:
            print(f"   ✗ Error: {str(e)}")
            result = {
                'prompt_id': prompt_id,
                'question': question,
                'agent_response': None,
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
                'model': agent_model,
                'status': 'error'
            }
            results.append(result)
    
    # Save results
    print(f"\n4. Saving results to: {output_file}")
    output_data = {
        'metadata': {
            'input_file': input_jsonl if input_jsonl else data_dir,
            'num_samples': total_samples,
            'total_processed': len(results),
            'successful': len([r for r in results if r.get('status') == 'success']),
            'failed': len([r for r in results if r.get('status') == 'error']),
            'generated_at': datetime.now().isoformat(),
            'model': agent_model
        },
        'results': results
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"   ✓ Results saved successfully")
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total processed: {len(results)}")
    print(f"Successful: {len([r for r in results if r.get('status') == 'success'])}")
    print(f"Failed: {len([r for r in results if r.get('status') == 'error'])}")
    print(f"Output file: {output_file}")
    print("="*80)
    
    return results


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate open-ended EHR agent results')
    parser.add_argument(
        '--input', 
        type=str, 
        default=None,
        help='Optional input JSONL file path (overrides --data-dir if provided)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Directory containing test datasets (default: data)'
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default=None,
        help='Output JSON file path (default: results_{timestamp}.json)'
    )
    parser.add_argument(
        '--num-samples', 
        type=int, 
        default=50,
        help='Number of samples to process when using --input JSONL (default: 50)'
    )
    parser.add_argument(
        '--per-dataset',
        type=int,
        default=200,
        help='Number of samples to process per dataset when using --data-dir (default: 200)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Model to use for agent (default: from config or gpt-3.5-turbo)'
    )
    
    args = parser.parse_args()
    
    # Validate dataset sources
    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Error: Input file not found: {args.input}")
            print("Please check the file path")
            return
    else:
        data_path = Path(args.data_dir)
        if not data_path.exists():
            print(f"Error: Data directory not found: {args.data_dir}")
            print("Please check the directory path")
            return
    
    # Generate output filename if not provided
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"results_{timestamp}.json"
    
    # Check environment
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not set")
        print("   Please set it to use the agent")
        return
    
    # Generate results
    try:
        generate_results(
            input_jsonl=args.input,
            output_file=args.output,
            num_samples=args.num_samples,
            agent_model=args.model,
            data_dir=args.data_dir if not args.input else None,
            num_samples_per_dataset=args.per_dataset
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

