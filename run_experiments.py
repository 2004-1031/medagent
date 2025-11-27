"""
Experimental Script - Run different agent modes
Supports: 
- LLM: Pure LLM only
- LLM+RAG: LLM with RAG tools (dense, sparse, structured query)
- LLM+Web: LLM with Web Search (returns 10 snippets)
- MedAgent: LLM with RAG + Web Search (Web Search uses RAG reranking)
- Agentic RAG: LLM autonomously decides when to use tools
"""
import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from collections import defaultdict

sys.path.append(str(Path(__file__).parent))

from ehr_agent_tools.ehr_agent import EHRAgent
from ehr_agent_tools.evaluation import load_test_dataset_from_jsonl, load_combined_test_cases
from ehr_agent_tools.config import DEFAULT_AGENT_MODEL, OPENAI_API_KEY


def make_json_serializable(obj):
    """
    Recursively convert an object to JSON-serializable format.
    Handles functions, non-serializable types, etc.
    """
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    elif isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, (datetime,)):
        return obj.isoformat()
    elif callable(obj):
        # Convert functions to string representation
        return f"<function: {obj.__name__ if hasattr(obj, '__name__') else str(obj)}>"
    else:
        # Try to convert to string, or return a placeholder
        try:
            return str(obj)
        except:
            return f"<non-serializable: {type(obj).__name__}>"


def run_experiment(
    input_jsonl: str,
    output_dir: str,
    num_samples: int = 10,
    agent_model: str = None,
    load_embedding: bool = True,
    data_dir: str = None,
    num_samples_per_dataset: int = 200,
    max_retries: int = 3,
    retry_delay: float = 2.0
):
    """
    Run experiments for four different agent modes
    
    Args:
        input_jsonl: Path to input JSONL file
        output_dir: Directory to save results
        num_samples: Number of samples to process
        agent_model: Model to use for agent
        load_embedding: Whether to load embedding model (default: True)
    """
    # Use default model if not specified
    if agent_model is None:
        agent_model = DEFAULT_AGENT_MODEL
    
    print("="*80)
    print("EHR Agent - Experimental Comparison")
    print("="*80)
    print(f"Model: {agent_model}")
    print(f"Load Embedding: {load_embedding}")
    print(f"Number of Samples: {num_samples}")
    print("="*80)
    print("\nKey Features:")
    print("  • Agentic RAG: LLM autonomously decides when to use tools")
    print("  • Web Search: Returns 10 snippets by default")
    print("  • RAG Reranking: Web Search results reranked using dense retrieval (when available)")
    print("="*80)
    
    # Load test cases
    if data_dir:
        print(f"\n1. Loading test cases from data directory: {data_dir}")
        test_cases = load_combined_test_cases(
            data_dir=data_dir,
            num_samples_per_dataset=num_samples_per_dataset
        )
        print(f"   ✓ Loaded {len(test_cases)} test cases ({num_samples_per_dataset} per dataset)")
        
        # Group test cases by dataset
        test_cases_by_dataset = defaultdict(list)
        for test_case in test_cases:
            dataset_name = test_case.get('dataset', 'unknown')
            test_cases_by_dataset[dataset_name].append(test_case)
        
        print(f"\n   Dataset breakdown:")
        for dataset_name, cases in test_cases_by_dataset.items():
            print(f"     - {dataset_name}: {len(cases)} cases")
    else:
        print(f"\n1. Loading test cases from: {input_jsonl}")
        test_cases = load_test_dataset_from_jsonl(input_jsonl, num_samples=num_samples)
        print(f"   ✓ Loaded {len(test_cases)} test cases")
        # For single file input, treat as one dataset
        test_cases_by_dataset = {'single_file': test_cases}

    total_samples = len(test_cases)
    input_source = input_jsonl if input_jsonl else data_dir
    
    # Define experiment modes
    # Note: 
    # - Agentic RAG: LLM autonomously decides whether to use tools
    # - Web Search: Returns 10 snippets by default, with RAG reranking when dense_retriever is available
    modes = [
        ('llm', 'LLM Only'),
        ('llm_rag', 'LLM + RAG'),
        ('llm_web', 'LLM + Web Search (10 snippets)'),
        ('medagent', 'MedAgent (RAG + Web Search with RAG reranking)'),
        ('agentic', 'Agentic RAG (LLM decides when to use tools)')
    ]
    
    # Create base output directory
    base_output_path = Path(output_dir)
    base_output_path.mkdir(parents=True, exist_ok=True)
    
    # Run experiments for each dataset separately
    all_results = {}
    
    # Process each dataset separately
    for dataset_name, dataset_test_cases in test_cases_by_dataset.items():
        print(f"\n{'='*80}")
        print(f"Processing Dataset: {dataset_name} ({len(dataset_test_cases)} cases)")
        print(f"{'='*80}")
        
        # Create dataset-specific output directory
        dataset_output_path = base_output_path / dataset_name
        dataset_output_path.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {dataset_output_path}")
        
        # Run experiments for each mode for this dataset
        dataset_results = {}
        
        for mode, mode_name in modes:
            print(f"\n{'='*80}")
            print(f"Running Experiment: {mode_name} ({mode}) - Dataset: {dataset_name}")
            print(f"{'='*80}")
            
            # Initialize agent with specific mode
            print(f"\nInitializing agent in '{mode}' mode...")
            try:
                agent = EHRAgent(
                    model_name=agent_model,
                    mode=mode,
                    load_embedding=load_embedding if mode in ['llm_rag', 'medagent', 'agentic'] else False
                )
                print(f"   ✓ Agent initialized with mode: {mode_name}")
                
                # Verify tool configuration
                if mode == 'agentic':
                    # Verify all tools are available for agentic mode
                    if agent.dense_tool and agent.sparse_tool and agent.structured_tool and agent.web_tool:
                        print("   ✓ All tools initialized and available")
                        if agent.web_tool.enable_reranking and agent.web_tool.dense_retriever:
                            print("   ✓ Web Search RAG reranking enabled")
                    else:
                        print("   ⚠️  Warning: Some tools not initialized")
                
                # Show tools available with detailed descriptions
                if mode == 'llm':
                    print("   Tools: None (Pure LLM)")
                elif mode == 'llm_rag':
                    print("   Tools: RAG Tools Only")
                    print("         - Dense Retrieval (Textbooks) - BGE-M3 embedding")
                    print("           Tool name: textbook_dense_retrieval")
                    print("         - Sparse Retrieval (Textbooks) - BM25 keyword matching")
                    print("           Tool name: textbook_sparse_retrieval")
                    print("         - Structured Query (Metadata) - SQL-based metadata search")
                    print("           Tool name: structured_query")
                elif mode == 'llm_web':
                    print("   Tools: Web Search Only")
                    print("         - Tavily Web Search (returns 10 snippets by default)")
                    print("         - Note: RAG reranking not available (dense retriever not loaded)")
                    print("         - Tool name: tavily_web_search")
                elif mode == 'medagent':
                    print("   Tools: All Tools (RAG + Web Search)")
                    print("         - Dense Retrieval (Textbooks) - BGE-M3 embedding")
                    print("           Tool name: textbook_dense_retrieval")
                    print("         - Sparse Retrieval (Textbooks) - BM25 keyword matching")
                    print("           Tool name: textbook_sparse_retrieval")
                    print("         - Structured Query (Metadata) - SQL-based metadata search")
                    print("           Tool name: structured_query")
                    print("         - Web Search (Tavily) - Returns 10 snippets with RAG reranking")
                    print("           Tool name: tavily_web_search")
                    print("           RAG reranking: Enabled (uses dense_retriever for similarity scoring)")
                elif mode == 'agentic':
                    print("   Tools: Agentic RAG - LLM decides when to use tools")
                    print("         All tools available, but LLM autonomously decides:")
                    print("         - Whether to use tools or answer directly")
                    print("         - Which tools to use (RAG, Web Search, or both)")
                    print("         - When tools are needed vs. when knowledge is sufficient")
                    print("")
                    print("         Available Tools:")
                    print("         - Dense Retrieval (Textbooks) - BGE-M3 embedding")
                    print("           Tool name: textbook_dense_retrieval")
                    print("         - Sparse Retrieval (Textbooks) - BM25 keyword matching")
                    print("           Tool name: textbook_sparse_retrieval")
                    print("         - Structured Query (Metadata) - SQL-based metadata search")
                    print("           Tool name: structured_query")
                    print("         - Web Search (Tavily) - Returns 10 snippets with RAG reranking")
                    print("           Tool name: tavily_web_search")
                    print("           RAG reranking: Enabled (uses dense_retriever for similarity scoring)")
                    print("           Returns: 10 snippets by default, reranked by combined score")
                    print("")
                    print("         Decision Framework:")
                    print("         - Direct answer: General medical facts, common conditions")
                    print("         - Use RAG: Specific cases, clinical scenarios, textbook knowledge")
                    print("         - Use Web Search: Latest guidelines, recent research, current protocols")
                    print("         - Use Both: When both historical and current information needed")
                
            except Exception as e:
                print(f"   ✗ Error initializing agent: {e}")
                import traceback
                traceback.print_exc()
                continue
            
            # Generate responses
            print(f"\nGenerating responses for {len(dataset_test_cases)} questions...")
            print("-" * 80)
            
            mode_results = []
            for i, test_case in enumerate(dataset_test_cases, 1):
                question = test_case.get('question', '')
                conversation_history = test_case.get('conversation_history', None)
                prompt_id = test_case.get('prompt_id', f'sample_{i}')
                
                print(f"\n[{i}/{len(dataset_test_cases)}] {mode_name} - ID: {prompt_id}")
                print(f"   Question: {question[:100]}..." if len(question) > 100 else f"   Question: {question}")
                if conversation_history and len(conversation_history) > 1:
                    print(f"   Multi-turn conversation: {len(conversation_history)} turns")
                
                # Retry logic for handling connection errors
                for attempt in range(max_retries):
                    try:
                        # Generate response using agent with conversation history if available
                        agent_response = agent.run(question, conversation_history=conversation_history)
                        
                        # Ensure response is a string
                        if not isinstance(agent_response, str):
                            agent_response = str(agent_response)
                        
                        # Create result entry
                        result = {
                            'prompt_id': prompt_id,
                            'question': question,
                            'response': agent_response,
                            'mode': mode,
                            'mode_name': mode_name,
                            'dataset': dataset_name,
                            'timestamp': datetime.now().isoformat(),
                            'model': agent_model,
                            'status': 'success'
                        }
                        
                        # Add metadata if available
                        if 'tags' in test_case:
                            result['tags'] = test_case['tags']
                        if 'expected_answer' in test_case:
                            result['expected_answer'] = test_case['expected_answer']
                        
                        # Add retry info if retried
                        if attempt > 0:
                            result['retry_attempts'] = attempt
                        
                        mode_results.append(result)
                        
                        response_preview = agent_response[:100] + "..." if len(agent_response) > 100 else agent_response
                        if attempt > 0:
                            print(f"   ✓ Success (after {attempt} retries) - Response: {response_preview}")
                        else:
                            print(f"   ✓ Success - Response: {response_preview}")
                        
                        success = True
                        break
                        
                    except Exception as e:
                        last_error = e
                        error_msg = str(e)
                        
                        # Check if it's a connection-related error
                        is_connection_error = any(keyword in error_msg.lower() for keyword in [
                            'connection', 'timeout', 'network', 'unreachable', 'refused'
                        ])
                        
                        if attempt < max_retries - 1:
                            # Exponential backoff for retries
                            delay = retry_delay * (2 ** attempt)
                            if is_connection_error:
                                print(f"   ⚠ Connection error (attempt {attempt + 1}/{max_retries}): {error_msg[:100]}...")
                            else:
                                print(f"   ⚠ Error (attempt {attempt + 1}/{max_retries}): {error_msg[:100]}...")
                            print(f"   ⏳ Retrying in {delay:.1f}s...")
                            time.sleep(delay)
                        else:
                            # Final attempt failed
                            print(f"   ✗ Error (final attempt): {error_msg[:100]}...")
                            result = {
                                'prompt_id': prompt_id,
                                'question': question,
                                'response': None,
                                'error': error_msg,
                                'mode': mode,
                                'mode_name': mode_name,
                                'dataset': dataset_name,
                                'timestamp': datetime.now().isoformat(),
                                'model': agent_model,
                                'status': 'error',
                                'retry_attempts': attempt + 1
                            }
                            mode_results.append(result)
                
                # Add small delay between requests to avoid rate limiting
                if i < len(dataset_test_cases):
                    time.sleep(0.5)
            
            # Save results for this mode in dataset-specific directory
            mode_output_file = dataset_output_path / f"results_{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            output_data = {
                'metadata': {
                    'input_file': input_source,
                    'dataset': dataset_name,
                    'num_samples': len(dataset_test_cases),
                    'mode': mode,
                    'mode_name': mode_name,
                    'total_processed': len(mode_results),
                    'successful': len([r for r in mode_results if r.get('status') == 'success']),
                    'failed': len([r for r in mode_results if r.get('status') == 'error']),
                    'generated_at': datetime.now().isoformat(),
                    'model': agent_model,
                    'load_embedding': load_embedding
                },
                'results': mode_results
            }
            
            # Clean data to ensure JSON serializability
            output_data = make_json_serializable(output_data)
            
            with open(mode_output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            print(f"\n   ✓ Results saved to: {mode_output_file}")
            dataset_results[mode] = mode_results
        
        # Create summary file for this dataset
        summary_file = dataset_output_path / f"experiment_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        summary = {
            'metadata': {
                'input_file': input_source,
                'dataset': dataset_name,
                'num_samples': len(dataset_test_cases),
                'model': agent_model,
                'load_embedding': load_embedding,
                'generated_at': datetime.now().isoformat()
            },
            'modes': {
                mode: {
                    'mode_name': mode_name,
                    'total': len(results),
                    'successful': len([r for r in results if r.get('status') == 'success']),
                    'failed': len([r for r in results if r.get('status') == 'error'])
                }
                for (mode, mode_name), results in zip(modes, dataset_results.values())
            }
        }
        
        # Clean data to ensure JSON serializability
        summary = make_json_serializable(summary)
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print("\n" + "="*80)
        print(f"EXPERIMENT SUMMARY - Dataset: {dataset_name}")
        print("="*80)
        print(f"Total samples processed: {len(dataset_test_cases)}")
        for mode, mode_name in modes:
            if mode in dataset_results:
                results = dataset_results[mode]
                successful = len([r for r in results if r.get('status') == 'success'])
                failed = len([r for r in results if r.get('status') == 'error'])
                print(f"\n{mode_name}:")
                print(f"  Successful: {successful}/{len(results)}")
                print(f"  Failed: {failed}/{len(results)}")
        print(f"\nSummary saved to: {summary_file}")
        print("="*80)
        
        # Store results for overall summary
        all_results[dataset_name] = dataset_results
    
    # Create overall summary across all datasets
    print("\n" + "="*80)
    print("OVERALL EXPERIMENT SUMMARY")
    print("="*80)
    print(f"Total datasets processed: {len(test_cases_by_dataset)}")
    print(f"Total samples across all datasets: {total_samples}")
    for dataset_name, dataset_results in all_results.items():
        print(f"\nDataset: {dataset_name}")
        for mode, mode_name in modes:
            if mode in dataset_results:
                results = dataset_results[mode]
                successful = len([r for r in results if r.get('status') == 'success'])
                failed = len([r for r in results if r.get('status') == 'error'])
                print(f"  {mode_name}: {successful}/{len(results)} successful, {failed} failed")
    print("="*80)
    
    return all_results


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run experiments for four agent modes')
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
        '--output-dir',
        type=str,
        default='experiment_results',
        help='Output directory for results (default: experiment_results)'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=10,
        help='Number of samples to process when using --input JSONL (default: 10)'
    )
    parser.add_argument(
        '--per-dataset',
        type=int,
        default=200,
        help='Number of samples per dataset when using --data-dir (default: 200)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Model to use for agent (default: from config)'
    )
    parser.add_argument(
        '--no-embedding',
        action='store_true',
        help='Do not load embedding model (lazy loading)'
    )
    parser.add_argument(
        '--max-retries',
        type=int,
        default=3,
        help='Maximum number of retries for failed requests (default: 3)'
    )
    parser.add_argument(
        '--retry-delay',
        type=float,
        default=2.0,
        help='Initial delay between retries in seconds (default: 2.0)'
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
    
    # Check environment
    api_key = os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY
    if not api_key:
        print("⚠️  Warning: OPENAI_API_KEY not set")
        print("   Please set it to use the agent")
        return
    if not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key
    
    # Run experiments
    try:
        run_experiment(
            input_jsonl=args.input,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            agent_model=args.model,
            load_embedding=not args.no_embedding,
            data_dir=args.data_dir if not args.input else None,
            num_samples_per_dataset=args.per_dataset,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

