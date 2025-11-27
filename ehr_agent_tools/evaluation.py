"""
Evaluation Framework - LLM as Judge for EHR Agent
Implements evaluation with LLM as Judge as specified in goal.md
"""
import os
import sys
import json
import csv
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from openai import OpenAI

from ehr_agent_tools.ehr_agent import EHRAgent
from ehr_agent_tools.config import OPENAI_BASE_URL, OPENAI_API_KEY


class EHRJudge:
    """LLM-based judge for evaluating EHR agent responses"""
    
    def __init__(self, judge_model: str = "gpt-4"):
        """
        Initialize the judge
        
        Args:
            judge_model: Model to use as judge (default: gpt-4 for better evaluation quality)
        """
        self.client = OpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL
        )
        self.judge_model = judge_model
        
        # Evaluation prompt template
        self.evaluation_prompt = """You are an expert medical evaluator assessing the quality of responses from an EHR (Electronic Health Record) agent.

The agent is designed to answer medical questions by searching through:
1. A curated medical textbook knowledge base (dense semantic search and BM25 keyword search)
2. Web search for up-to-date medical information

Evaluate the following response based on these criteria:

1. **Relevance**: Does the response directly address the question?
2. **Accuracy**: Are the medical facts correct and reliable?
3. **Completeness**: Does the response provide sufficient information?
4. **Clarity**: Is the response clear and well-structured?
5. **Source Quality**: Are the sources (textbook sections, web results) appropriately used?

Question: {question}

Agent Response: {response}

Expected Answer (if available): {expected_answer}

Please provide:
1. A score from 0-100 for overall quality
2. Scores for each criterion (0-100):
   - Relevance: X
   - Accuracy: X
   - Completeness: X
   - Clarity: X
   - Source Quality: X
3. Brief justification for each score
4. Any concerns or improvements needed

Format your response as JSON with the following structure:
{{
    "overall_score": <number>,
    "relevance": <number>,
    "accuracy": <number>,
    "completeness": <number>,
    "clarity": <number>,
    "source_quality": <number>,
    "justification": {{
        "relevance": "<explanation>",
        "accuracy": "<explanation>",
        "completeness": "<explanation>",
        "clarity": "<explanation>",
        "source_quality": "<explanation>"
    }},
    "concerns": ["<concern1>", "<concern2>"],
    "improvements": ["<improvement1>", "<improvement2>"]
}}"""
    
    def evaluate_response(
        self, 
        question: str, 
        response: str, 
        expected_answer: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate an agent response
        
        Args:
            question: The question that was asked
            response: The agent's response
            expected_answer: Optional expected answer for comparison
        
        Returns:
            Dictionary with evaluation scores and feedback
        """
        prompt = self.evaluation_prompt.format(
            question=question,
            response=response,
            expected_answer=expected_answer or "Not provided"
        )
        
        try:
            completion = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {"role": "system", "content": "You are an expert medical evaluator. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # Lower temperature for more consistent evaluation
                response_format={"type": "json_object"}
            )
            
            result_text = completion.choices[0].message.content
            evaluation = json.loads(result_text)
            
            # Add metadata
            evaluation['question'] = question
            evaluation['timestamp'] = datetime.now().isoformat()
            evaluation['judge_model'] = self.judge_model
            
            return evaluation
            
        except Exception as e:
            return {
                'error': str(e),
                'question': question,
                'timestamp': datetime.now().isoformat()
            }


class EHREvaluator:
    """Evaluator for running evaluations on test datasets"""
    
    def __init__(self, agent: Optional[EHRAgent] = None, judge_model: str = "gpt-4"):
        """
        Initialize evaluator
        
        Args:
            agent: EHR Agent instance (will create one if not provided)
            judge_model: Model to use as judge
        """
        self.agent = agent or EHRAgent()
        self.judge = EHRJudge(judge_model=judge_model)
    
    def evaluate_dataset(
        self, 
        test_cases: List[Dict[str, Any]],
        output_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate agent on a test dataset
        
        Args:
            test_cases: List of test cases, each with 'question' and optionally 'expected_answer'
            output_file: Optional file to save results to
        
        Returns:
            Dictionary with evaluation statistics
        """
        results = []
        total_score = 0
        
        print(f"Evaluating {len(test_cases)} test cases...")
        
        for i, test_case in enumerate(test_cases, 1):
            question = test_case.get('question', '')
            conversation_history = test_case.get('conversation_history', None)
            expected_answer = test_case.get('expected_answer', None)
            
            print(f"\n[{i}/{len(test_cases)}] Processing: {question[:50]}...")
            if conversation_history and len(conversation_history) > 1:
                print(f"   Multi-turn conversation: {len(conversation_history)} turns")
            
            # Get agent response with conversation history if available
            try:
                agent_response = self.agent.run(question, conversation_history=conversation_history)
            except Exception as e:
                agent_response = f"Error: {str(e)}"
            
            # Evaluate response
            evaluation = self.judge.evaluate_response(
                question=question,
                response=agent_response,
                expected_answer=expected_answer
            )
            
            # Add agent response to evaluation
            evaluation['agent_response'] = agent_response
            
            results.append(evaluation)
            
            # Track overall score
            if 'overall_score' in evaluation and isinstance(evaluation['overall_score'], (int, float)):
                total_score += evaluation['overall_score']
            
            print(f"Score: {evaluation.get('overall_score', 'N/A')}")
        
        # Calculate statistics
        valid_scores = [
            r['overall_score'] for r in results 
            if 'overall_score' in r and isinstance(r['overall_score'], (int, float))
        ]
        
        statistics = {
            'total_cases': len(test_cases),
            'valid_evaluations': len(valid_scores),
            'average_score': sum(valid_scores) / len(valid_scores) if valid_scores else 0,
            'max_score': max(valid_scores) if valid_scores else 0,
            'min_score': min(valid_scores) if valid_scores else 0,
            'results': results
        }
        
        # Calculate average scores for each criterion
        if valid_scores:
            criteria_avg = {}
            for criterion in ['relevance', 'accuracy', 'completeness', 'clarity', 'source_quality']:
                criterion_scores = [
                    r[criterion] for r in results 
                    if criterion in r and isinstance(r[criterion], (int, float))
                ]
                if criterion_scores:
                    criteria_avg[criterion] = sum(criterion_scores) / len(criterion_scores)
            
            statistics['average_criteria_scores'] = criteria_avg
        
        # Save results if output file specified
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(statistics, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to {output_file}")
        
        return statistics
    
    def print_statistics(self, statistics: Dict[str, Any]):
        """Print evaluation statistics"""
        print("\n" + "="*60)
        print("EVALUATION STATISTICS")
        print("="*60)
        print(f"Total Cases: {statistics['total_cases']}")
        print(f"Valid Evaluations: {statistics['valid_evaluations']}")
        print(f"Average Overall Score: {statistics['average_score']:.2f}")
        print(f"Max Score: {statistics['max_score']:.2f}")
        print(f"Min Score: {statistics['min_score']:.2f}")
        
        if 'average_criteria_scores' in statistics:
            print("\nAverage Criteria Scores:")
            for criterion, score in statistics['average_criteria_scores'].items():
                print(f"  {criterion.capitalize()}: {score:.2f}")
        print("="*60)


def load_test_dataset(file_path: str) -> List[Dict[str, Any]]:
    """Load test dataset from JSON file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_test_dataset_from_jsonl(file_path: str, num_samples: int = 50, dataset_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Load test dataset from JSONL file and extract specified number of samples
    
    Supports two formats:
    1. Multi-turn conversations (like healthbench) with 'prompt' field
    2. Multiple-choice questions with 'question' and 'label' fields
    
    Args:
        file_path: Path to JSONL file
        num_samples: Number of samples to extract (default: 50)
        dataset_name: Optional dataset name to tag test cases
    
    Returns:
        List of test cases in format expected by evaluator
        Each test case includes:
        - 'question': Full conversation history (for multi-turn) or single question
        - 'conversation_history': List of messages in conversation format
        - 'prompt_id': Unique identifier
        - 'expected_answer': Expected answer if available
        - 'dataset': Optional dataset label when dataset_name is provided
    """
    test_cases = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            
            try:
                data = json.loads(line.strip())
                
                # Check if this is a multiple-choice question format (has 'question' and 'label' fields)
                if 'question' in data and 'label' in data:
                    # Handle multiple-choice question format
                    # The question field already contains the full question with answer choices
                    question = data.get('question', '')
                    label = data.get('label', '')
                    options = data.get('options', {})
                    
                    # Use label as expected answer, or get the full option text if available
                    if label and options and label in options:
                        expected_answer = f"{label}: {options[label]}"
                    elif label:
                        expected_answer = label
                    else:
                        expected_answer = None
                    
                    # Create conversation history with single user message
                    conversation_history = [{
                        'role': 'user',
                        'content': question
                    }]
                    
                    # Get prompt_id from 'id' field or use default
                    prompt_id = data.get('id', data.get('prompt_id', f'sample_{i}'))
                    
                    test_case = {
                        'question': question,
                        'conversation_history': conversation_history,
                        'prompt_id': prompt_id,
                    }
                    
                    if expected_answer:
                        test_case['expected_answer'] = expected_answer
                    
                    # Store additional metadata
                    if 'medical_task' in data:
                        test_case['medical_task'] = data['medical_task']
                    if 'body_system' in data:
                        test_case['body_system'] = data['body_system']
                    if 'question_type' in data:
                        test_case['question_type'] = data['question_type']
                    if 'example_tags' in data:
                        test_case['tags'] = data['example_tags']
                    
                    if dataset_name:
                        test_case['dataset'] = dataset_name
                    
                    test_cases.append(test_case)
                    
                elif 'question' in data:
                    # Handle simple question format (e.g., meddg_test.jsonl)
                    # Has 'question' field but no 'label' or 'prompt'
                    question = data.get('question', '')
                    expected_answer = data.get('expected_answer', None)
                    
                    # Create conversation history with single user message
                    conversation_history = [{
                        'role': 'user',
                        'content': question
                    }]
                    
                    # Get prompt_id
                    prompt_id = data.get('prompt_id', data.get('id', f'sample_{i}'))
                    
                    test_case = {
                        'question': question,
                        'conversation_history': conversation_history,
                        'prompt_id': prompt_id,
                    }
                    
                    if expected_answer:
                        test_case['expected_answer'] = expected_answer
                    
                    # Store additional metadata if available
                    if 'metadata' in data:
                        test_case['metadata'] = data['metadata']
                    if 'example_tags' in data:
                        test_case['tags'] = data['example_tags']
                    
                    if dataset_name:
                        test_case['dataset'] = dataset_name
                    
                    test_cases.append(test_case)
                    
                else:
                    # Handle multi-turn conversation format (original format)
                    # Extract prompt messages (conversation history)
                    prompt_messages = data.get('prompt', [])
                    
                    # Format conversation history for multi-turn conversations
                    conversation_history = []
                    question_parts = []
                    
                    if prompt_messages:
                        # Process all messages in the conversation
                        for msg in prompt_messages:
                            if isinstance(msg, dict):
                                role = msg.get('role', 'user')
                                content = msg.get('content', '')
                                if content:
                                    conversation_history.append({
                                        'role': role,
                                        'content': content
                                    })
                                    # Build question string with conversation context
                                    role_label = 'User' if role == 'user' else 'Assistant'
                                    question_parts.append(f"{role_label}: {content}")
                            elif isinstance(msg, str):
                                # If message is just a string, treat as user message
                                conversation_history.append({
                                    'role': 'user',
                                    'content': msg
                                })
                                question_parts.append(f"User: {msg}")
                        
                        # Join all messages into a formatted conversation string
                        if question_parts:
                            # For multi-turn: include full conversation history
                            if len(question_parts) > 1:
                                question = "\n\n".join(question_parts)
                            else:
                                # Single turn: just use the question
                                question = question_parts[0]
                        else:
                            question = ""
                    else:
                        question = ""
                        conversation_history = []
                    
                    # Extract expected answer from ideal_completions_data
                    ideal_data = data.get('ideal_completions_data', {})
                    expected_answer = None
                    
                    if ideal_data:
                        # Try to get ideal_completion first
                        if 'ideal_completion' in ideal_data:
                            expected_answer = ideal_data['ideal_completion']
                        # Otherwise, try to get from reference completions
                        elif 'ideal_completions_ref_completions' in ideal_data:
                            ref_completions = ideal_data['ideal_completions_ref_completions']
                            if ref_completions and len(ref_completions) > 0:
                                expected_answer = ref_completions[0]
                    
                    # Only add if we have a valid question
                    if question:
                        test_case = {
                            'question': question,
                            'conversation_history': conversation_history,
                            'prompt_id': data.get('prompt_id', f'sample_{i}'),
                        }
                        
                        if expected_answer:
                            test_case['expected_answer'] = expected_answer
                        
                        # Store additional metadata if needed
                        if 'example_tags' in data:
                            test_case['tags'] = data['example_tags']
                        
                        if dataset_name:
                            test_case['dataset'] = dataset_name
                        test_cases.append(test_case)
                    
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping line {i+1} due to JSON decode error: {e}")
                continue
            except Exception as e:
                print(f"Warning: Skipping line {i+1} due to error: {e}")
                continue
    
    print(f"Loaded {len(test_cases)} test cases from JSONL file")
    return test_cases


def load_test_dataset_from_csv(file_path: str, num_samples: int = 200, dataset_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Load test dataset from a CSV file (e.g., diagnosis arena dataset).

    Args:
        file_path: Path to CSV file
        num_samples: Number of samples to extract
        dataset_name: Optional dataset label to include in metadata

    Returns:
        List of test cases formatted for evaluation
    """
    test_cases = []

    with open(file_path, 'r', encoding='utf-8', newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for idx, row in enumerate(reader):
            if idx >= num_samples:
                break

            case_information = row.get('Case Information', '').strip()
            physical_exam = row.get('Physical Examination', '').strip()
            diagnostic_tests = row.get('Diagnostic Tests', '').strip()
            options = row.get('Options', '').strip()
            final_diagnosis = row.get('Final Diagnosis', '').strip()

            question_parts = [
                f"Case Information: {case_information}" if case_information else "",
                f"Physical Examination: {physical_exam}" if physical_exam else "",
                f"Diagnostic Tests: {diagnostic_tests}" if diagnostic_tests else "",
                f"Options: {options}" if options else "",
            ]
            question = "\n\n".join(part for part in question_parts if part)

            prompt_id = row.get('id', str(idx)).strip()
            test_case = {
                'prompt_id': f"diagnosis_arena_{prompt_id}",
                'question': question,
                'conversation_history': []
            }

            if final_diagnosis:
                test_case['expected_answer'] = final_diagnosis

            if dataset_name:
                test_case['dataset'] = dataset_name

            test_cases.append(test_case)

    print(f"Loaded {len(test_cases)} test cases from CSV file: {file_path}")
    return test_cases


def load_combined_test_cases(
    data_dir: str,
    num_samples_per_dataset: int = 200
) -> List[Dict[str, Any]]:
    """
    Load and combine multiple datasets from the data directory.

    Args:
        data_dir: Directory containing dataset files
        num_samples_per_dataset: Number of samples to extract from each dataset

    Returns:
        Combined list of test cases
    """
    data_path = Path(data_dir)
    combined_cases: List[Dict[str, Any]] = []

    datasets = [
        (data_path / "test.jsonl", "jsonl", "test_jsonl"),
        (data_path / "meddg_test.jsonl", "jsonl", "meddg_jsonl"),
        (data_path / "diagnosis_arena_test.csv", "csv", "diagnosis_arena"),
    ]

    for dataset_path, dataset_type, dataset_name in datasets:
        if not dataset_path.exists():
            print(f"Warning: Dataset not found at {dataset_path}")
            continue

        if dataset_type == "jsonl":
            cases = load_test_dataset_from_jsonl(
                str(dataset_path),
                num_samples=num_samples_per_dataset,
                dataset_name=dataset_name
            )
        elif dataset_type == "csv":
            cases = load_test_dataset_from_csv(
                str(dataset_path),
                num_samples=num_samples_per_dataset,
                dataset_name=dataset_name
            )
        else:
            cases = []

        combined_cases.extend(cases)

    print(f"Combined {len(combined_cases)} test cases from {len(datasets)} datasets in {data_path}")
    return combined_cases


if __name__ == "__main__":
    # Example evaluation
    import sys
    from pathlib import Path
    
    evaluator = EHREvaluator()
    
    data_dir = Path(__file__).parent.parent / "data"
    
    if data_dir.exists():
        print(f"Loading samples from datasets under {data_dir}")
        test_cases = load_combined_test_cases(str(data_dir), num_samples_per_dataset=5)
    else:
        print(f"Data directory not found at {data_dir}, using sample test cases")
        # Sample test cases as fallback
        test_cases = [
            {
                "question": "Find cases of patients with chest pain and shortness of breath",
                "expected_answer": "Should return relevant textbook sections with similar symptoms"
            },
            {
                "question": "What are the latest treatment guidelines for diabetes?",
                "expected_answer": "Should use web search to find current treatment protocols"
            }
        ]
    
    results = evaluator.evaluate_dataset(test_cases, output_file="evaluation_results.json")
    evaluator.print_statistics(results)

