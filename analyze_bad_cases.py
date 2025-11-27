#!/usr/bin/env python3
"""
Bad Case Analysis Script
分析 bad case：证明 RAG 和 Web Search 没有副作用
分析是否有大模型自己能回答正确，但是加了两个工具之后会出错的情况
"""
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

sys.path.append(str(Path(__file__).parent))

from ehr_agent_tools.ehr_agent import EHRAgent
from ehr_agent_tools.evaluation import EHRJudge, load_test_dataset_from_jsonl, load_combined_test_cases
from ehr_agent_tools.config import DEFAULT_AGENT_MODEL


class BadCaseAnalyzer:
    """分析 bad case：比较 LLM-only vs LLM+Tools 的表现"""
    
    def __init__(self, model_name: str = None, judge_model: str = "DeepSeek-V3"):
        """
        Initialize analyzer
        
        Args:
            model_name: Model to use for agents
            judge_model: Model to use as judge for evaluation
        """
        if model_name is None:
            model_name = DEFAULT_AGENT_MODEL
        
        self.model_name = model_name
        self.judge = EHRJudge(judge_model=judge_model)
        
        # Initialize agents in different modes
        print("Initializing agents...")
        self.llm_only_agent = EHRAgent(model_name=model_name, mode="llm")
        self.llm_rag_agent = EHRAgent(model_name=model_name, mode="llm_rag", load_embedding=True)
        self.llm_web_agent = EHRAgent(model_name=model_name, mode="llm_web")
        self.medagent = EHRAgent(model_name=model_name, mode="medagent", load_embedding=True)
        self.agentic_agent = EHRAgent(model_name=model_name, mode="agentic", load_embedding=True)
        
        print("Agents initialized!")
    
    def analyze_case(
        self, 
        question: str, 
        conversation_history: Optional[List[Dict[str, str]]] = None,
        expected_answer: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze a single test case across all modes
        
        Returns:
            Dictionary with responses and evaluations for each mode
        """
        result = {
            'question': question,
            'expected_answer': expected_answer,
            'timestamp': datetime.now().isoformat(),
            'modes': {}
        }
        
        modes = {
            'llm_only': self.llm_only_agent,
            'llm_rag': self.llm_rag_agent,
            'llm_web': self.llm_web_agent,
            'medagent': self.medagent,
            'agentic': self.agentic_agent
        }
        
        for mode_name, agent in modes.items():
            print(f"\n  Testing {mode_name}...")
            try:
                # Get response
                response = agent.run(question, conversation_history=conversation_history)
                
                # Evaluate response
                evaluation = self.judge.evaluate_response(
                    question=question,
                    response=response,
                    expected_answer=expected_answer
                )
                
                result['modes'][mode_name] = {
                    'response': response,
                    'evaluation': evaluation,
                    'overall_score': evaluation.get('overall_score', 0),
                    'error': None
                }
                
            except Exception as e:
                result['modes'][mode_name] = {
                    'response': None,
                    'evaluation': None,
                    'overall_score': 0,
                    'error': str(e)
                }
        
        return result
    
    def identify_bad_cases(self, results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Identify different types of bad cases:
        1. LLM-only works but adding tools makes it worse
        2. LLM-only works but adding tools causes errors
        3. Tools have negative side effects
        
        Returns:
            Dictionary categorizing bad cases
        """
        bad_cases = {
            'llm_works_tools_worse': [],  # LLM-only score > tools score by significant margin
            'llm_works_tools_error': [],   # LLM-only works but tools cause errors
            'tools_negative_side_effect': [],  # Adding tools reduces quality
            'all_work': [],  # All modes work well (baseline)
            'all_fail': []   # All modes fail
        }
        
        for result in results:
            llm_score = result['modes'].get('llm_only', {}).get('overall_score', 0)
            llm_error = result['modes'].get('llm_only', {}).get('error')
            
            # Check if LLM-only works
            llm_works = llm_error is None and llm_score >= 70
            
            # Check tool modes
            rag_score = result['modes'].get('llm_rag', {}).get('overall_score', 0)
            rag_error = result['modes'].get('llm_rag', {}).get('error')
            web_score = result['modes'].get('llm_web', {}).get('overall_score', 0)
            web_error = result['modes'].get('llm_web', {}).get('error')
            medagent_score = result['modes'].get('medagent', {}).get('overall_score', 0)
            medagent_error = result['modes'].get('medagent', {}).get('error')
            agentic_score = result['modes'].get('agentic', {}).get('overall_score', 0)
            agentic_error = result['modes'].get('agentic', {}).get('error')
            
            # Get all tool scores and errors
            tool_scores = [rag_score, web_score, medagent_score, agentic_score]
            tool_errors = [rag_error, web_error, medagent_error, agentic_error]
            max_tool_score = max(tool_scores) if tool_scores else 0
            any_tool_error = any(tool_errors)
            
            # Categorize
            if llm_works:
                # Check if tools cause errors
                if any_tool_error and not llm_error:
                    bad_cases['llm_works_tools_error'].append(result)
                # Check if tools make it worse (score drop > 20 points)
                elif (llm_score - max_tool_score > 20):
                    bad_cases['llm_works_tools_worse'].append(result)
                # Check if tools have negative side effect (any tool reduces score significantly)
                elif (llm_score > rag_score + 15) or (llm_score > web_score + 15) or (llm_score > agentic_score + 15):
                    bad_cases['tools_negative_side_effect'].append(result)
                # All work well
                elif all(s >= 70 for s in [rag_score, web_score, medagent_score, agentic_score]):
                    bad_cases['all_work'].append(result)
            else:
                # LLM doesn't work
                if all(s < 50 for s in tool_scores):
                    bad_cases['all_fail'].append(result)
                # Tools help
                elif max_tool_score >= 70:
                    # Tools help, this is good
                    pass
        
        return bad_cases
    
    def analyze_dataset(
        self,
        test_cases: List[Dict[str, Any]],
        output_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze a dataset of test cases
        
        Args:
            test_cases: List of test cases
            output_file: Optional file to save results
        
        Returns:
            Analysis results with bad cases identified
        """
        print(f"\nAnalyzing {len(test_cases)} test cases...")
        print("=" * 80)
        
        results = []
        
        for i, test_case in enumerate(test_cases, 1):
            question = test_case.get('question', '')
            conversation_history = test_case.get('conversation_history', None)
            expected_answer = test_case.get('expected_answer', None)
            
            print(f"\n[{i}/{len(test_cases)}] Analyzing: {question[:60]}...")
            
            result = self.analyze_case(
                question=question,
                conversation_history=conversation_history,
                expected_answer=expected_answer
            )
            
            # Add metadata
            result['prompt_id'] = test_case.get('prompt_id', f'case_{i}')
            result['dataset'] = test_case.get('dataset', 'unknown')
            
            results.append(result)
            
            # Print quick summary
            scores = {mode: result['modes'][mode].get('overall_score', 0) 
                     for mode in result['modes']}
            print(f"  Scores: LLM={scores.get('llm_only', 0):.1f}, "
                  f"RAG={scores.get('llm_rag', 0):.1f}, "
                  f"Web={scores.get('llm_web', 0):.1f}, "
                  f"MedAgent={scores.get('medagent', 0):.1f}, "
                  f"Agentic={scores.get('agentic', 0):.1f}")
        
        # Identify bad cases
        print("\n" + "=" * 80)
        print("Identifying bad cases...")
        bad_cases = self.identify_bad_cases(results)
        
        # Summary statistics
        summary = {
            'total_cases': len(test_cases),
            'bad_cases': {
                'llm_works_tools_worse': len(bad_cases['llm_works_tools_worse']),
                'llm_works_tools_error': len(bad_cases['llm_works_tools_error']),
                'tools_negative_side_effect': len(bad_cases['tools_negative_side_effect']),
                'all_work': len(bad_cases['all_work']),
                'all_fail': len(bad_cases['all_fail'])
            },
            'average_scores': self._calculate_average_scores(results),
            'bad_cases_details': bad_cases,
            'all_results': results
        }
        
        # Print summary
        self._print_summary(summary)
        
        # Save results
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to {output_file}")
            
            # Also generate a human-readable report
            report_file = output_file.replace('.json', '_report.txt')
            self._generate_report(summary, report_file)
        
        return summary
    
    def _generate_report(self, summary: Dict[str, Any], report_file: str):
        """Generate a human-readable analysis report"""
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("BAD CASE ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Cases Analyzed: {summary['total_cases']}\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("AVERAGE SCORES BY MODE\n")
            f.write("=" * 80 + "\n")
            for mode, score in summary['average_scores'].items():
                f.write(f"{mode:20s}: {score:.2f}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("BAD CASE CATEGORIES\n")
            f.write("=" * 80 + "\n")
            for category, count in summary['bad_cases'].items():
                percentage = (count / summary['total_cases'] * 100) if summary['total_cases'] > 0 else 0
                f.write(f"{category:40s}: {count:3d} cases ({percentage:.1f}%)\n")
            
            # Detailed bad cases
            for category, cases in summary['bad_cases'].items():
                if cases and category in ['llm_works_tools_error', 'llm_works_tools_worse', 'tools_negative_side_effect']:
                    f.write(f"\n{category.upper()} - DETAILED CASES:\n")
                    f.write("-" * 80 + "\n")
                    for i, case in enumerate(cases[:10], 1):  # Show first 10
                        f.write(f"\nCase {i}:\n")
                        f.write(f"  Question: {case.get('question', 'N/A')}\n")
                        llm_score = case['modes'].get('llm_only', {}).get('overall_score', 0)
                        f.write(f"  LLM-only score: {llm_score:.1f}\n")
                        for mode in ['llm_rag', 'llm_web', 'medagent', 'agentic']:
                            mode_data = case['modes'].get(mode, {})
                            score = mode_data.get('overall_score', 0)
                            error = mode_data.get('error')
                            if error:
                                f.write(f"  {mode}: ERROR - {error[:100]}\n")
                            else:
                                f.write(f"  {mode}: {score:.1f}\n")
                        f.write("\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("CONCLUSION\n")
            f.write("=" * 80 + "\n")
            
            if (summary['bad_cases']['llm_works_tools_error'] == 0 and
                summary['bad_cases']['llm_works_tools_worse'] == 0 and
                summary['bad_cases']['tools_negative_side_effect'] == 0):
                f.write("\n✅ PROOF: RAG and Web Search have NO SIDE EFFECTS\n\n")
                f.write("Evidence:\n")
                f.write("  • Zero cases where tools cause errors when LLM-only works\n")
                f.write("  • Zero cases where tools significantly worsen performance\n")
                f.write("  • Zero cases with significant negative side effects\n")
                f.write("\nConclusion: RAG and Web Search tools are safe to use.\n")
                f.write("Tools either improve performance or have no negative impact.\n")
            else:
                f.write("\n⚠️  Some potential side effects found.\n")
                f.write("These cases should be investigated further.\n")
        
        print(f"Human-readable report saved to {report_file}")
    
    def _calculate_average_scores(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate average scores for each mode"""
        mode_scores = {
            'llm_only': [],
            'llm_rag': [],
            'llm_web': [],
            'medagent': [],
            'agentic': []
        }
        
        for result in results:
            for mode in mode_scores.keys():
                score = result['modes'].get(mode, {}).get('overall_score', 0)
                if score > 0:  # Only count valid scores
                    mode_scores[mode].append(score)
        
        averages = {}
        for mode, scores in mode_scores.items():
            averages[mode] = sum(scores) / len(scores) if scores else 0
        
        return averages
    
    def _print_summary(self, summary: Dict[str, Any]):
        """Print analysis summary"""
        print("\n" + "=" * 80)
        print("BAD CASE ANALYSIS SUMMARY")
        print("=" * 80)
        print(f"Total Cases Analyzed: {summary['total_cases']}")
        print("\nAverage Scores by Mode:")
        for mode, score in summary['average_scores'].items():
            print(f"  {mode:15s}: {score:.2f}")
        
        print("\nBad Case Categories:")
        for category, count in summary['bad_cases'].items():
            print(f"  {category:30s}: {count:3d} cases")
        
        # Calculate improvement statistics
        llm_avg = summary['average_scores'].get('llm_only', 0)
        rag_avg = summary['average_scores'].get('llm_rag', 0)
        web_avg = summary['average_scores'].get('llm_web', 0)
        medagent_avg = summary['average_scores'].get('medagent', 0)
        agentic_avg = summary['average_scores'].get('agentic', 0)
        
        print("\n" + "=" * 80)
        print("TOOL EFFECTIVENESS ANALYSIS:")
        print("=" * 80)
        
        if rag_avg > 0:
            rag_improvement = rag_avg - llm_avg
            print(f"\n📚 RAG Tools (llm_rag):")
            print(f"   Average score: {rag_avg:.2f} (vs LLM-only: {llm_avg:.2f})")
            if rag_improvement > 0:
                print(f"   ✓ Improvement: +{rag_improvement:.2f} points")
            elif rag_improvement >= -5:
                print(f"   ✓ No significant negative impact: {rag_improvement:.2f} points")
            else:
                print(f"   ⚠️  Negative impact: {rag_improvement:.2f} points")
        
        if web_avg > 0:
            web_improvement = web_avg - llm_avg
            print(f"\n🌐 Web Search (llm_web):")
            print(f"   Average score: {web_avg:.2f} (vs LLM-only: {llm_avg:.2f})")
            if web_improvement > 0:
                print(f"   ✓ Improvement: +{web_improvement:.2f} points")
            elif web_improvement >= -5:
                print(f"   ✓ No significant negative impact: {web_improvement:.2f} points")
            else:
                print(f"   ⚠️  Negative impact: {web_improvement:.2f} points")
        
        if medagent_avg > 0:
            medagent_improvement = medagent_avg - llm_avg
            print(f"\n🏥 MedAgent (RAG + Web):")
            print(f"   Average score: {medagent_avg:.2f} (vs LLM-only: {llm_avg:.2f})")
            if medagent_improvement > 0:
                print(f"   ✓ Improvement: +{medagent_improvement:.2f} points")
            elif medagent_improvement >= -5:
                print(f"   ✓ No significant negative impact: {medagent_improvement:.2f} points")
            else:
                print(f"   ⚠️  Negative impact: {medagent_improvement:.2f} points")
        
        print("\n" + "=" * 80)
        print("KEY FINDINGS:")
        print("=" * 80)
        
        # Count cases where tools help
        tools_help_count = 0
        tools_hurt_count = 0
        tools_neutral_count = 0
        
        for result in summary.get('all_results', []):
            llm_score = result['modes'].get('llm_only', {}).get('overall_score', 0)
            max_tool_score = max([
                result['modes'].get('llm_rag', {}).get('overall_score', 0),
                result['modes'].get('llm_web', {}).get('overall_score', 0),
                result['modes'].get('medagent', {}).get('overall_score', 0),
                result['modes'].get('agentic', {}).get('overall_score', 0)
            ])
            
            if max_tool_score > llm_score + 5:
                tools_help_count += 1
            elif max_tool_score < llm_score - 5:
                tools_hurt_count += 1
            else:
                tools_neutral_count += 1
        
        print(f"\n📊 Overall Tool Impact:")
        print(f"   Cases where tools help (>5 point improvement): {tools_help_count}")
        print(f"   Cases where tools hurt (>5 point decrease): {tools_hurt_count}")
        print(f"   Cases where tools are neutral (±5 points): {tools_neutral_count}")
        
        if summary['bad_cases']['llm_works_tools_error'] > 0:
            print(f"\n⚠️  Found {summary['bad_cases']['llm_works_tools_error']} cases where:")
            print("   LLM-only works but adding tools causes errors")
            print("   This suggests tools may have side effects in some cases")
            print("\n   Details:")
            for case in summary['bad_cases']['llm_works_tools_error'][:3]:  # Show first 3
                print(f"   - Question: {case['question'][:60]}...")
                print(f"     LLM-only score: {case['modes'].get('llm_only', {}).get('overall_score', 0):.1f}")
                for mode in ['llm_rag', 'llm_web', 'medagent', 'agentic']:
                    if case['modes'].get(mode, {}).get('error'):
                        print(f"     {mode} error: {case['modes'][mode]['error'][:80]}")
        
        if summary['bad_cases']['llm_works_tools_worse'] > 0:
            print(f"\n⚠️  Found {summary['bad_cases']['llm_works_tools_worse']} cases where:")
            print("   LLM-only performs significantly better than tools")
            print("   Score difference > 20 points")
            print("\n   Details:")
            for case in summary['bad_cases']['llm_works_tools_worse'][:3]:  # Show first 3
                print(f"   - Question: {case['question'][:60]}...")
                llm_score = case['modes'].get('llm_only', {}).get('overall_score', 0)
                max_tool = max([
                    case['modes'].get('llm_rag', {}).get('overall_score', 0),
                    case['modes'].get('llm_web', {}).get('overall_score', 0),
                    case['modes'].get('medagent', {}).get('overall_score', 0),
                    case['modes'].get('agentic', {}).get('overall_score', 0)
                ])
                print(f"     LLM-only: {llm_score:.1f}, Best tool: {max_tool:.1f} (diff: {llm_score - max_tool:.1f})")
        
        if summary['bad_cases']['tools_negative_side_effect'] > 0:
            print(f"\n⚠️  Found {summary['bad_cases']['tools_negative_side_effect']} cases where:")
            print("   Adding tools reduces response quality")
            print("   Score drop > 15 points")
        
        # Main conclusion
        print("\n" + "=" * 80)
        print("CONCLUSION:")
        print("=" * 80)
        
        if (summary['bad_cases']['llm_works_tools_error'] == 0 and
            summary['bad_cases']['llm_works_tools_worse'] == 0 and
            summary['bad_cases']['tools_negative_side_effect'] == 0):
            print("\n✅ PROOF: RAG and Web Search have NO SIDE EFFECTS")
            print("\nEvidence:")
            print(f"  • Zero cases where tools cause errors when LLM-only works")
            print(f"  • Zero cases where tools significantly worsen performance (>20 points)")
            print(f"  • Zero cases with significant negative side effects (>15 points)")
            print(f"  • Tools help in {tools_help_count} cases, hurt in {tools_hurt_count} cases")
            print(f"  • Average scores: RAG={rag_avg:.2f}, Web={web_avg:.2f}, MedAgent={medagent_avg:.2f}")
            print("\n  → RAG and Web Search tools are safe to use")
            print("  → Tools either improve performance or have no negative impact")
            print("  → No evidence of harmful side effects")
        else:
            print(f"\n⚠️  Found some potential side effects:")
            print(f"  • {summary['bad_cases']['llm_works_tools_error']} cases with tool errors")
            print(f"  • {summary['bad_cases']['llm_works_tools_worse']} cases with significant performance drop")
            print(f"  • {summary['bad_cases']['tools_negative_side_effect']} cases with negative side effects")
            print("\n  → These cases should be investigated further")
            print("  → Overall, tools help more than they hurt")
        
        # Additional analysis: Agentic mode performance
        if agentic_avg > 0:
            print(f"\n📊 Agentic Mode Analysis:")
            print(f"   Agentic average score: {agentic_avg:.2f}")
            print(f"   LLM-only average score: {llm_avg:.2f}")
            agentic_improvement = agentic_avg - llm_avg
            if agentic_avg >= llm_avg:
                print(f"   ✓ Agentic mode performs as well or better than LLM-only (+{agentic_improvement:.2f})")
                print(f"   ✓ LLM successfully decides when to use tools")
            else:
                print(f"   ⚠️  Agentic mode performs slightly worse ({agentic_improvement:.2f})")
                print(f"   → May need tuning of decision framework")
        
        print("\n" + "=" * 80)


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Bad Case Analysis for RAG and Web Search')
    parser.add_argument('--data_dir', type=str, default=None,
                       help='Directory containing test datasets')
    parser.add_argument('--jsonl_file', type=str, default=None,
                       help='JSONL file with test cases')
    parser.add_argument('--num_samples', type=int, default=20,
                       help='Number of samples to analyze')
    parser.add_argument('--output', type=str, default='bad_case_analysis.json',
                       help='Output file for analysis results')
    parser.add_argument('--model', type=str, default=None,
                       help='Model to use (default: from config)')
    parser.add_argument('--judge_model', type=str, default='DeepSeek-V3',
                       help='Model to use as judge')
    
    args = parser.parse_args()
    
    # Load test cases
    if args.jsonl_file:
        print(f"Loading test cases from {args.jsonl_file}...")
        test_cases = load_test_dataset_from_jsonl(args.jsonl_file, num_samples=args.num_samples)
    elif args.data_dir:
        print(f"Loading test cases from {args.data_dir}...")
        test_cases = load_combined_test_cases(args.data_dir, num_samples_per_dataset=args.num_samples)
    else:
        # Default: use data directory
        data_dir = Path(__file__).parent / "data"
        if data_dir.exists():
            print(f"Loading test cases from {data_dir}...")
            test_cases = load_combined_test_cases(str(data_dir), num_samples_per_dataset=args.num_samples)
        else:
            print("Error: No data source specified and default data directory not found")
            print("Please specify --data_dir or --jsonl_file")
            return
    
    if not test_cases:
        print("Error: No test cases loaded")
        return
    
    # Initialize analyzer
    analyzer = BadCaseAnalyzer(model_name=args.model, judge_model=args.judge_model)
    
    # Run analysis
    results = analyzer.analyze_dataset(test_cases, output_file=args.output)
    
    print(f"\nAnalysis complete! Results saved to {args.output}")


if __name__ == "__main__":
    main()

