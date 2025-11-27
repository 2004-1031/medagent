"""
MedDG Dataset Loader
Loads medical dialogue data from MedDG pickle files and converts to various formats
"""
import pickle
import json
from pathlib import Path
from typing import List, Dict, Any, Optional


class MedDGLoader:
    """Loader for MedDG medical dialogue dataset"""
    
    def __init__(self, data_dir: str = None):
        """
        Initialize MedDG loader
        
        Args:
            data_dir: Directory containing MedDG dataset
                     Defaults to data/meddg/MedDG-20251102T070440Z-1-001/MedDG/
        """
        if data_dir is None:
            # Path from meddg_loader.py (end/ehr_agent_tools/) to project root
            # meddg_loader.py -> end/ehr_agent_tools/ -> end/ -> EHRagent/ (project root)
            file_path = Path(__file__).resolve()
            project_root = file_path.parent.parent.parent
            self.data_dir = project_root / "data" / "meddg" / "MedDG-20251102T070440Z-1-001" / "MedDG"
        else:
            self.data_dir = Path(data_dir).resolve()
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"MedDG data directory not found: {self.data_dir}")
    
    def load_pickle(self, filename: str) -> List[List[Dict[str, Any]]]:
        """
        Load a pickle file containing dialogue data
        
        Args:
            filename: Name of pickle file (e.g., 'train.pk', 'dev.pk', 'test.pk')
        
        Returns:
            List of dialogues, where each dialogue is a list of message dictionaries
        """
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"MedDG pickle file not found: {file_path}")
        
        print(f"Loading MedDG data from: {file_path}")
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        if not isinstance(data, list):
            raise ValueError(f"Expected list of dialogues, got {type(data)}")
        
        print(f"Loaded {len(data)} dialogues")
        return data
    
    def load_text_file(self, filename: str) -> str:
        """
        Load a text file containing dialogue data
        
        Args:
            filename: Name of text file (e.g., 'train.txt', 'dev.txt', 'test.txt')
                     Should be in read/ subdirectory
        
        Returns:
            Content of the text file
        """
        file_path = self.data_dir / "read" / filename
        if not file_path.exists():
            raise FileNotFoundError(f"MedDG text file not found: {file_path}")
        
        print(f"Loading MedDG text from: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return content
    
    def dialogue_to_question_answer(self, dialogue: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Convert a single dialogue to a question-answer format
        
        Args:
            dialogue: List of messages in the dialogue
        
        Returns:
            Dictionary with 'question' (patient history) and 'answer' (doctor responses) or None
        """
        if not dialogue:
            return None
        
        # Filter patient and doctor messages
        patient_msgs = [msg for msg in dialogue if msg.get('id') == 'Patients']
        doctor_msgs = [msg for msg in dialogue if msg.get('id') == 'Doctor']
        
        if not patient_msgs or not doctor_msgs:
            return None
        
        # Build question from patient messages (including initial complaint)
        patient_history = [msg.get('Sentence', '') for msg in patient_msgs if msg.get('Sentence')]
        
        # Build answer from doctor messages
        doctor_responses = [msg.get('Sentence', '') for msg in doctor_msgs if msg.get('Sentence')]
        
        # Get first patient message as the main question
        initial_question = patient_msgs[0].get('Sentence', '') if patient_msgs else ''
        
        # Get combined doctor responses as the answer
        combined_answer = '\n'.join(doctor_responses)
        
        # Extract metadata
        symptoms = []
        medicines = []
        examinations = []
        diseases = []
        
        for msg in dialogue:
            symptoms.extend(msg.get('Symptom', []))
            medicines.extend(msg.get('Medicine', []))
            examinations.extend(msg.get('Examination', []))
            diseases.extend(msg.get('Disease', []))
        
        # Remove duplicates while preserving order
        symptoms = list(dict.fromkeys(symptoms))
        medicines = list(dict.fromkeys(medicines))
        examinations = list(dict.fromkeys(examinations))
        diseases = list(dict.fromkeys(diseases))
        
        return {
            'question': initial_question,
            'patient_history': patient_history,
            'answer': combined_answer,
            'doctor_responses': doctor_responses,
            'metadata': {
                'num_patient_messages': len(patient_msgs),
                'num_doctor_messages': len(doctor_msgs),
                'symptoms': symptoms,
                'medicines': medicines,
                'examinations': examinations,
                'diseases': diseases
            }
        }
    
    def convert_to_jsonl(self, input_file: str, output_file: str, max_samples: Optional[int] = None):
        """
        Convert pickle dialogue data to JSONL format
        
        Args:
            input_file: Input pickle file (e.g., 'train.pk')
            output_file: Output JSONL file path
            max_samples: Maximum number of samples to convert (None for all)
        """
        # Load dialogues
        dialogues = self.load_pickle(input_file)
        
        # Limit samples if requested
        if max_samples:
            dialogues = dialogues[:max_samples]
        
        # Convert to JSONL format
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Converting {len(dialogues)} dialogues to JSONL format...")
        with open(output_path, 'w', encoding='utf-8') as f:
            for idx, dialogue in enumerate(dialogues):
                qa_data = self.dialogue_to_question_answer(dialogue)
                if qa_data:
                    # Format for EHR agent evaluation
                    jsonl_entry = {
                        'prompt_id': f'{Path(input_file).stem}_{idx}',
                        'question': qa_data['question'],
                        'expected_answer': qa_data['answer'],
                        'metadata': qa_data['metadata']
                    }
                    f.write(json.dumps(jsonl_entry, ensure_ascii=False) + '\n')
        
        print(f"[OK] Saved {len(dialogues)} dialogues to: {output_path}")
        return output_path
    
    def convert_to_prompt_format(self, input_file: str, output_file: str, max_samples: Optional[int] = None):
        """
        Convert pickle dialogue data to prompt format suitable for agent
        
        Args:
            input_file: Input pickle file (e.g., 'train.pk')
            output_file: Output JSON file path
            max_samples: Maximum number of samples to convert (None for all)
        """
        # Load dialogues
        dialogues = self.load_pickle(input_file)
        
        # Limit samples if requested
        if max_samples:
            dialogues = dialogues[:max_samples]
        
        # Convert to prompt format
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Converting {len(dialogues)} dialogues to prompt format...")
        results = []
        
        for idx, dialogue in enumerate(dialogues):
            qa_data = self.dialogue_to_question_answer(dialogue)
            if qa_data:
                # Format as agent prompt
                prompt_entry = {
                    'prompt_id': f'{Path(input_file).stem}_{idx}',
                    'prompt': [
                        {
                            'role': 'user',
                            'content': qa_data['question']
                        }
                    ],
                    'ideal_completions_data': {
                        'ideal_completion': qa_data['answer']
                    },
                    'example_tags': [],
                    'metadata': qa_data['metadata']
                }
                results.append(prompt_entry)
        
        # Save as JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"[OK] Saved {len(results)} prompts to: {output_path}")
        return output_path


def main():
    """Demo/test function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert MedDG dataset to various formats')
    parser.add_argument('--input', type=str, default='train.pk', help='Input pickle file')
    parser.add_argument('--output', type=str, default='meddg_train.jsonl', help='Output file')
    parser.add_argument('--format', type=str, choices=['jsonl', 'prompt'], default='jsonl', help='Output format')
    parser.add_argument('--max-samples', type=int, default=None, help='Maximum number of samples')
    
    args = parser.parse_args()
    
    # Create loader
    loader = MedDGLoader()
    
    # Convert based on format
    if args.format == 'jsonl':
        loader.convert_to_jsonl(args.input, args.output, max_samples=args.max_samples)
    elif args.format == 'prompt':
        loader.convert_to_prompt_format(args.input, args.output, max_samples=args.max_samples)
    
    print("\n[OK] Conversion complete!")


if __name__ == "__main__":
    main()

