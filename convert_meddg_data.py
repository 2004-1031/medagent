"""
Convert MedDG dataset to JSONL format for EHR agent evaluation
"""
import sys
from pathlib import Path
import importlib.util

# Load meddg_loader module directly
spec = importlib.util.spec_from_file_location(
    "meddg_loader", 
    Path(__file__).parent / "ehr_agent_tools" / "meddg_loader.py"
)
meddg_loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meddg_loader)

MedDGLoader = meddg_loader.MedDGLoader


def main():
    """Convert MedDG datasets"""
    print("="*80)
    print("MedDG Dataset Converter")
    print("="*80)
    
    # Create loader
    loader = MedDGLoader()
    
    # Convert datasets
    datasets = [
        ('train.pk', 'meddg_train.jsonl'),
        ('dev.pk', 'meddg_dev.jsonl'),
        ('test.pk', 'meddg_test.jsonl'),
    ]
    
    for input_file, output_file in datasets:
        print(f"\nConverting {input_file} -> {output_file}...")
        try:
            loader.convert_to_jsonl(input_file, output_file, max_samples=None)
            print(f"[OK] Successfully converted {input_file}")
        except FileNotFoundError as e:
            print(f"[WARNING] {input_file} not found, skipping...")
        except Exception as e:
            print(f"[ERROR] Failed to convert {input_file}: {e}")
    
    print("\n" + "="*80)
    print("Conversion complete!")
    print("="*80)
    print("\nGenerated files:")
    script_dir = Path(__file__).parent
    for _, output_file in datasets:
        output_path = script_dir / output_file
        if output_path.exists():
            print(f"  - {output_file}")
    

if __name__ == "__main__":
    main()










