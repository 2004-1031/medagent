"""
Quick Start Script - Get results in 3 steps
"""
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

print("="*80)
print("EHR Agent - Quick Start")
print("="*80)

# Step 1: Check environment
print("\n[Step 1/3] Checking environment...")
if not os.getenv("OPENAI_API_KEY"):
    print("❌ ERROR: OPENAI_API_KEY not set!")
    print("\nPlease set your API key:")
    print("  PowerShell: $env:OPENAI_API_KEY='your-key'")
    print("  Or create a .env file in the end/ directory")
    sys.exit(1)
else:
    print("✓ OPENAI_API_KEY found")

# Step 2: Ask if user wants to load embedding model
print("\n[Step 2/3] Configuration...")
print("\n⚠️  Embedding model loading:")
print("   - If you load it now, it may take time (~1.5GB, ~30 seconds to load)")
print("   - If you skip, it will be loaded lazily when needed (first RAG query)")
load_embedding_choice = input("Load embedding model now? (yes/no, default: no): ").strip().lower()
load_embedding = load_embedding_choice in ['yes', 'y']

# Check if indices exist (only if we need RAG)
print("\nChecking indices...")
if load_embedding:
    from ehr_agent_tools.dense_retrieval_tool import DenseRetrievalTool
    from ehr_agent_tools.sparse_retrieval_tool import SparseRetrievalTool
    
    dense_tool = DenseRetrievalTool()
    sparse_tool = SparseRetrievalTool()
    
    # Initialize to check indices
    dense_tool.setup()
    sparse_tool.setup()
    
    # Initialize vector DB for dense tool if needed
    if dense_tool.retriever.collection is None:
        dense_tool.retriever._init_vector_db()
    
    # Check if indices exist by counting documents
    indices_exist = (dense_tool.retriever.collection is not None and 
                     dense_tool.retriever.collection.count() > 0 and 
                     len(sparse_tool.retriever.documents) > 0)
    
    if not indices_exist:
        print("⚠️  WARNING: Indices not built")
        print("\nBuilding indices now...")
        
        # Check if model is cached
        from ehr_agent_tools.config import EMBEDDING_MODEL, setup_huggingface_mirror
        
        # Setup Hugging Face mirror before checking/downloading
        setup_huggingface_mirror()
        
        print(f"Checking model cache for {EMBEDDING_MODEL}...")
        try:
            from huggingface_hub import snapshot_download
            # Try to get model cache info
            cache_path = snapshot_download(EMBEDDING_MODEL, cache_dir=None, local_files_only=True)
            print(f"✓ Model found in cache. No download needed.")
            model_cached = True
        except (ImportError, FileNotFoundError, OSError):
            # If model not in cache or huggingface_hub not available, that's OK
            # SentenceTransformer will handle it automatically
            print(f"⚠️  Model not in cache or checking unavailable.")
            print(f"   Will download ~1.5GB model on first run (if needed).")
            print("   Note: Models are automatically cached - won't download again next time!")
            model_cached = False
        
        print("This may take 10-30 minutes (mostly for embedding generation)")
        
        response = input("Continue? (yes/no): ").strip().lower()
        if response not in ['yes', 'y']:
            print("Exiting. Please build indices first:")
            print("  python -c \"from ehr_agent_tools.ehr_agent import EHRAgent; agent = EHRAgent(); agent.build_indices(sample_size=500)\"")
            sys.exit(1)
        
        from ehr_agent_tools.ehr_agent import EHRAgent
        from ehr_agent_tools.config import DEFAULT_AGENT_MODEL
        agent = EHRAgent(model_name=DEFAULT_AGENT_MODEL)
        agent.build_indices(sample_size=500, rebuild=False)
        print("✓ Indices built successfully")
    else:
        print("✓ Indices found")
else:
    print("⚠️  Embedding model loading skipped - will be loaded lazily when needed")

# Step 3: Choose experiment mode
print("\n[Step 3/3] Choose experiment mode...")
print("\nAvailable modes:")
print("1. Single mode (original) - Run MedAgent on samples")
print("2. Four experiments - Run all four modes: LLM, LLM+RAG, LLM+Web, MedAgent")
experiment_choice = input("Choose mode (1 or 2, default: 2): ").strip()
run_four_experiments = experiment_choice != '1'

# Check data directory and datasets
script_dir = Path(__file__).parent
data_dir = script_dir / "data"
datasets = {
    "test.jsonl": data_dir / "test.jsonl",
    "meddg_test.jsonl": data_dir / "meddg_test.jsonl",
    "diagnosis_arena_test.csv": data_dir / "diagnosis_arena_test.csv"
}

missing = [name for name, path in datasets.items() if not path.exists()]
if missing:
    print(f"❌ ERROR: Missing dataset files in {data_dir}: {', '.join(missing)}")
    print(f"   Current working directory: {os.getcwd()}")
    print(f"   Script directory: {script_dir}")
    print("   Please ensure all required datasets are available.")
    sys.exit(1)

# Display dataset summary
print(f"\nDatasets found in {data_dir}:")
for name, path in datasets.items():
    print(f"  - {name}: {path}")

# Ask user for number of samples per dataset
num_samples_input = input("How many samples per dataset to process? (default: 200): ").strip()
num_samples_per_dataset = int(num_samples_input) if num_samples_input.isdigit() else 200

# Generate results
try:
    from ehr_agent_tools.config import DEFAULT_AGENT_MODEL
    
    if run_four_experiments:
        # Run four experiments
        print("\n" + "="*80)
        print("Running Four Experiments")
        print("="*80)
        from run_experiments import run_experiment
        
        results = run_experiment(
            input_jsonl=None,
            output_dir=str(script_dir / "experiment_results"),
            num_samples=num_samples_per_dataset,
            agent_model=DEFAULT_AGENT_MODEL,
            load_embedding=load_embedding,
            data_dir=str(data_dir),
            num_samples_per_dataset=num_samples_per_dataset
        )
        
        print("\n" + "="*80)
        print("SUCCESS! All experiments completed")
        print("="*80)
        print("\nNext steps:")
        print("1. Review the generated JSON files in experiment_results/")
        print("2. Compare results across different modes")
        print("3. Run evaluation: python -m ehr_agent_tools.evaluation")
    else:
        # Original single mode
        from generate_results import generate_results
        
        results = generate_results(
            input_jsonl=None,
            output_file=str(script_dir / f"results_combined_{num_samples_per_dataset}per_dataset.json"),
            num_samples=num_samples_per_dataset,
            agent_model=DEFAULT_AGENT_MODEL,
            data_dir=str(data_dir),
            num_samples_per_dataset=num_samples_per_dataset
        )
        
        print("\n" + "="*80)
        print("SUCCESS! Results generated")
        print("="*80)
        print("\nNext steps:")
        print("1. Review the generated JSON file")
        print("2. Run evaluation: python -m ehr_agent_tools.evaluation")
        print("3. Analyze the results")
    
except KeyboardInterrupt:
    print("\n\n⚠️  Interrupted by user")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()

