# EHR Agent Tools

Agent for Electronic Health Records (EHR) implemented in smolagents framework.

## Overview

This project implements an intelligent agent for querying Electronic Health Records using four retrieval methods:

1. **Dense Retrieval**: Semantic search using bge-m3 embeddings with ChromaDB
   - Embedding model: BAAI/bge-m3
   - Chunk size: 512
   - Overlap: 10

2. **Sparse Retrieval**: Keyword-based search using BM25 algorithm
   - Fast keyword matching
   - Complementary to dense retrieval

3. **Structured Query**: SQL-based querying of structured MIMIC data
   - Query diagnoses, demographics, lab results, medications
   - Exact data retrieval from CSV tables
   - SQLite backend for fast queries

4. **Web Search**: Real-time web search using Tavily API
   - Latest medical information
   - Treatment guidelines
   - Research papers

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set environment variables:

**Option 1: Using .env file (Recommended)**

Create a `.env` file in the `end/` directory:
```
OPENAI_API_KEY=your-openai-api-key
OPENAI_BASE_URL=https://api2.aigcbest.top/v1  # Optional, defaults to proxy API
TAVILY_API_KEY=your-tavily-api-key
```

**Option 2: Set as environment variables**

On Linux/Mac:
```bash
export OPENAI_API_KEY="your-openai-api-key"
export OPENAI_BASE_URL="https://api2.aigcbest.top/v1"  # Optional
export TAVILY_API_KEY="your-tavily-api-key"
```

On Windows PowerShell:
```powershell
$env:OPENAI_API_KEY="your-openai-api-key"
$env:OPENAI_BASE_URL="https://api2.aigcbest.top/v1"  # Optional
$env:TAVILY_API_KEY="your-tavily-api-key"
```

On Windows CMD:
```cmd
set OPENAI_API_KEY=your-openai-api-key
set OPENAI_BASE_URL=https://api2.aigcbest.top/v1  # Optional
set TAVILY_API_KEY=your-tavily-api-key
```

## Quick Start

### 1. Build Indices

First, build the vector indices for MIMIC dataset:

```python
from ehr_agent_tools.ehr_agent import EHRAgent

agent = EHRAgent(model_name="gpt-4o")
agent.build_indices(sample_size=10000, rebuild=False)
```

### 2. Run Queries

```python
# Query the agent
query = "Find cases of patients with chest pain and shortness of breath"
response = agent.run(query)
print(response)
```

### 3. Run Demo

```bash
python ehr_agent_tools/demo.py
```

## Evaluation

Use LLM as Judge for evaluation:

```python
from ehr_agent_tools.evaluation import EHREvaluator, load_test_dataset

# Load test dataset
test_cases = load_test_dataset("ehr_agent_tools/test_dataset.json")

# Run evaluation
evaluator = EHREvaluator()
results = evaluator.evaluate_dataset(test_cases, output_file="evaluation_results.json")
evaluator.print_statistics(results)
```

## Project Structure

```
ehr_agent_tools/
├── __init__.py              # Package initialization
├── config.py                # Configuration
├── dense_retrieval_tool.py  # Dense retrieval with bge-m3
├── sparse_retrieval_tool.py # BM25 sparse retrieval
├── structured_query_tool.py # Structured SQL queries for MIMIC data
├── tavily_web_search_tool.py # Tavily web search
├── ehr_agent.py             # Main agent class
├── evaluation.py            # LLM as Judge evaluation
├── demo.py                  # Demo script
├── test_dataset.json        # Test cases
└── requirements.txt         # Dependencies
```

## Features

- **Semantic Search**: Find similar cases even without exact keyword matches
- **Keyword Search**: Fast exact term matching with BM25
- **Structured Query**: Query structured data with SQL (demographics, diagnoses, labs, medications)
- **Web Search**: Access to latest medical knowledge
- **Evaluation Framework**: LLM-based quality assessment
- **Easy Integration**: Built on smolagents framework

## Configuration

Edit `config.py` to customize:
- MIMIC dataset path
- Vector database path
- Chunk size and overlap
- Default number of results

## Notes

- MIMIC dataset must be located at `data/mimic-iii/mimic-iii-clinical-database-1.4/`
- Vector indices are built once and cached
- Structured query database is automatically created from CSV files on first use
- First run will download bge-m3 model (large file)
- Tavily API requires internet connection

## License

See project root for license information.

