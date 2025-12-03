# Raglab

RAG Lab is a small research framework to test and compare retrieval strategies.
Instead of building a RAG app, we create a controlled environment where chunkers, embedders, retrievers, and generators can be swapped and evaluated with real metrics.
The goal is to answer, with data, what actually works best for our documents and questions.

It's essentially a retrieval test bench: load a corpus, chunk it in different ways, embed locally, retrieve, score, and compare.
This helps us understand which configurations truly improve performance before we put anything into production.

## Installation

### Using Poetry (Recommended)

RAG Lab uses Poetry for dependency management. First, install Poetry if you haven't already:

```bash
# Install Poetry
curl -sSL https://install.python-poetry.org | python3 -

# Or with pip
pip install poetry
```

Then install the project dependencies:

```bash
# Install all dependencies
poetry install

# Or install without dev dependencies
poetry install --no-dev
```

### Using pip (Alternative)

If you prefer using pip directly:

```bash
pip install -r requirements.txt
```

### Verify Installation

Test that everything is installed correctly:

```bash
# With Poetry
poetry run python cli.py --help

# With pip
python cli.py --help
```

#### How

- The system loads a fixed corpus of documents and a small ground-truth QA set.
- Each document is passed through a selected chunker, producing a collection of chunks with known origins.
- The chunks are embedded using a chosen embedding model, and those vectors are indexed for retrieval.
- For every question in the ground-truth set, a query embedding is produced and used to retrieve the top-k chunks.
- Retrieval quality is measured by comparing the retrieved chunks against the gold document IDs or spans.
- If answer generation is enabled, the retrieved chunks are passed to a generator model, which produces an answer that is scored against the gold answer.
- The framework repeats this entire process for every configured combination of chunker, embedder, retriever, and generator.
- All metrics, configurations, and artifacts are stored so different strategies can be compared objectively.

## System Prompts

The framework uses a **system prompts library** located in [`system_prompts/`](system_prompts/) for QA pair generation. Each prompt is a markdown file that instructs the LLM how to generate question-answer pairs from document chunks.

### Available Prompts

| Prompt | Use Case |
|--------|----------|
| `generate_qa.md` | General factual content (default) |
| `generate_qa_code.md` | Programming docs, technical content |
| `generate_paper_experiment_qa.md` | Academic ML papers |

### Creating Custom Prompts

To create a custom prompt for your data type:

1. Create a new `.md` file in `system_prompts/`
2. Reference it in your `pipeline_config.yaml`:
   ```yaml
   generation:
     system_prompt: "your_prompt_name"
   ```

### ⚠️ Important: Output Format

The system expects the LLM to return a **specific JSON format** for QA generation:

```json
{
  "questions": [
    {
      "question": "What is X?",
      "answer": "exact substring from the chunk"
    }
  ]
}
```

**Current limitation:** This output format is defined **inside each system prompt**, not enforced by the system. This is error-prone because:

- Each prompt must include the exact same JSON structure instructions
- A typo in the prompt can break QA generation
- The `answer` field must be an exact substring from the chunk (verbatim copy)

When writing custom prompts, ensure you include the output format instructions. See existing prompts for reference.

## Supported Retrieval Methods

### Currently Implemented

**Vector Search** (via Qdrant)

- **Metrics supported:** `cosine`, `dot`, `l2`
- Best for: Dense embeddings from models like nomic-embed-text
- Strengths: Semantic similarity, captures meaning beyond exact words

### Not Yet Implemented

**BM25 (Keyword-based)**

- Traditional sparse retrieval using term frequency
- Best for: Exact keyword matches, domain-specific terminology
- Would complement vector search

**Hybrid (Vector + BM25)**

- Combines semantic and keyword-based retrieval
- Uses `alpha` parameter to weight between vector (1.0) and BM25 (0.0)
- Best overall approach for most RAG applications

> **Note:** The config schema includes BM25 and hybrid options, but they will raise `NotImplementedError` until implemented. Jaccard distance is not supported for dense embeddings (use cosine similarity instead).

## Evaluation Metrics

The framework automatically computes four key metrics to evaluate retrieval quality:

### Hit Rate (Recall@k)

**What it answers:** "How often does the retriever find the correct document?"

**Why use it:** It's the most fundamental measure of retrieval success. If the system can't find the relevant document at all, nothing else matters.

**How it's calculated:** For each question, check if the golden document appears anywhere in the top-k retrieved results. Count the hits and divide by total questions. A score of 0.85 means the system found the correct document 85% of the time.

### Mean Reciprocal Rank (MRR)

**What it answers:** "How high is the correct document ranked on average?"

**Why use it:** Finding the right document is important, but finding it quickly is better. MRR penalizes systems that bury relevant results at position 10 instead of position 1.

**How it's calculated:** For each question, if the golden document is found, record one divided by its rank position (rank 1 = 1.0, rank 2 = 0.5, rank 3 = 0.33, etc.). If not found, record zero. Average these values across all questions. Higher MRR means relevant documents appear earlier in results.

### Normalized Discounted Cumulative Gain (NDCG@k)

**What it answers:** "How well does the retriever rank relevant documents overall?"

**Why use it:** It considers the entire ranking quality, not just the first hit. Documents at higher positions contribute more to the score, but all positions matter. This is especially useful when multiple relevant chunks exist.

**How it's calculated:** Each relevant document gets a score based on its position, with higher positions getting more credit. The score is discounted logarithmically by position (rank 2 gets less credit than rank 1, rank 3 even less, etc.). This is normalized against the ideal ranking. A perfect score of 1.0 means the best document is at rank 1.

### Precision@k

**What it answers:** "What fraction of retrieved documents are actually relevant?"

**Why use it:** It measures how much noise is in the results. High precision means most retrieved documents are useful, not just random chunks.

**How it's calculated:** Count how many of the top-k retrieved documents are relevant, then divide by k. In our case with single golden documents, this is either 1/k if the golden document is found, or 0/k if not. Lower values mean more irrelevant results were retrieved.

## CLI

RAG Lab includes a command-line interface for running all operations.

### Commands

**Using Poetry (recommended):**

```bash
# Ingest corpus and generate golden QA pairs
poetry run python cli.py ingest --config pipeline_config.yaml

# Run validation experiments
poetry run python cli.py validate --config pipeline_config.yaml

# Launch the dashboard
poetry run python cli.py dashboard

# Launch dashboard with project hint
poetry run python cli.py dashboard --project _coffee_experiment
```

**Using pip:**

```bash
# Ingest corpus and generate golden QA pairs
python cli.py ingest --config pipeline_config.yaml

# Run validation experiments
python cli.py validate --config pipeline_config.yaml

# Launch the dashboard
python cli.py dashboard

# Launch dashboard with project hint
python cli.py dashboard --project _coffee_experiment
```

**Note:** With Poetry, you can also activate the virtual environment shell to avoid prefixing commands with `poetry run`:

```bash
poetry shell
python cli.py dashboard
```

### Help

```bash
# With Poetry
poetry run python cli.py --help
poetry run python cli.py ingest --help

# With pip
python cli.py --help
python cli.py ingest --help
```

## Dashboard

The dashboard provides a visual interface to analyze experiment results, compare configurations, and track pipeline execution.

### Running the Dashboard

**Using Poetry:**

```bash
# Via CLI (recommended)
poetry run python cli.py dashboard

# Or directly with streamlit
poetry run streamlit run dashboard/app.py
```

**Using pip:**

```bash
# Via CLI (recommended)
python cli.py dashboard

# Or directly with streamlit
streamlit run dashboard/app.py
```

### Features

- **Analysis Tab**: Compare metrics across configurations with heatmaps, rankings, and factor analysis charts
- **Experiments Table**: View all experiments with filtering, sorting, and CSV export
- **Pipeline Status**: Track running/completed/failed experiments with timing analysis
- **Metrics Guide**: Reference for all evaluation metrics and configuration parameters

### Loading Data

On launch, enter the path to your experiment folder (e.g., `_coffee_experiment` or `_programming_lang_experiment`). The dashboard expects:

- `experiments_registry.json` - Pipeline execution status and timing
- `evaluations.json` - Evaluation results and metrics

### Timing Analysis

When all experiments are finished, the Pipeline Status tab shows:

- Total runtime and average per experiment
- Duration breakdown by embedder model and chunker
- Individual experiment timing with status indicators

## Pre-Generated Test Data

If you want to test the framework without running the full pipeline, you can use pre-generated experiment data. This includes sample corpora, golden QA pairs, and evaluation results that are ready for analysis in the dashboard.

**Download the test datasets here:**  
[Pre-generated Test Data](https://saracus-my.sharepoint.com/:f:/g/personal/j_luna_xgeeks_com/IgDRFhVdHciZTI7iPn273jdzAV206GWdTslZRpKXHUnR2vc?e=Z5Yqj0)

Simply download the experiment folders and point the dashboard to them to explore results immediately.

## Experiment Insights

For detailed results and analysis from our experiments, see the [insights/README.md](insights/README.md).

**Key findings:**

- **Cosine similarity** consistently outperforms other distance metrics
- **Token chunker (128, overlap=32)** is the most reliable configuration
- **Embedder choice depends on data type:**
  - Dense factual content → Embedding Gemma (higher quality, slower)
  - Technical/keyword-heavy content → Nomic (similar results, 2x faster)

## Future Work

The following features are planned but not yet implemented:

### Retrieval Methods

**BM25 (Keyword-based) Retriever**

- Traditional sparse retrieval using term frequency and inverse document frequency
- Best for: Exact keyword matches, domain-specific terminology
- Would complement vector search for hybrid approaches
- **Status:** Not yet implemented (config schema supports it, but will raise `NotImplementedError`)

**Hybrid Retriever (Vector + BM25)**

- Combines semantic vector search with keyword-based BM25 retrieval
- Uses `alpha` parameter to weight between vector (1.0) and BM25 (0.0)
- Example configurations:
  - Balanced: `alpha: 0.5` (equal weighting)
  - Vector-heavy: `alpha: 0.7` (favors semantic similarity)
  - BM25-heavy: `alpha: 0.3` (favors keyword matching)
- Best overall approach for most RAG applications
- **Status:** Not yet implemented (config schema supports it, but will raise `NotImplementedError`)

### Embedder Providers

**OpenAI Embeddings**

- Support for OpenAI embedding models (e.g., `text-embedding-ada-002`, `text-embedding-3-small`, `text-embedding-3-large`)
- Cloud-based embeddings with high-quality semantic representations
- **Status:** Not yet implemented

**Additional Embedder Providers**

- Support for other embedding providers (e.g., Cohere, Hugging Face, etc.)
- **Status:** Not yet implemented

### LLM Providers

**OpenAI LLM Support**

- Integration with OpenAI's GPT models for answer generation
- Support for various models (GPT-3.5, GPT-4, GPT-4 Turbo, etc.)
- **Status:** Not yet implemented

**Additional LLM Providers**

- Support for other LLM providers (e.g., Anthropic Claude, Google Gemini, etc.)
- **Status:** Not yet implemented

### Answer Generation

**LLM-based Answer Generation**

- Generate answers from retrieved chunks using LLMs
- Support for both Ollama and OpenAI providers
- Context-aware answer generation with retrieved document chunks
- **Status:** Not yet implemented

### Answer Quality Metrics

**Generation Evaluation Metrics**

- Metrics to assess the quality of generated answers:
  - **BLEU Score**: N-gram overlap between generated and reference answers
  - **ROUGE Score**: Recall-oriented metrics for summarization quality
  - **Semantic Similarity**: Embedding-based similarity between generated and reference answers
  - **Faithfulness**: How well the answer is grounded in retrieved context
  - **Answer Relevance**: How directly the answer addresses the question
- **Status:** Not yet implemented

---

> **Note:** While the configuration schema includes options for these features, attempting to use them will raise `NotImplementedError` until they are implemented. Check the project's issue tracker or contribute to add these capabilities.
