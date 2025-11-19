# RAG Testing Framework

---

## 1. Data Pipeline

This stage ingests raw documents, converts them into text, chunks them, and generates the golden QA dataset used for downstream evaluation.

In the data pipeline, documents are first converted into text and then split into smaller chunks. We generate questions and answers from these chunks rather than from the full document because large contexts easily lead to “context contamination” the model can accidentally mix information from different sections and produce questions that are vague, multi-sourced, or tied to details spread across many pages. Working at the chunk level forces each QA pair to focus on a single, coherent piece of information, keeping the questions precise and easier to evaluate later.

Even though QA generation happens on chunks, each chunk still knows its exact position inside the original document. When the model gives an answer span relative to the chunk, we convert that into a document-level span. This creates a global coordinate system for all answers, independent of how we originally chunked the text. The benefit is that later, when we experiment with different chunking strategies, retrievers, and embedding models, we always compare retrieval against the same underlying truth—specific character ranges in the source document—rather than against the chunk boundaries used during QA creation.

**Flow:**

1. **Corpus Creation**
    * Ingest PDFs, HTML, Markdown, etc.
    * Clean and normalize text.
    * Produce documents in the format:

            Doc { docId, text }

2. **Chunking Layer**
    * Apply a chunking strategy (e.g., paragraph, fixed window).
    * For each chunk, store metadata:

            Chunk { chunkId, docId, startChar, endChar, text }

3. **Raw Chunk Dataset**
    * Save all chunks and metadata (JSONL).

4. **QA Generation**
    * A human or LLM reads `chunk.text`.
    * Produces:

            question
            answer
            answerRelativeStart
            answerRelativeEnd

5. **Map Answer to Document Coordinates**
    * Convert chunk-relative span to document-relative span:

            span_start_doc = chunk.startChar + answerRelativeStart
            span_end_doc   = chunk.startChar + answerRelativeEnd

6. **Golden QA Output**
    * Save final QA items:

            { qa_id, question, answer, chunk_id, chunk_span_start, chunk_span_end, doc_id, doc_span_start, doc_span_end }

**Diagram:**
![Data Pipeline Diagram](documentation/datapipeline.png)

---

## 2. Testing Environment

This stage executes systematic evaluations across multiple chunkers and retrievers on the same golden QA dataset.

**Flow:**

1. **Load Config (YAML)**
    * Dataset paths
    * List of chunkers
    * Embedder model
    * List of retrievers
    * Evaluation settings

2. **Parse Config**
    * Extract parameters into the framework.

3. **Setup Test**
    * Load corpus and golden QA.
    * Apply one chunker from the config.
    * Embed the resulting chunks (saved on disk).
    * For each retriever, build a vector index (FAISS or similar).

4. **Start Test (Per Question)**
    * Embed the question.
    * Query the index.
    * Retrieve top-k chunks.

5. **Validation (RAG Only)**
    * Check overlap with golden document span.
    * Retrieve top-k and see if any overlap with the gold span.
    * First relevant rank test (for MRR).
    * Coverage test (check how much of the gold span appears in retrieved chunks).

6. **Validation (LLM Only — Optional)**
    * Compare generated answer to gold answer.
    * Metrics: Exact Match (EM), F1.

If generation is enabled, the framework evaluates whether the final LLM-produced answer matches the golden answer. The comparison is performed using simple, well-known QA metrics that work on text spans.

**Checks performed:**

* **Exact Match (EM)**
    * After normalizing both answers (lowercase, strip punctuation, remove extra whitespace), EM = 1 if the predictions match exactly, otherwise 0.
    * Useful for questions where the answer is short and unambiguous.
    * Example:
        * Gold: `5 seconds`
        * Predicted: `5 seconds` → EM = 1
        * Predicted: `The timeout is 5 seconds.` → EM = 0 (tokens differ)
* **Token-level F1 Score**
    * Measures how much the predicted answer overlaps with the gold answer at the token level.
    * F1 = harmonic mean of precision and recall between the token sets.
    * Example:
        * Gold: `5 seconds`
        * Predicted: `The timeout is 5 seconds` → EM = 0, F1 ≈ 0.66 (shared tokens: `5`, `seconds`)
* **Optional Context-Grounding Check**
    * Verify whether the predicted answer’s tokens appear in the retrieved context.
    * This helps detect hallucinations (answers that do not exist in any retrieved chunk).
    * Not all answers need to be fully contained in the context, but if key answer tokens never appear, the answer is marked as ungrounded.

These metrics allow the framework to evaluate not only retrieval quality but also whether the LLM uses the retrieved evidence correctly when forming its final answer.

**Diagram:**
![Testing Environment Diagram](documentation/testingEnv.png)

---

## 3. YAML Config Example

```yaml
experiment_name: "exp_text_chunking_vs_retrieval"
description: "Compare simple text chunking strategies with different retrieval configs."
dataset:
  corpus_path: "data/corpus/docs.jsonl"
  qa_golden_path: "data/golden/qa.jsonl"
  sample_size: 200
chunkers:
  - id: "recursive_256_64"
    kind: "recursive"
    chunk_size: 256
    chunk_overlap: 64
  - id: "recursive_512_128"
    kind: "recursive"
    chunk_size: 512
    chunk_overlap: 128
  - id: "tokens_256_32"
    kind: "tokens"
    chunk_size: 256
    chunk_overlap: 32
embedder:
  provider: "ollama"
  model: "bge-small"
  batch_size: 64
  normalize: true
retrievers:
  - id: "faiss_cosine_k20"
    index: "faiss"
    metric: "cosine"
    top_k: 20
  - id: "faiss_cosine_k50"
    index: "faiss"
    metric: "cosine"
    top_k: 50
generation:
  enabled: false
evaluation:
  retrieval_metrics: ["recall_at_k", "mrr"]
  answer_metrics: []
  log_per_question: true
```
