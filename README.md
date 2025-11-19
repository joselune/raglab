# Raglab
RAG Lab is a small research framework to test and compare retrieval strategies.
Instead of building a RAG app, we create a controlled environment where chunkers, embedders, retrievers, and generators can be swapped and evaluated with real metrics.
The goal is to answer, with data, what actually works best for our documents and questions.

It’s essentially a retrieval test bench: load a corpus, chunk it in different ways, embed locally, retrieve, score, and compare.
This helps us understand which configurations truly improve performance before we put anything into production.

#### How
- The system loads a fixed corpus of documents and a small ground-truth QA set.
- Each document is passed through a selected chunker, producing a collection of chunks with known origins.
- The chunks are embedded using a chosen embedding model, and those vectors are indexed for retrieval.
- For every question in the ground-truth set, a query embedding is produced and used to retrieve the top-k chunks.
- Retrieval quality is measured by comparing the retrieved chunks against the gold document IDs or spans.
- If answer generation is enabled, the retrieved chunks are passed to a generator model, which produces an answer that is scored against the gold answer.
- The framework repeats this entire process for every configured combination of chunker, embedder, retriever, and generator.
- All metrics, configurations, and artifacts are stored so different strategies can be compared objectively.
