from ingest.ingestion_pipeline import IngestionPipeline
from ingest.llama_chunker import LlamaIndexChunker
from ingest.ollama_embedder import OllamaEmbedder

dataset = "ingest_folder/coffee.jsonl"


def main():
    """Main function to run the RAG testing framework."""
    
    # 1. Load Corpus
    print("Loading corpus...")
    corpus = IngestionPipeline.load(dataset) 
    print(f"Loaded {len(corpus)} documents.")

    # 2. Initialize Embedder (Needed for Semantic Chunking, or just to have it ready)
    print("Initializing Embedder...")
    embedder = OllamaEmbedder(model_name="nomic-embed-text")

    # 3. Chunking
    print("Chunking documents...")
    # Now we pass the embedder to the chunker (even if strategy='token', it's good practice if we switch later)
    chunker = LlamaIndexChunker(
        strategy="token", 
        chunk_size=512, 
        chunk_overlap=20,
        embedder=embedder # Passing it in!
    )
    
    # Generate nodes (chunks)
    nodes = chunker.chunk(corpus.documents)
    print(f"Generated {len(nodes)} chunks.")

    # 4. Embedding (We still need to embed the resulting chunks!)
    print("Embedding chunks with Ollama (nomic-embed-text)...")
    nodes = embedder.get_embeddings(nodes)
    print("Embedding complete.")

    # 5. Inspection
    if nodes:
        chunk = nodes[0]
        print("\n--- Sample Chunk Inspection ---")
        print(f"Chunk ID: {chunk.node_id}")
        print(f"Text: {chunk.text[:100]}...")
        print(f"Embedding Length: {len(chunk.embedding) if chunk.embedding else 'None'}")
        
        # Resolve Indices in Parent Document
        start, end = corpus.resolve_chunk_indices(
            chunk_text=chunk.text,
            doc_id=chunk.ref_doc_id,
            start_char_idx=chunk.start_char_idx,
            end_char_idx=chunk.end_char_idx
        )
        print(f"Resolved Indices in Parent: Start={start}, End={end}")

if __name__ == "__main__":
    main()
