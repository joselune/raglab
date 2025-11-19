from ingest.ingestion_pipeline import IngestionPipeline
from ingest.llama_chunker import LlamaIndexChunker

RAW_DATA_FOLDER = "/Users/joseluna/xgeeks/experiments/datasets/coffee_db"
DATASET_PATH = "ingest_folder/coffee.jsonl"


def main():
    """Main function to run the RAG testing framework."""
    
    # 1. Load Corpus
    print("Loading corpus...")
    corpus = IngestionPipeline.load(DATASET_PATH) 
    print(f"Loaded {len(corpus)} documents.")

    # 3. Chunking
    print("Chunking documents...")
    chunker = LlamaIndexChunker(
        strategy="sentence", 
        chunk_size=512, 
        chunk_overlap=20,
    )
    
    # Generate nodes (chunks)
    nodes = chunker.chunk(corpus.documents)
    print(f"Generated {len(nodes)} chunks.")

    # 5. Inspection
    if nodes:
        chunk = nodes[1]
        print("\n--- Sample Chunk Inspection ---")
        print(f"Chunk ID: {chunk.node_id}")
        print(f"Text: {chunk.text}")

        start, end = corpus.resolve_chunk_indices(
            chunk_text=chunk.text,
            doc_id=chunk.ref_doc_id,
            start_char_idx=chunk.start_char_idx,
            end_char_idx=chunk.end_char_idx
        )
        print(f"Resolved Indices in Parent: Start={start}, End={end}")

if __name__ == "__main__":
    main()
