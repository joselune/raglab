from ingest.ingestion_pipeline import IngestionPipeline
from ingest.llama_chunker import LlamaIndexChunker
from qa.generate_golden_qa import GoldenQAGenerator
from qa.llm import OllamaLLM
from qa.qa_data import GoldenQACorpus
from system_prompts.loader import SystemPromptLoader

RAW_DATA_FOLDER = "/Users/joseluna/xgeeks/experiments/datasets/coffee_db"
DATASET_PATH = "ingest_folder/coffee.jsonl"


def generate_golden_qa():
    print("Loading corpus...")
    corpus = IngestionPipeline.load(DATASET_PATH)
    print(f"Loaded {len(corpus)} documents.")

    # 3. Chunking
    print("Chunking documents...")
    chunker = LlamaIndexChunker(
        strategy="sentence", 
        chunk_size=128, 
        chunk_overlap=0,
    )
    
    # Generate nodes (chunks)
    nodes = chunker.chunk(corpus.documents)
    print(f"Generated {len(nodes)} chunks.")

    llm = OllamaLLM(model="gemma3:4b")

    golden_qa_generator = GoldenQAGenerator(llm)
    golden_qa_generator.generate_from_chunks(nodes, corpus, SystemPromptLoader.load("generate_qa"), "golden_qa.jsonl")
    print("Golden QA generation complete.")
    
def load_golden_qa():
    corpus = GoldenQACorpus.load("golden_qa.jsonl")
    print(f"Loaded {len(corpus)} QA pairs.")
    answer = corpus.qa_pairs[1]
    print(f"Answer: {answer}")

    corpus = IngestionPipeline.load(DATASET_PATH)

    text_slice = corpus.get_text_slice(answer.doc_id, answer.answer_start_global, answer.answer_end_global)

    print(f"Text slice: {text_slice}")

def test_embedder_and_vectordb():
    """Test embedder and Qdrant vector database implementation."""
    print("\n=== Testing Embedder and Vector DB ===\n")
    
    # 1. Load corpus
    print("Loading corpus...")
    corpus = IngestionPipeline.load(DATASET_PATH)
    print(f"Loaded {len(corpus)} documents.")
    
    # 2. Chunk documents
    print("\nChunking documents...")
    chunker = LlamaIndexChunker(
        strategy="sentence",
        chunk_size=128,
        chunk_overlap=20,
    )
    nodes = chunker.chunk(corpus.documents)
    print(f"Generated {len(nodes)} chunks.")
    
    # 3. Initialize embedder
    print("\nInitializing embedder...")
    from evaluation.ollama_embedder import OllamaEmbedder
    embedder = OllamaEmbedder(model_name="nomic-embed-text")
    print(f"Embedder initialized with {embedder.dimensions} dimensions.")
    
    # 4. Embed documents (take first 10 for quick test)
    print("\nEmbedding first 10 chunks...")
    test_nodes = nodes[:10]
    embedded_nodes = embedder.embed_documents(test_nodes)
    print(f"Embedded {len(embedded_nodes)} chunks.")
    print(f"Sample embedding shape: {len(embedded_nodes[0].embedding)}")
    
    # 5. Initialize vector DB
    print("\nInitializing Qdrant vector database...")
    from evaluation.quadrant_db import QuadrantDB
    vector_db = QuadrantDB(
        collection_name="coffee_test",
        vector_size=embedder.dimensions,
        metric="cosine",
    )
    print("Vector DB initialized.")
    
    # 6. Add embedded nodes to vector DB
    print("\nAdding embedded chunks to vector DB...")
    vector_db.add(embedded_nodes)
    print(f"Added {len(embedded_nodes)} chunks to vector DB.")
    
    # 7. Test retrieval with a query
    print("\nTesting retrieval...")
    query = "What is the best way to brew coffee?"
    query_embedding = embedder.embed_query(query)
    print(f"Query: '{query}'")
    print(f"Query embedding shape: {len(query_embedding)}")
    
    # 8. Retrieve similar chunks
    results = vector_db.retrieve(query_embedding, limit=3)
    print(f"\nTop {len(results)} results:")
    for i, (node, score) in enumerate(results, 1):
        print(f"\n--- Result {i} (score: {score:.4f}) ---")
        print(f"Text: {node.get_content()[:200]}...")
        print(f"Metadata: {node.metadata}")
    
    print("\n=== Test Complete ===\n")

def main():
    """Main function to run the RAG testing framework."""
    test_embedder_and_vectordb()

if __name__ == "__main__":
    main()
