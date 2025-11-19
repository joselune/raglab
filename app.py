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
        chunk_overlap=20,
    )
    
    # Generate nodes (chunks)
    nodes = chunker.chunk(corpus.documents)
    print(f"Generated {len(nodes)} chunks.")

    llm = OllamaLLM(model="phi4-mini:3.8b")

    golden_qa_generator = GoldenQAGenerator(llm)
    golden_qa_generator.generate_from_chunks(nodes[:10], corpus, SystemPromptLoader.load("generate_qa"), "golden_qa.jsonl")
    print("Golden QA generation complete.")
    
def load_golden_qa():
    corpus = GoldenQACorpus.load("golden_qa.jsonl")
    print(f"Loaded {len(corpus)} QA pairs.")
    answer = corpus.qa_pairs[1]
    print(f"Answer: {answer}")

    corpus = IngestionPipeline.load(DATASET_PATH)

    text_slice = corpus.get_text_slice(answer.doc_id, answer.answer_start_global, answer.answer_end_global)

    print(f"Text slice: {text_slice}")

def main():
    """Main function to run the RAG testing framework."""
    # generate_golden_qa()
    load_golden_qa()

if __name__ == "__main__":
    main()
