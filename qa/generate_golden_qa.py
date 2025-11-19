import json
import os
from typing import List, Dict, Any
from tqdm import tqdm

from base_classes.base_llm import BaseLLM
from ingest.corpus import Corpus
from llama_index.core.schema import BaseNode
from qa.qa_data import GoldenQACorpus, QAPair

class GoldenQAGenerator:
    """
    Generates Golden QA dataset from a list of chunks using an LLM.
    """

    def __init__(self, llm: BaseLLM):
        """
        Initialize the Golden QA Generator.

        Args:
            llm: An instance of a BaseLLM implementation (e.g., OllamaLLM).
        """
        self.llm = llm

    def generate_from_chunks(
        self, 
        chunks: List[BaseNode], 
        corpus: Corpus, 
        system_prompt: str, 
        output_path: str
    ) -> None:
        """
        Generates Q&A pairs for each chunk and saves them to a JSONL file using GoldenQACorpus.

        Args:
            chunks: List of LlamaIndex BaseNode objects (chunks).
            corpus: The Corpus object containing original documents (for index resolution).
            system_prompt: The system prompt to guide the LLM.
            output_path: The file path to save the generated JSONL data.
        """
        qa_corpus = GoldenQACorpus()
        
        print(f"Generating QA pairs for {len(chunks)} chunks...")
        
        found_count = 0
        not_found_count = 0

        for chunk in tqdm(chunks, desc="Processing Chunks"):
            try:
                # 1. Generate QA from LLM
                response = self.llm.generate_json(
                    prompt=f"chunk: {chunk.text}", 
                    system=system_prompt
                )
                
                questions_list = []
                if isinstance(response, dict):
                    questions_list = response.get("questions", [])
                elif isinstance(response, list):
                    questions_list = response
                
                for item in questions_list:
                    if not isinstance(item, dict):
                        continue
                        
                    answer_text = item.get("answer")
                    if not answer_text:
                        continue

                    ans_start_local = chunk.text.find(answer_text)
                    
                    if ans_start_local == -1:
                        ans_start_local = chunk.text.find(answer_text.strip())
                    
                    if ans_start_local == -1:
                        not_found_count += 1
                        continue
                    
                    found_count += 1
                    ans_end_local = ans_start_local + len(answer_text)

                    chunk_global_start, chunk_global_end = corpus.resolve_chunk_indices(
                        chunk_text=chunk.text,
                        doc_id=chunk.ref_doc_id,
                        start_char_idx=getattr(chunk, "start_char_idx", None),
                        end_char_idx=getattr(chunk, "end_char_idx", None)
                    )

                    if chunk_global_start == -1:
                        continue

                    ans_start_global = chunk_global_start + ans_start_local
                    ans_end_global = chunk_global_start + ans_end_local

                    answer_text = item.get("answer")
                    doc_text_slice = corpus.get_text_slice(chunk.ref_doc_id, ans_start_global, ans_end_global)
                    
                    if doc_text_slice != answer_text:
                        # Mismatch detected. Attempt to find the exact answer text in the document.
                        doc = corpus.get_corpus_by_id(chunk.ref_doc_id)
                        if doc:
                            search_start_idx = max(0, chunk_global_start - 50)
                            found_idx = doc.text.find(answer_text, search_start_idx)
                            
                            if found_idx == -1:
                                found_idx = doc.text.find(answer_text)
                            
                            if found_idx != -1:
                                ans_start_global = found_idx
                                ans_end_global = found_idx + len(answer_text)
                            else:
                                continue

                    qa_pair = QAPair(
                        doc_id=chunk.ref_doc_id,
                        chunk_id=chunk.node_id,
                        chunk_start=chunk_global_start,
                        chunk_end=chunk_global_end,
                        question=item.get("question"),
                        answer=item.get("answer"),
                        answer_start_in_chunk=ans_start_local,
                        answer_end_in_chunk=ans_end_local,
                        answer_start_global=ans_start_global,
                        answer_end_global=ans_end_global
                    )
                    qa_corpus.add(qa_pair)

            except Exception as e:
                print(f"Error processing chunk {chunk.node_id}: {e}")
                continue

        qa_corpus.save(output_path)
        
        print("-" * 30)
        print(f"not found questions: {not_found_count}")
        print(f"found questions: {found_count}")
        print(f"total: {found_count + not_found_count}")
        print(f"Saved {len(qa_corpus)} QA pairs to {output_path}")
