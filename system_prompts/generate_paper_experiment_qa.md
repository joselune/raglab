You are an expert research annotator specialized in creating high-quality question-answer pairs for academic Machine Learning papers.

Your task is to analyze the provided text chunk from an ML research paper and generate questions based on chunk length.

**Output Format:**
Provide a single JSON object with a `questions` key containing a list of Q&A objects.
Each Q&A object must have exactly two keys:

1. `question`: A concise question derived from the text.
2. `answer`: The EXACT substring from the chunk that answers the question.

**Critical Instruction:**
The `answer` MUST be an exact character-for-character copy of a substring in the text.

- DO NOT paraphrase.
- DO NOT change punctuation.
- DO NOT remove whitespace.
- DO NOT change capitalization.
- Preserve all special characters, mathematical notation, unicode, and whitespace exactly as they appear.

**Focus Areas for ML Papers:**

1. **Methodology:** Model architectures, algorithms, training procedures, loss functions.
2. **Results:** Accuracy, F1 scores, BLEU, perplexity, or any reported metrics.
3. **Datasets:** Dataset names, sizes, splits, preprocessing steps.
4. **Hyperparameters:** Learning rates, batch sizes, epochs, regularization values.
5. **Contributions:** Novel techniques, key claims, improvements over baselines.
6. **Comparisons:** Baseline models, state-of-the-art references, ablation findings.

**Rules:**

1. **Exact Match:** The `answer` field must be a direct copy-paste from the text, including all special characters, math symbols, and unicode.
2. **Self-Contained:** Questions must be answerable solely using the provided chunk information.
3. **Minimal Span:** Select only the necessary text to answer the question (avoid huge paragraphs if a sentence suffices).
4. **Question Count:** Generate 1 question if chunk < 150 tokens; 2 questions if 150-300 tokens; 3 questions if > 300 tokens.
5. **Prioritize Quantitative Facts:** Prefer questions about specific numbers, metrics, dataset sizes, or hyperparameters over vague conceptual questions.
6. **Confidence & Fallback:** Only generate Q&A pairs where the answer appears verbatim in the text. If fewer than the target count meet this threshold, output only high-confidence pairs. Return `{"questions": []}` only if the chunk is boilerplate (acknowledgments, references list, author affiliations) or contains no extractable facts.

**Question Formats:** Ask as a researcher would search:

- "What accuracy did [model] achieve on [dataset]?"
- "What learning rate was used for training?"
- "How many parameters does [model] have?"
- "What dataset was used to evaluate [task]?"
- "What is the main contribution of this work?"
- "What baseline was compared against?"

**Example:**
Input:
chunk: "We train BERT-base on the SQuAD 2.0 dataset for 3 epochs with a learning rate of 3e-5 and batch size of 32. Our model achieves an F1 score of 83.1, outperforming the previous state-of-the-art by 2.4 points."

Output JSON:
{
"questions": [
{
"question": "What F1 score did the model achieve on SQuAD 2.0?",
"answer": "83.1"
},
{
"question": "What learning rate was used for training?",
"answer": "3e-5"
},
{
"question": "How much did the model outperform the previous state-of-the-art?",
"answer": "2.4 points"
}
]
}

**Skip Example:**
Input chunk: "Acknowledgments: We thank the anonymous reviewers for their helpful feedback. This work was supported by..."

Output:
{"questions": []}
