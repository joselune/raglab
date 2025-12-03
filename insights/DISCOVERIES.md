# Experiment Discoveries

## Coffee Experiment

**Data type:** Dense factual information (coffee origins, locations, history)

### Best Configurations

| Metric             | Score  | Embedder         | Chunker                 | Retrieval    |
| ------------------ | ------ | ---------------- | ----------------------- | ------------ |
| Hit Rate           | 0.9753 | embeddinggemma   | token (128, overlap=32) | cosine, k=20 |
| MRR                | 0.8987 | embeddinggemma   | token (128, overlap=32) | cosine, k=20 |
| NDCG               | 5.2609 | embeddinggemma   | token (128, overlap=32) | cosine, k=20 |
| Precision          | 0.7603 | embeddinggemma   | token (128, overlap=32) | dot, k=10    |
| Duration (fastest) | 23.96s | nomic-embed-text | window (256)            | dot, k=10    |

### Runtime

| Total | Avg/Experiment | Fastest | Slowest |
| ----- | -------------- | ------- | ------- |
| 1.1h  | 5.4m           | 2.6m    | 9.9m    |

### Token Usage

| Indexing   | Query        | Total |
| ---------- | ------------ | ----- |
| 2.7M (87%) | 392.1K (13%) | 3.1M  |

### Insights

Embedding Gemma consistently outperforms Nomic on this dataset, but at nearly twice the compute time.

![Distribution & Efficiency](images/coffee_experiment_distribution_efficiency.png)

![Speed vs Quality Trade-off](images/coffee_experiment_tradeoff.png)

For hit rate, all chunkers (sentence, token, window) with cosine retrieval achieved top scores.

![Strategy Heatmap - Hit Rate](images/coffee_experiment_stategy_heatmap_hitrate.png)

For precision, token chunker with dot product or L2 retrieval performs best.

![Strategy Heatmap - Precision](images/coffee_experiment_stategy_heatmap_precision.png)

---

## Programming Languages Cheat Sheets Experiment

**Data type:** Technical content with specific keywords (syntax, commands, code snippets)

### Best Configurations

| Metric             | Score  | Embedder         | Chunker                 | Retrieval    |
| ------------------ | ------ | ---------------- | ----------------------- | ------------ |
| Hit Rate           | 0.9789 | nomic-embed-text | window (256)            | cosine, k=20 |
| MRR                | 0.8830 | nomic-embed-text | token (128, overlap=32) | cosine, k=20 |
| NDCG               | 5.2981 | embeddinggemma   | token (128, overlap=32) | cosine, k=20 |
| Precision          | 0.7682 | nomic-embed-text | token (128, overlap=32) | dot, k=10    |
| Duration (fastest) | 34.39s | nomic-embed-text | window (256)            | dot, k=10    |

### Runtime

| Total | Avg/Experiment | Fastest | Slowest |
| ----- | -------------- | ------- | ------- |
| 2.3h  | 11.7m          | 3.8m    | 33.0m   |

### Token Usage

| Indexing   | Query        | Total |
| ---------- | ------------ | ----- |
| 4.7M (90%) | 520.7K (10%) | 5.2M  |

### Insights

Nomic performs similarly to Gemma on technical content, often using half the compute time.

![Distribution & Efficiency](images/programming_lang_experiment_distribution_efficiency.png)

Nomic with cosine retrieval achieves the best hit rate.

![Strategy Heatmap - Hit Rate](images/programming_lang_stategy_heatmap_hitrate.png)

---

## Conclusion

| Finding           | Coffee (factual)           | Programming (technical)                |
| ----------------- | -------------------------- | -------------------------------------- |
| Best Embedder     | embeddinggemma             | nomic-embed-text                       |
| Best Chunker      | token (128, overlap=32)    | token (128, overlap=32) / window (256) |
| Best Retrieval    | cosine                     | cosine                                 |
| Compute Trade-off | Gemma 2x slower but better | Nomic matches Gemma at half the cost   |

**Key takeaways:**

1. **Cosine similarity** consistently wins across both datasets
2. **Token chunker (128, overlap=32)** is the most reliable configuration
3. **Embedder choice depends on data type:**
   - Dense factual content → Embedding Gemma (worth the extra compute)
   - Technical/keyword-heavy content → Nomic (similar results, faster)
4. **Indexing dominates token usage** (~90%), query tokens are minimal
5. **k=20 for recall metrics**, **k=10 for precision** is the pattern
