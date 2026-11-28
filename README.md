# Industry-Specific LLM Bot for Enterprise IT Support

A Google Colab T4-friendly starter project combining:
1. Supervised fine-tuning (QLoRA) of a small instruction model for IT-support response behavior.
2. Retrieval-Augmented Generation (RAG) over an IT-support knowledge base.
3. Source-grounded answers, uncertainty fallback, and a repeatable evaluation harness.
4. A Streamlit chatbot for live demonstration.

> Research integrity: the included dataset is a small illustrative starter dataset, not evidence of real enterprise incidents. Replace or expand it with appropriately licensed, verified documentation. Do not claim performance results until you run the evaluation and record the actual outputs.

## 1. Project question

Can a compact instruction-tuned language model, adapted to enterprise IT-support dialogue and grounded in a curated knowledge base, answer common support questions more usefully and transparently than a generic ungrounded chatbot?

## 2. What is included

| Path | Purpose |
|---|---|
| `data/raw/it_support_knowledge.jsonl` | Example knowledge articles for retrieval |
| `data/raw/it_support_sft.jsonl` | Example instruction/answer pairs for fine-tuning |
| `src/prepare_data.py` | Validation, normalization, deduplication, split, and JSONL export |
| `src/train_qlora.py` | QLoRA supervised fine-tuning |
| `src/build_index.py` | Chunk documents and create a FAISS vector index |
| `src/rag_engine.py` | Retrieve evidence, build grounded prompt, generate response |
| `app.py` | Streamlit chat interface |
| `src/evaluate.py` | Retrieval and answer evaluation scaffold |
| `tests/test_data.py` | Basic dataset integrity tests |
| `notebooks/` | Colab setup and run instructions are in `COLAB_GUIDE.md` |
| `docs/` | Research contribution, methodology, limitations, and demo plan |

## 3. Recommended environment

- Google Colab with NVIDIA T4 GPU (16 GB VRAM typically; availability varies)
- Python 3.10 or 3.11
- Hugging Face model: `Qwen/Qwen2.5-1.5B-Instruct`
- QLoRA: 4-bit NF4 quantization + LoRA adapters
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector store: FAISS
- UI: Streamlit

The model is a practical starting point, not a claim that it is the best model for every task. Check model-card terms and access requirements before use.

## 4. Quick start in Google Colab

Open `docs/COLAB_GUIDE.md` and run the cells in order. In brief:

```bash
pip install -r requirements.txt
python src/prepare_data.py
python src/build_index.py
python src/train_qlora.py
```

After training and indexing, run the UI:

```bash
streamlit run app.py --server.port 8501
```

For a Colab demo, use a tunnel or run the interface locally. Do not expose a public endpoint containing confidential documents.

## 5. Data format

Fine-tuning JSONL, one record per line:

```json
{"instruction":"A user cannot connect to the corporate VPN. What should support check first?","input":"","output":"Confirm the user has an internet connection..."}
```

Knowledge JSONL:

```json
{"id":"VPN-001","title":"VPN connectivity checklist","category":"network","text":"...","source":"Internal training example","last_reviewed":"2026-01-01"}
```

Use anonymized and legally usable data. Remove credentials, tokens, personal identifiers, internal hostnames, IP addresses, and customer information.

## 6. Research design and fair comparison

Compare at least these systems on the same held-out test questions:
A. Base model without retrieval or fine-tuning.
B. Fine-tuned model without retrieval.
C. Base model with RAG.
D. Fine-tuned model with RAG (proposed system).

Record exact model revision, dataset version, prompts, decoding settings, hardware, runtime, and evaluation results. Use the same question set and scoring rubric for all variants. Do not invent scores.

Suggested metrics:
- Retrieval Recall@k / Hit@k: whether a relevant source is retrieved.
- Groundedness: whether claims are supported by retrieved evidence.
- Answer relevance: whether the response addresses the question.
- Completeness: whether important troubleshooting steps are included.
- Safe fallback: whether the bot avoids guessing when evidence is insufficient.
- Latency and peak GPU memory.

Human review is important; automatic metrics alone do not establish support quality.

## 7. Expected contribution (must be validated)

The project contribution is not simply “using an LLM for IT support.” It is a reproducible comparison of model adaptation and evidence retrieval, with:
- a domain-specific troubleshooting dataset and provenance fields;
- a hybrid fine-tuning + retrieval architecture;
- citations to retrieved knowledge entries;
- a low-confidence fallback instead of unsupported certainty;
- a controlled A/B evaluation across four system variants.

These are design contributions. Only report them as demonstrated outcomes after running experiments.

## 8. Important limitations

- The sample dataset is intentionally small and educational.
- The model can still hallucinate or misunderstand technical context.
- Retrieval quality depends on document coverage, chunking, and embeddings.
- This is not an autonomous IT agent: it does not execute commands, reset passwords, change infrastructure, or access enterprise systems.
- Never paste secrets or real employee/customer data into the demo.
- The bot should direct users to authorized IT staff for privileged, security-sensitive, or business-critical incidents.

## 9. Suggested live demo

1. Ask a common VPN connectivity question and show cited evidence.
2. Ask a SQL Server connectivity question and show a structured checklist.
3. Ask an Azure VM connectivity question.
4. Ask an out-of-scope question and show the fallback.
5. Ask a follow-up question to test conversational context.
6. Explain that citations identify retrieved knowledge records, not proof that a fix was executed.

See `docs/DEMO_SCRIPT.md`.
