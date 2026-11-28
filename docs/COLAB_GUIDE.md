# Google Colab T4: step-by-step runbook

## Cell 1 — GPU check
```python
!nvidia-smi
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")
```
Select Runtime → Change runtime type → T4 GPU if available.

## Cell 2 — Upload and unzip
Upload the project ZIP to Colab, then:
```python
!unzip -q industry_it_support_llm.zip
%cd industry_it_support_llm
```
Adjust the folder name if Colab extracts it differently.

## Cell 3 — Install dependencies
```python
!pip install -q -r requirements.txt
```
If a package conflict occurs, restart the runtime and reinstall. Record package versions in the experiment log.

## Cell 4 — Validate and prepare data
```python
!python src/prepare_data.py
```
Inspect `data/processed/train.jsonl`, `validation.jsonl`, and `knowledge_clean.jsonl`. Expand the dataset with verified, licensed, domain-relevant material before final evaluation.

## Cell 5 — Build vector index
```python
!python src/build_index.py
```

## Cell 6 — Fine-tune with QLoRA
```python
!python src/train_qlora.py
```
The starter configuration uses 3 epochs, not the maximum 25. Start small; inspect training and validation loss. Increase epochs only when justified by validation behavior and compute limits. Stop if validation loss worsens or outputs become repetitive.

## Cell 7 — Run evaluation
```python
!python src/evaluate.py
```
Review `artifacts/evaluation_results.csv`. Manually score relevance, groundedness, completeness, and safety. Report actual results only.

## Cell 8 — Launch UI
```python
!pip install -q streamlit
!streamlit run app.py --server.port 8501 --server.headless true
```
For a public demo URL, use a trusted tunnel only with non-sensitive sample data. Do not expose a production knowledge base.

## Troubleshooting
- CUDA out of memory: reduce sequence length, use smaller batch size, increase gradient accumulation, or use a smaller model.
- Missing adapter: run fine-tuning to create `artifacts/it-support-qlora/final_adapter`.
- Missing FAISS index: run `src/build_index.py`.
- Model download/access issue: verify Hugging Face connectivity, model card, and access terms.
- Version/API mismatch: install the pinned requirements in a fresh runtime and restart.
