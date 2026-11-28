import os, json
from pathlib import Path
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

ROOT=Path(__file__).resolve().parents[1]
INDEX_DIR=ROOT/"artifacts"/"vector_index"
ADAPTER=ROOT/"artifacts"/"it-support-qlora"/"final_adapter"
BASE=os.getenv("MODEL_ID","Qwen/Qwen2.5-1.5B-Instruct")
MIN_SCORE=float(os.getenv("MIN_RETRIEVAL_SCORE","0.25"))

class ITSupportRAG:
    def __init__(self, use_adapter=True):
        if not torch.cuda.is_available():
            raise RuntimeError("This demo currently expects a CUDA GPU. Use Colab T4 or adapt loading for CPU.")
        self.embedder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.index=faiss.read_index(str(INDEX_DIR/"knowledge.faiss"))
        self.chunks=json.loads((INDEX_DIR/"chunks.json").read_text(encoding="utf-8"))
        self.tokenizer=AutoTokenizer.from_pretrained(BASE,trust_remote_code=True)
        q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16)
        base=AutoModelForCausalLM.from_pretrained(BASE,quantization_config=q,device_map="auto",trust_remote_code=True)
        if use_adapter and ADAPTER.exists():
            self.model=PeftModel.from_pretrained(base,str(ADAPTER))
        else:
            self.model=base
        self.model.eval()

    def retrieve(self, query, k=3):
        vec=self.embedder.encode([query],normalize_embeddings=True,convert_to_numpy=True).astype("float32")
        scores,idx=self.index.search(vec,k)
        out=[]
        for score,i in zip(scores[0],idx[0]):
            if i>=0:
                item=dict(self.chunks[int(i)])
                item["score"]=float(score); out.append(item)
        return out

    def answer(self, query, history=None):
        docs=self.retrieve(query)
        if not docs or docs[0]["score"]<MIN_SCORE:
            return {"answer":"I could not find sufficiently relevant, verified guidance in the current IT support knowledge base. Please share the non-sensitive error message, affected service, and time of occurrence, or contact the authorized IT support team.","sources":[],"retrieval_scores":[d["score"] for d in docs]}
        evidence="\n\n".join(f"[{d['id']}] {d['text']}" for d in docs)
        messages=[
          {"role":"system","content":"You are an enterprise IT support assistant. Answer only from the supplied evidence. If evidence is insufficient, say so and recommend escalation. Never request passwords, tokens, MFA codes, or recommend disabling security controls. Provide concise numbered steps. Cite evidence IDs like [VPN-001]."},
          {"role":"user","content":f"Question: {query}\n\nVerified knowledge snippets:\n{evidence}\n\nAnswer using only relevant evidence and cite the IDs."}
        ]
        prompt=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(prompt,return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out=self.model.generate(**inputs,max_new_tokens=280,do_sample=False,
                repetition_penalty=1.08,eos_token_id=self.tokenizer.eos_token_id)
        generated=out[0][inputs["input_ids"].shape[1]:]
        answer=self.tokenizer.decode(generated,skip_special_tokens=True).strip()
        return {"answer":answer,"sources":[{"id":d["id"],"title":d["title"],"score":round(d["score"],3)} for d in docs],"retrieval_scores":[d["score"] for d in docs]}
