import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"processed"/"knowledge_clean.jsonl"
OUT=ROOT/"artifacts"/"vector_index"
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"

def main():
    rows=[json.loads(x) for x in DATA.read_text(encoding="utf-8").splitlines() if x.strip()]
    chunks=[]
    for r in rows:
        text=f"Title: {r['title']}\nCategory: {r.get('category','general')}\nKnowledge: {r['text']}"
        chunks.append({"id":r["id"],"title":r["title"],"text":text,"source":r.get("source","")})
    model=SentenceTransformer(EMBED_MODEL)
    vectors=model.encode([c["text"] for c in chunks],normalize_embeddings=True,convert_to_numpy=True)
    index=faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.asarray(vectors,dtype="float32"))
    OUT.mkdir(parents=True,exist_ok=True)
    faiss.write_index(index,str(OUT/"knowledge.faiss"))
    (OUT/"chunks.json").write_text(json.dumps(chunks,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT/"embedding_model.txt").write_text(EMBED_MODEL,encoding="utf-8")
    print(f"Indexed {len(chunks)} knowledge records.")

if __name__=="__main__": main()
