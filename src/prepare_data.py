import json, re, hashlib, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

def normalize(s):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s

def read_jsonl(path):
    rows=[]
    with open(path, encoding="utf-8") as f:
        for line_no,line in enumerate(f,1):
            if not line.strip(): continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}")
    return rows

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows=read_jsonl(RAW/"it_support_sft.jsonl")
    cleaned=[]; seen=set()
    for r in rows:
        item={k:normalize(r.get(k,"")) for k in ("instruction","input","output")}
        if not item["instruction"] or not item["output"]:
            continue
        digest=hashlib.sha256((item["instruction"]+"|"+item["output"]).lower().encode()).hexdigest()
        if digest in seen: continue
        seen.add(digest); cleaned.append(item)
    if len(cleaned)<5:
        raise ValueError("Need at least five valid instruction/output examples.")
    random.Random(42).shuffle(cleaned)
    n_val=max(1, round(len(cleaned)*0.2))
    val,train=cleaned[:n_val],cleaned[n_val:]
    for name,data in (("train.jsonl",train),("validation.jsonl",val)):
        with open(OUT/name,"w",encoding="utf-8") as f:
            for row in data: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    docs=read_jsonl(RAW/"it_support_knowledge.jsonl")
    valid_docs=[]
    ids=set()
    for d in docs:
        d["title"]=normalize(d.get("title"))
        d["text"]=normalize(d.get("text"))
        d["id"]=normalize(d.get("id"))
        if d["id"] and d["title"] and d["text"] and d["id"] not in ids:
            ids.add(d["id"]); valid_docs.append(d)
    with open(OUT/"knowledge_clean.jsonl","w",encoding="utf-8") as f:
        for d in valid_docs: f.write(json.dumps(d,ensure_ascii=False)+"\n")
    print(f"Training examples: {len(train)} | Validation examples: {len(val)} | Knowledge records: {len(valid_docs)}")
    print("Note: inspect the split and add more independently sourced examples before making research claims.")

if __name__=="__main__": main()
