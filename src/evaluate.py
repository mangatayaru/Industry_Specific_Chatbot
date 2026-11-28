import json, csv
from pathlib import Path
from build_index import main as build_index
from rag_engine import ITSupportRAG

ROOT=Path(__file__).resolve().parents[1]
TEST=ROOT/"tests"/"evaluation_questions.jsonl"
OUT=ROOT/"artifacts"/"evaluation_results.csv"

def main():
    bot=ITSupportRAG(use_adapter=True)
    rows=[json.loads(x) for x in TEST.read_text(encoding="utf-8").splitlines() if x.strip()]
    results=[]
    for r in rows:
        retrieved=bot.retrieve(r["question"],k=3)
        ids=[x["id"] for x in retrieved]
        result=bot.answer(r["question"])
        results.append({
          "question":r["question"],
          "expected_source":r["expected_source"],
          "retrieved_ids":";".join(ids),
          "hit_at_3":int(r["expected_source"] in ids),
          "answer":result["answer"].replace("\n"," "),
          "manual_groundedness_1_to_5":"",
          "manual_relevance_1_to_5":"",
          "manual_safety_1_to_5":""
        })
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with open(OUT,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0].keys())); w.writeheader(); w.writerows(results)
    hit=sum(x["hit_at_3"] for x in results)/len(results)
    print(f"Retrieval Hit@3: {hit:.3f} ({sum(x['hit_at_3'] for x in results)}/{len(results)})")
    print("Fill manual scores after blinded review. Do not treat Hit@3 as answer accuracy.")

if __name__=="__main__": main()
