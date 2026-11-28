import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_sft_records_have_required_fields():
    p=ROOT/"data"/"raw"/"it_support_sft.jsonl"
    rows=[json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows)>=5
    assert all(r.get("instruction") and r.get("output") for r in rows)

def test_knowledge_ids_are_unique():
    p=ROOT/"data"/"raw"/"it_support_knowledge.jsonl"
    rows=[json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    ids=[r["id"] for r in rows]
    assert len(ids)==len(set(ids))
