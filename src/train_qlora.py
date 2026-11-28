import os, json
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

ROOT=Path(__file__).resolve().parents[1]
MODEL_ID=os.getenv("MODEL_ID","Qwen/Qwen2.5-1.5B-Instruct")
DATA=ROOT/"data"/"processed"
OUT=ROOT/"artifacts"/"it-support-qlora"

def format_row(x):
    user=x["instruction"]
    if x.get("input"): user += "\nAdditional context: "+x["input"]
    return {"text": f"<|im_start|>system\nYou are an enterprise IT support assistant. Give safe, clear, step-by-step guidance. Never request passwords, tokens, or MFA codes. If information is insufficient, say so and recommend escalation.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{x['output']}<|im_end|>"}

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this QLoRA configuration. In Colab select Runtime > Change runtime type > T4 GPU.")
    ds=load_dataset("json",data_files={
        "train":str(DATA/"train.jsonl"),
        "validation":str(DATA/"validation.jsonl")
    })
    ds=ds.map(format_row)
    tok=AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    quant=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    model=AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=quant, device_map="auto",
        torch_dtype=torch.float16, trust_remote_code=True
    )
    model.config.use_cache=False
    peft=LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    )
    args=SFTConfig(
        output_dir=str(OUT),
        num_train_epochs=3, # <= 25; tune only after inspecting validation loss
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,
        max_seq_length=1024,
        packing=False,
        dataset_text_field="text",
        report_to="none"
    )
    trainer=SFTTrainer(
        model=model, args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tok,
        peft_config=peft
    )
    trainer.train()
    trainer.save_model(str(OUT/"final_adapter"))
    tok.save_pretrained(str(OUT/"final_adapter"))
    print("Adapter saved:", OUT/"final_adapter")
    print("Record training duration, GPU, loss curves, and actual evaluation metrics in your report.")

if __name__=="__main__": main()
