#!/usr/bin/env python3
"""
QLoRA fine-tune qwen2.5-coder:7b for claw tool-call schema compliance.
Requirements: pip install unsloth datasets torch
Hardware: 8GB VRAM (uses 4-bit QLoRA via Unsloth)
"""

from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import json, torch

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL   = "Qwen/Qwen2.5-Coder-7B-Instruct"
OUTPUT_DIR   = "./qwen-claw-tool-lora"
GGUF_NAME    = "qwen-claw-tool-tuned"
MAX_SEQ_LEN  = 2048
EPOCHS       = 3
BATCH_SIZE   = 2
GRAD_ACCUM   = 4

# ── Tool call training examples ───────────────────────────────────────────────
# Format: system sets the tool schemas, user asks, assistant responds correctly.
SYSTEM = """You are a coding assistant. When calling tools always include ALL required fields.
SendUserMessage requires {message, status} where status is 'normal' or 'proactive'.
If a tool fails, respond in plain text — never retry in a loop."""

EXAMPLES = [
    # SendUserMessage — the main failure case
    {
        "user": "list files and tell me what you found",
        "tool_calls": [
            {"name": "glob_search", "arguments": {"pattern": "*"}},
        ],
        "assistant": '{"name":"SendUserMessage","arguments":{"message":"Found 12 files including README.md, start-local.sh, and rust/ directory.","status":"normal"}}',
    },
    {
        "user": "send the user a proactive update",
        "assistant": '{"name":"SendUserMessage","arguments":{"message":"Update: task is complete.","status":"proactive"}}',
    },
    {
        "user": "notify the user of results",
        "assistant": '{"name":"SendUserMessage","arguments":{"message":"Here are the results.","status":"normal"}}',
    },
    # glob_search
    {
        "user": "find all rust files",
        "assistant": '{"name":"glob_search","arguments":{"pattern":"**/*.rs"}}',
    },
    {
        "user": "list markdown files",
        "assistant": '{"name":"glob_search","arguments":{"pattern":"**/*.md"}}',
    },
    # grep_search
    {
        "user": "search for TODO comments",
        "assistant": '{"name":"grep_search","arguments":{"pattern":"TODO"}}',
    },
    # read_file
    {
        "user": "read the README",
        "assistant": '{"name":"read_file","arguments":{"path":"README.md"}}',
    },
    # bash
    {
        "user": "run cargo build",
        "assistant": '{"name":"bash","arguments":{"command":"cargo build --workspace"}}',
    },
    # AskUserQuestion
    {
        "user": "ask the user which model they want",
        "assistant": '{"name":"AskUserQuestion","arguments":{"question":"Which model would you like to use?"}}',
    },
    # Error recovery — do NOT loop
    {
        "user": "send a message to the user",
        "assistant": "I'll send you a message: task is complete.",
        "note": "plain text fallback when tool schema is unclear",
    },
    # write_file
    {
        "user": "write hello world to test.txt",
        "assistant": '{"name":"write_file","arguments":{"path":"test.txt","content":"hello world"}}',
    },
    # edit_file
    {
        "user": "replace foo with bar in main.rs",
        "assistant": '{"name":"edit_file","arguments":{"path":"main.rs","old_string":"foo","new_string":"bar"}}',
    },
]

def make_prompt(ex: dict) -> str:
    user = ex["user"]
    assistant = ex["assistant"]
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant}<|im_end|>"
    )

# ── Load model with Unsloth QLoRA (fits in 8GB) ───────────────────────────────
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,           # auto-detect
    load_in_4bit=True,    # QLoRA — critical for 8GB VRAM
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,                 # LoRA rank — 16 is good balance for 8GB
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

# ── Dataset ───────────────────────────────────────────────────────────────────
texts = [make_prompt(ex) for ex in EXAMPLES]
# Augment: repeat dataset to get more steps
texts = texts * 10
dataset = Dataset.from_dict({"text": texts})

# ── Train ─────────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    args=TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_steps=5,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_strategy="epoch",
        optim="adamw_8bit",
        report_to="none",
    ),
)

print("Starting QLoRA fine-tuning...")
trainer.train()
print(f"Done. Saved to {OUTPUT_DIR}")

# ── Export to GGUF for ollama ─────────────────────────────────────────────────
print("Exporting to GGUF (Q4_K_M)...")
model.save_pretrained_gguf(
    OUTPUT_DIR,
    tokenizer,
    quantization_method="q4_k_m",
)

# Write ollama Modelfile
modelfile = f"""FROM {OUTPUT_DIR}/unsloth.Q4_K_M.gguf
SYSTEM \"\"\"{SYSTEM}\"\"\"
PARAMETER temperature 0.1
PARAMETER num_ctx 4096
"""
with open(f"{OUTPUT_DIR}/Modelfile", "w") as f:
    f.write(modelfile)

print(f"""
Done! Load into ollama with:
  ollama create {GGUF_NAME} -f {OUTPUT_DIR}/Modelfile

Then run with claw:
  ./start-local.sh {GGUF_NAME} --tools "read_file,glob_search,grep_search,SendUserMessage"
""")
