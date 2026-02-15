import os
import json # Added to parse the nested JSON in your dataset

# Force writable cache
os.environ["HF_HOME"] = "/hf_models" 
os.environ["HF_HUB_CACHE"] = "/hf_models"

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer, SFTConfig

# --- CONFIGURATION ---
max_seq_length = 2048
# Path to your manually downloaded Qwen model
MODEL_PATH = "/workspace/AAIPL/hf_models/Qwen2.5-14B-Instruct" 
# Path to the dataset you uploaded
DATA_PATH = "/workspace/AAIPL/distillation/data/final/amplified_dataset.json"
OUTPUT_DIR = "/workspace/AAIPL/a_agent/finetuned_qwen_model"

print(f"🚀 Loading Qwen2.5-14B from {MODEL_PATH}...")

# 1. Load Model
try:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_PATH,
        max_seq_length = max_seq_length,
        dtype = torch.bfloat16, 
        load_in_4bit = False, 
    )
except Exception as e:
    print(f"\n❌ Error loading model: {e}")
    # Fallback to Hub download if local fails
    print("Trying to download from Hub...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "Qwen/Qwen2.5-14B-Instruct",
        max_seq_length = max_seq_length,
        dtype = torch.bfloat16,
        load_in_4bit = False,
    )

# 2. Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 32,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 32,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# 3. Apply Qwen-2.5 Chat Template
tokenizer = get_chat_template(
    tokenizer,
    chat_template = "qwen-2.5",
)

# 4. Data Formatting Function (Logic Updated for amplified_dataset.json)
def formatting_prompts_func(examples):
    texts = []
    # Your dataset has a 'conversations' column. We need to dig into it.
    for convo in examples["conversations"]:
        try:
            # The Q-Agent's output (Question data) is in the Assistant's message (index 1)
            assistant_response = convo[1]["content"]
            
            # Parse the JSON string inside the content
            data = json.loads(assistant_response)
            
            # Extract fields
            q = data.get("question", "")
            c = data.get("choices", [])
            a = data.get("answer", "")
            r = data.get("explanation", "") # Map 'explanation' to 'reasoning'
            
            # Format User Input (Question + Choices)
            choices_str = " ".join(c)
            user_content = f"Question: {q}\nChoices: {choices_str}"
            
            # Format Assistant Output
            # CRITICAL: We put 'reasoning' FIRST. This fixes the low accuracy.
            assistant_content = f'{{\n    "reasoning": "{r}",\n    "answer": "{a}"\n}}'

            # Build Training Conversation
            conversation = [
                {"role": "system", "content": "You are an expert competitive question solver. Given a question and its choices, think step-by-step and output the correct answer in JSON format."},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content}
            ]
            
            # Apply Template
            text = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
            texts.append(text)
            
        except (json.JSONDecodeError, KeyError, IndexError):
            # Skip invalid entries to prevent crashing
            texts.append("") 
            
    return { "text" : texts }

# 5. Load and Process Dataset
print(f"📂 Loading dataset from {DATA_PATH}...")
dataset = load_dataset("json", data_files=DATA_PATH, split="train")

# Filter out potential empty rows first (sanity check)
dataset = dataset.filter(lambda x: len(x["conversations"]) > 1)

print("🔄 Formatting data...")
dataset = dataset.map(formatting_prompts_func, batched = True)

# Remove any empty texts resulting from parse errors
dataset = dataset.filter(lambda x: len(x["text"]) > 10)

# 6. Setup Trainer
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    packing = False,
    args = SFTConfig(
        per_device_train_batch_size = 4, # Low batch size for 14B model
        gradient_accumulation_steps = 8, 
        warmup_steps = 10,
        num_train_epochs = 2,
        learning_rate = 5e-5,
        bf16 = True,
        logging_steps = 1,
        optim = "adamw_torch_fused",
        weight_decay = 0.01,
        output_dir = "qwen_outputs",
    ),
)

# 7. Response Masking
trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|im_start|>user\n", 
    response_part = "<|im_start|>assistant\n",
)

# 8. Train
print("🚀 Initiating A-Agent (Qwen 14B) Fine-Tuning...")
trainer.train()

# 9. Save
print(f"💾 Merging adapters and saving to {OUTPUT_DIR}...")
model.save_pretrained_merged(OUTPUT_DIR, tokenizer, save_method="merged_16bit")
print("🎉 A-Agent (Qwen) is trained and ready!")