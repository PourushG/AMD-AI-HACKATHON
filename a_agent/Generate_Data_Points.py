import os
import json
import random
import asyncio
from openai import AsyncOpenAI
import tiktoken
from tqdm.asyncio import tqdm

# --- CONFIGURATION ---
TARGET_COUNT = 4000          # Total valid samples you want
CONCURRENCY = 50             # Adjust based on your vLLM throughput
OUTPUT_FILE = "data/final/a_agent_synthetic_data.json"
MODEL_NAME = "Unsloth/Llama-3.3-70B-Instruct"

# Topics from the hackathon guidelines
TOPICS = [
    "Syllogisms",
    "Blood Relations and Family Tree",
    "Seating Arrangements (Circular and Linear)",
    "Mixed Series (Alphanumeric)"
]

# Client setup for your vLLM server
client = AsyncOpenAI(
    base_url="http://localhost:8001/v1",
    api_key="token-unused",
    timeout=20.0
)

# Tokenizer for checking constraints
tokenizer = tiktoken.get_encoding("cl100k_base")

def count_tokens(text):
    return len(tokenizer.encode(text))

async def generate_single(sem, pbar, final_data):
    async with sem:
        if len(final_data) >= TARGET_COUNT:
            return

        topic = random.choice(TOPICS)
        
        # System prompt enforces the specific constraints
        system_prompt = """You are an expert examiner for a competitive AI league.
Task: Generate a tricky, logic-based multiple-choice question.

CONSTRAINTS:
1. **Brevity**: The Question + Choices MUST be extremely concise (under 100 words total).
2. **Format**: Output valid JSON.
3. **Choices**: Exactly 4 options (A, B, C, D).
4. **Answer**: ONLY the letter (A, B, C, or D).
5. **Reasoning**: A clear, step-by-step logic derivation (Chain of Thought).

JSON SCHEMA:
{
  "topic": "...",
  "question": "...",
  "choices": ["A) ...", "B) ...", "C) ...", "D) ..."],
  "answer": "A",
  "reasoning": "..."
}"""

        user_prompt = f"Topic: {topic}. Generate one hard question."

        try:
            response = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.8,
                max_tokens=1024,
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            data = json.loads(content)

            # --- VALIDATION CHECKS ---
            
            # 1. Check keys
            if not all(k in data for k in ["question", "choices", "answer", "reasoning"]):
                return

            # 2. Check Choices Format
            if len(data["choices"]) != 4:
                return
            
            # 3. Check Answer Format (Single Letter)
            if data["answer"] not in ["A", "B", "C", "D"]:
                return

            # 4. CRITICAL: Token Limit Check
            # Constraint: <question> + <choices> tokens < 120
            choices_str = " ".join(data["choices"])
            combined_text = f"{data['question']} {choices_str}"
            token_count = count_tokens(combined_text)

            if token_count < 120:
                final_data.append(data)
                pbar.update(1)
                
                # Periodically save
                if len(final_data) % 50 == 0:
                    with open(OUTPUT_FILE, "w") as f:
                        json.dump(final_data, f, indent=4)
            
        except Exception:
            pass

async def main():
    if not os.path.exists("data/final"):
        os.makedirs("data/final")
        
    final_data = []
    sem = asyncio.Semaphore(CONCURRENCY)
    pbar = tqdm(total=TARGET_COUNT, desc="Generating A-Agent Data")

    # Launch tasks until finished
    tasks = []
    while len(final_data) < TARGET_COUNT:
        # Batch creation to avoid infinite loop limits
        batch = [generate_single(sem, pbar, final_data) for _ in range(CONCURRENCY * 2)]
        await asyncio.gather(*batch)
        
        # Pruning finished tasks is handled by the loop condition
    
    with open(OUTPUT_FILE, "w") as f:
        json.dump(final_data, f, indent=4)
    print(f"✅ Completed! Saved {len(final_data)} samples to {OUTPUT_FILE}")

if __name__ == "__main__":
    asyncio.run(main())