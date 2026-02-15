import time
import json
import os
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams
from transformers import AutoTokenizer

def main():
    # --- CONFIGURATION ---
    # Path to your fine-tuned Qwen model
    MODEL_PATH = "/workspace/AAIPL/a_agent/finetuned_qwen_model"
    # Path to the uploaded testing file
    TEST_FILE = "/workspace/AAIPL/a_agent/data/samples_for_testing/testing.json" 
    
    # 9-Second Hard Limit per hackathon rules
    TIME_LIMIT_SEC = 9.0 

    print(f"🚀 Loading A-Agent from {MODEL_PATH}...")
    
    # 1. Boot vLLM
    # Note: If you get OOM, restart the kernel/terminal to free GPU
    try:
        llm = LLM(
            model=MODEL_PATH, 
            max_model_len=2048, 
            gpu_memory_utilization=0.3,
            tensor_parallel_size=1,
            dtype="bfloat16"
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Load and Parse Test Data
    print(f"📂 Loading test data from {TEST_FILE}...")
    with open(TEST_FILE, "r") as f:
        raw_data = json.load(f)

    exam_questions = []
    for item in raw_data:
        try:
            # Extract the Q-Agent's output from the conversation
            # The structure is: conversations -> [user, assistant] -> content (JSON string)
            assistant_msg = item["conversations"][1]["content"]
            q_data = json.loads(assistant_msg)
            
            exam_questions.append({
                "question": q_data.get("question"),
                "choices": q_data.get("choices"),
                "expected": q_data.get("answer"),
                "topic": q_data.get("topic", "Unknown")
            })
        except (KeyError, IndexError, json.JSONDecodeError):
            continue

    print(f"📝 Parsed {len(exam_questions)} valid test questions.")

    # 3. Prepare Prompts
    prompts = []
    for item in exam_questions:
        choices_str = " ".join(item['choices'])
        user_content = f"Question: {item['question']}\nChoices: {choices_str}"
        
        # ChatML Format for Qwen
        prompt = (
            "<|im_start|>system\n"
            "You are an expert competitive question solver. Given a question and its choices, think step-by-step and output the correct answer in JSON format.<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        prompts.append(prompt)

    # 4. JSON Constraints (Reasoning FIRST, Answer SECOND)
    json_schema = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "answer": {"type": "string", "enum": ["A", "B", "C", "D"]}
        },
        "required": ["reasoning", "answer"]
    }
    
    guided_decoding = GuidedDecodingParams(json=json_schema)
    
    sampling_params = SamplingParams(
        temperature=0.1, # Low temp for precision
        max_tokens=1024,
        guided_decoding=guided_decoding 
    )

    # 5. EXECUTE EXAM
    print(f"\n⚡ Solving {len(prompts)} questions...")
    start_time = time.time()
    outputs = llm.generate(prompts, sampling_params)
    total_time = time.time() - start_time
    avg_time = total_time / len(prompts)

    # 6. GRADING
    print("\n" + "="*60)
    print("📊 A-AGENT PERFORMANCE REPORT")
    print("="*60)

    correct = 0
    results_details = []

    for i, output in enumerate(outputs):
        generated_text = output.outputs[0].text
        expected = exam_questions[i]['expected']
        topic = exam_questions[i]['topic']
        
        status = "❌ WRONG"
        pred = "Error"
        reasoning = "N/A"

        try:
            data = json.loads(generated_text)
            pred = data.get("answer", "X")
            reasoning = data.get("reasoning", "")
            
            if pred == expected:
                correct += 1
                status = "✅ CORRECT"
            
            # Formatting for display
            reasoning_preview = (reasoning[:75] + '..') if len(reasoning) > 75 else reasoning
            print(f"Q{i+1} [{topic}]: {status} (Pred: {pred} | Exp: {expected})")
            # print(f"   Reasoning: {reasoning_preview}")

        except Exception:
            print(f"Q{i+1}: ⚠️ JSON Error")
            pass
        
        results_details.append({
            "topic": topic,
            "status": status,
            "pred": pred,
            "expected": expected,
            "reasoning": reasoning
        })

    score = (correct / len(exam_questions)) * 100
    
    print("-" * 60)
    print(f"🎯 Final Score: {score:.2f}% ({correct}/{len(exam_questions)})")
    print(f"⚡ Avg Speed:  {avg_time:.2f}s per answer")
    
    if score > 80:
        print("🏆 Result: EXCELLENT. Ready for submission.")
    elif score > 50:
        print("⚠️ Result: PASSABLE. Check failed cases.")
    else:
        print("❌ Result: FAIL. Needs better training data.")

    if avg_time > 9.0:
        print("❌ WARNING: Too slow! Reduce max_tokens.")
    else:
        print("✅ Speed: Within limits.")

    # Optional: Save detailed results
    with open("evaluation_results.json", "w") as f:
        json.dump(results_details, f, indent=4)
    print("📄 Detailed results saved to evaluation_results.json")

if __name__ == "__main__":
    main()