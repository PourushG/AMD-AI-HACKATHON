import time
from typing import Optional, Union, List
import json
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams

class QAgent(object):
    def __init__(self, **kwargs):
        self.max_seq_length = kwargs.get('max_seq_length', 4096)
        

        model_name = "/workspace/AAIPL/distillation/data/final/AgentQ_Qwen14B_Finetuned"
        
        print(f"🚀 Booting vLLM Engine for Agent Q...")
        
        # Load the model via vLLM for maximum throughput on the MI300X
        self.model = LLM(
            model=model_name,
            max_model_len=self.max_seq_length,
            gpu_memory_utilization=kwargs.get('gpu_memory_utilization', 0.85),
            tensor_parallel_size=1,
            disable_log_stats=True
        )
        
        # Expose the HuggingFace tokenizer so question_agent.py's token metrics still work perfectly
        self.tokenizer = self.model.get_tokenizer()

        # STRICT HACKATHON JSON SCHEMA ENFORCEMENT
        json_schema = {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "question": {"type": "string"},
                "choices": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
                "answer": {"type": "string", "maxLength": 1},
                "explanation": {"type": "string"}
            },
            "required": ["topic", "question", "choices", "answer", "explanation"]
        }
        self.guided_decoding = GuidedDecodingParams(json=json_schema)

    def generate_response(self, message: Union[str, List[str]], system_prompt: Optional[str] = None, **kwargs) -> tuple:
        # Fallback system prompt if none is provided by the evaluator
        if system_prompt is None:
            system_prompt = "You are an expert-level examiner."
            
        is_single = False
        if isinstance(message, str):
            message = [message]
            is_single = True

        # Format all messages using the exact Qwen ChatML template we fine-tuned on
        texts = []
        for msg in message:
            prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n"
            texts.append(prompt)

        # Intercept evaluator arguments
        tgps_show_var = kwargs.get('tgps_show', False)
        max_new_tokens = kwargs.get('max_new_tokens', 1024)
        
        # Handle evaluator's fallback temperature parameters safely
        temperature = kwargs.get('temperature', 0.7)
        if kwargs.get('do_sample') is False:
            temperature = 0.0

        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_new_tokens,
            guided_decoding=self.guided_decoding
        )

        # Conduct batch text completion
        if tgps_show_var:
            start_time = time.time()
            
        outputs = self.model.generate(texts, sampling_params)
        
        if tgps_show_var:
            generation_time = time.time() - start_time

        # Decode the batch and extract token lengths for the evaluator metrics
        batch_outs = []
        if tgps_show_var:
            token_len = 0
            
        for output in outputs:
            generated_text = output.outputs[0].text.strip()
            batch_outs.append(generated_text)
            
            # Compute total tokens generated natively from vLLM's RequestOutput
            if tgps_show_var:
                token_len += len(output.outputs[0].token_ids)

        # Return exact format expected by question_agent.py
        result = batch_outs[0] if is_single else batch_outs
        
        if tgps_show_var:
            return result, token_len, generation_time
        return result, None, None

if __name__ == "__main__":
    # Internal benchmark test to verify the engine works independently
    model = QAgent()
    prompt = """
    Generate a hard MCQ based question as well as their 4 choices and its answers on the topic, Number Series.
    """
    
    response, tl, tm = model.generate_response(prompt, tgps_show=True, max_new_tokens=512)
    print("Single example response:")
    print("Response: ", response)
    print(f"Total tokens: {tl}, Time taken: {tm:.2f} seconds, TGPS: {tl/tm:.2f} tokens/sec")
    print("+-------------------------------------------------\n\n")

    prompts = [
        "What is the capital of France?",
        "Explain the theory of relativity.",
        "What are the main differences between Python and Java?",
        "What is the significance of the Turing Test in AI?",
        "What is the capital of Japan?",
    ]
    responses, tl, tm = model.generate_response(prompts, tgps_show=True, max_new_tokens=512)
    print("\nMulti example responses:")
    for i, resp in enumerate(responses):
        print(f"Response {i+1}: {resp}")
    print(f"Total tokens: {tl}, Time taken: {tm:.2f} seconds, TGPS: {tl/tm:.2f} tokens/sec")