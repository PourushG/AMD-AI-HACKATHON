import time
import torch
from typing import Optional, List, Union, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.random.manual_seed(0)

class AAgent(object):
    def __init__(self, **kwargs):
        # --- CONFIGURATION: Point to your local fine-tuned Qwen model ---
        model_name = "/workspace/AAIPL/a_agent/finetuned_qwen_model"
        
        print(f"Loading A-Agent model from: {model_name}")

        # Load Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        
        # Load Model (using bfloat16 as per your training setup)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )

    def generate_response(
        self, message: Union[str, List[str]], system_prompt: Optional[str] = None, **kwargs
    ) -> Tuple[Union[str, List[str]], int, float]:
        
        start_time = time.time()
        
        # Default System Prompt (Matches your Training Data)
        if system_prompt is None:
            system_prompt = (
                "You are an expert competitive question solver. "
                "Given a question and its choices, think step-by-step and output the correct answer in JSON format."
            )

        # Handle single string vs list input
        if isinstance(message, str):
            messages_list = [message]
        else:
            messages_list = message

        # Apply Chat Template (Qwen Format)
        texts = []
        for msg in messages_list:
            conversation = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": msg}
            ]
            text = self.tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True
            )
            texts.append(text)

        # Tokenize Batch
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
        input_token_len = inputs.input_ids.shape[1]

        # Generate
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=kwargs.get("max_new_tokens", 1024), # Enough for reasoning
                temperature=kwargs.get("temperature", 0.1),       # Low temp for precision
                top_p=kwargs.get("top_p", 0.95),
                do_sample=kwargs.get("do_sample", True)
            )

        # Calculate Metrics
        end_time = time.time()
        generation_time = end_time - start_time
        total_tokens = output_ids.shape[1] - input_token_len

        # Decode Responses
        decoded_responses = []
        for i in range(len(messages_list)):
            response = self.tokenizer.decode(
                output_ids[i][input_token_len:], 
                skip_special_tokens=True
            )
            decoded_responses.append(response)

        # Return format matching the expected interface (Response, Tokens, Time)
        if isinstance(message, str):
            return decoded_responses[0], total_tokens, generation_time
        
        return decoded_responses, total_tokens, generation_time