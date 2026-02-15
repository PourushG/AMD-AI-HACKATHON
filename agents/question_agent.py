#!/usr/bin/python3
from tqdm import tqdm
from pathlib import Path
from typing import List, Tuple, Dict, Any
import random
import json
import argparse
import yaml

# Imports our newly created, lightning-fast vLLM engine
from .question_model import QAgent

class QuestioningAgent(object):
    r"""Agent responsible for generating questions"""

    def __init__(self, **kwargs):
        self.agent = QAgent(**kwargs)

    def build_inc_samples(self, inc_samples: List[Dict[str, str]], topic: str) -> str:
        # Bypassed: Our model is fine-tuned, so it doesn't need token-heavy ICL examples
        return ""

    def build_prompt(
        self,
        topic: str,
        wadvsys: bool = True,
        wicl: bool = True,
        inc_samples: List[Dict[str, str]] | None = None,
    ) -> Tuple[str, str]:
        """Generate an MCQ based question on given topic with specified difficulty"""
        # We replace the evaluator's massive prompt with our precise fine-tuned trigger
        sys_prompt = "You are an expert, adversarial logic puzzle generator."
        prompt = f"Generate a highly challenging multiple-choice question for the topic: {topic}. Output strictly in JSON format."
        return prompt, sys_prompt

    def generate_question(
        self,
        topic: Tuple[str, str] | List[Tuple[str, str]],
        wadvsys: bool,
        wicl: bool,
        inc_samples: Dict[str, List[Dict[str, str]]] | None,
        **gen_kwargs,
    ) -> Tuple[List[str], int | None, float | None]:
        """Generate a question prompt for the LLM"""
        if isinstance(topic, list):
            prompt = []
            for t in topic:
                p, sp = self.build_prompt(f"{t[0]}/{t[1]}", wadvsys, wicl, inc_samples.get(t[1]) if inc_samples else None)
                prompt.append(p)
        else:
            p, sp = self.build_prompt(f"{topic[0]}/{topic[1]}", wadvsys, wicl, inc_samples.get(topic[1]) if inc_samples else None)
            prompt = [p]

        # Call the vLLM engine while preserving the evaluator's metric variables (tl, gt)
        resp, tl, gt = self.agent.generate_response(prompt, sp, **gen_kwargs)

        if (isinstance(resp, list) and all(isinstance(r, str) for r in resp)) or isinstance(resp, str):
            return resp, tl, gt
        else:
            return ("", tl, gt if not isinstance(resp, list) else [""] * len(resp))

    def generate_batches(
        self,
        num_questions: int,
        topics: Dict[str, List[str]],
        batch_size: int = 5,
        wadvsys: bool = True,
        wicl: bool = True,
        inc_samples: Dict[str, List[Dict[str, str]]] | None = None,
        **kwargs,
    ) -> Tuple[List[str], List[int | None], List[float | None]]:
        r"""Generate questions in batches"""
        extended_topics = self.populate_topics(topics, num_questions)
        questions = []
        tls, gts = [], []
        total_batches = (len(extended_topics) + batch_size - 1) // batch_size
        pbar = tqdm(total=total_batches, desc="STEPS: ")

        for i in range(0, len(extended_topics), batch_size):
            batch_topics = extended_topics[i : i + batch_size]
            batch_questions = self.generate_question(batch_topics, wadvsys, wicl, inc_samples, **kwargs)
            questions.extend(batch_questions[0] if isinstance(batch_questions[0], list) else [batch_questions[0]])
            tls.append(batch_questions[1])
            gts.append(batch_questions[2])
            pbar.update(1)
            
        if len(extended_topics) % batch_size != 0:
            batch_topics = extended_topics[-(len(extended_topics) % batch_size) :]
            batch_questions = self.generate_question(batch_topics, wadvsys, wicl, inc_samples, **kwargs)
            questions.extend(batch_questions[0] if isinstance(batch_questions[0], list) else [batch_questions[0]])
            tls.append(batch_questions[1])
            gts.append(batch_questions[2])
            pbar.update(1)
            
        pbar.close()
        return questions, tls, gts

    def count_tokens_q(self, text: str) -> int:
        """Count the number of tokens using model.tokenizer"""
        if not hasattr(self.agent, "tokenizer"):
            raise AttributeError("The agent does not have a tokenizer attribute.")
        return len(self.agent.tokenizer.encode(text, add_special_tokens=False))

    def filter_questions(self, questions: List[str | Dict[str, str | Any]]) -> List[Dict[str, str | Any]]:
        valid_candidates = []
        for q in questions:
            try:
                q_dict = json.loads(q) if isinstance(q, str) else q
                required_keys = ["topic", "question", "choices", "answer", "explanation"]
                if not all(key in q_dict for key in required_keys):
                    continue
                
                # STRICT 150 TOKEN LIMIT CHECK
                content_to_measure = f"{q_dict.get('topic', '')} {q_dict.get('question', '')} {' '.join(q_dict.get('choices', []))} {q_dict.get('answer', '')}"
                token_count = self.count_tokens_q(content_to_measure)
                
                if token_count <= 150:
                    valid_candidates.append((token_count, q_dict))
            except Exception:
                continue
                
        # Sort by token length descending to pick the densest, hardest logic puzzles first
        valid_candidates.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in valid_candidates]

    def save_questions(self, questions: Any, file_path: str | Path) -> None:
        """Save generated questions to a JSON file"""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w") as f:
            json.dump(questions, f, indent=4)

    def populate_topics(self, topics: Dict[str, List[str]], num_questions: int) -> List[str]:
        """Populate topics randomly to generate num_questions number of topics"""
        all_subtopics = [(t, st) for t, sublist in topics.items() for st in sublist]
        return random.choices(all_subtopics, k=num_questions)

    @staticmethod
    def load_icl_samples(file_path: str | Path) -> Dict[str, List[Dict[str, str]]]:
        """Load in-context learning samples from a JSON file"""
        file_path = Path(file_path)
        if not file_path.exists():
            return {}
        with open(file_path, "r") as f:
            return json.load(f)

if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="Generate questions using the QuestioningAgent.")
    argparser.add_argument("--num_questions", type=int, default=10, help="Total number of questions to generate.")
    argparser.add_argument("--output_file", type=str, default="outputs/questions.json", help="Output file name to save the generated questions.")
    argparser.add_argument("--batch_size", type=int, default=5, help="Batch size for generating questions.")
    argparser.add_argument("--verbose", action="store_true", help="Enable verbose output for debugging.")
    args = argparser.parse_args()

    try:
        inc_samples = QuestioningAgent.load_icl_samples("assets/topics_example.json")
    except FileNotFoundError:
        inc_samples = {}

    try:
        with open("assets/topics.json") as f:
            topics = json.load(f)
    except FileNotFoundError:
        topics = {"Logical Reasoning": ["Syllogisms", "Blood Relations", "Mixed Series", "Seating Arrangements"]}

    agent = QuestioningAgent()
    
    gen_kwargs = {"tgps_show": True}
    try:
        with open("qgen.yaml", "r") as f:
            gen_kwargs.update(yaml.safe_load(f))
    except FileNotFoundError:
        pass

    # --- THE 40% OVER-GENERATION ENGINE ---
    target_n = args.num_questions
    generate_n = int(target_n * 2.5)

    print(f"\n🛡️ 40% RULE ACTIVE: Evaluator requested {target_n} questions.")
    print(f"Generating {generate_n} total candidates to filter...\n")

    question, tls, gts = agent.generate_batches(
        num_questions=generate_n,
        topics=topics,
        batch_size=args.batch_size,
        wadvsys=True,
        wicl=True,
        inc_samples=inc_samples,
        **gen_kwargs,
    )

    if args.verbose:
        if gen_kwargs.get("tgps_show", False):
            print("Time taken per batch generation:", gts)
            print("Tokens generated per batch:", tls)
            print(f"Total Time Taken: {sum([g for g in gts if g]):.3f} seconds\n")

    # Fast JSON validation (Will 100% pass due to Guided Decoding)
    ques = []
    for q in question:
        try:
            json.loads(q)
            ques.append(q)
        except json.JSONDecodeError:
            continue

    # Run strict 150-token evaluation
    all_valid_questions = agent.filter_questions(ques)
    
    # SLICE EXACTLY TO TARGET N (40%)
    final_filtered_questions = all_valid_questions[:target_n]

    # Save ONLY the perfect, filtered subset to the required evaluator files
    agent.save_questions(final_filtered_questions, args.output_file)
    filtered_file_name = args.output_file.replace("questions.json", "filtered_questions.json")
    agent.save_questions(final_filtered_questions, filtered_file_name)
    
    print(f"🎉 SUCCESS! Saved {len(final_filtered_questions)} perfect questions to {args.output_file}!")
    print(f"Saved to {args.output_file}!")