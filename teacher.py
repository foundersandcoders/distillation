import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from news import TOPICS, load

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TRAIN, TEST = 3000, 1000
INSTRUCTION = "Which topic is this news item about? Answer with one word: World, Sports, Business or Technology."

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
topic_tokens = [tokenizer.encode(topic, add_special_tokens=False)[0] for topic in TOPICS]
print(f"{MODEL} on {device}, {sum(w.numel() for w in model.parameters()):,} weights")


def ask(texts):
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for text in texts
    ]
    scores = []
    for start in range(0, len(prompts), 16):
        batch = tokenizer(prompts[start:start + 16], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            next_token = model(**batch).logits[:, -1]
        scores.append(next_token[:, topic_tokens].float().cpu())
        if start % 320 == 0:
            print(f"  {start} of {len(prompts)}")
    return torch.cat(scores)


news = load(TRAIN, TEST)
began = time.time()
answers = {name: ask(split["texts"]) for name, split in news.items()}
milliseconds = (time.time() - began) / (TRAIN + TEST) * 1000

right = (answers["test"].argmax(-1) == torch.tensor(news["test"]["labels"])).float().mean().item()
print(f"Qwen is right on {right:.1%} of the test items, at {milliseconds:.0f} ms an item")

Path(__file__).with_name("answers.json").write_text(json.dumps({
    "model": MODEL,
    "milliseconds_an_item": round(milliseconds),
    "train": [[round(score, 3) for score in row] for row in answers["train"].tolist()],
    "test": [[round(score, 3) for score in row] for row in answers["test"].tolist()],
}))
