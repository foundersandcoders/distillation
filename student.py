import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from news import load

TEMPERATURE = 0.5
VOCABULARY = 5000
HUMAN_LABELS = 100

saved = json.loads(Path(__file__).with_name("answers.json").read_text())
qwen, qwen_test = torch.tensor(saved["train"]), torch.tensor(saved["test"])
news = load(len(qwen), len(qwen_test))
labels, test_labels = torch.tensor(news["train"]["labels"]), torch.tensor(news["test"]["labels"])

words = lambda text: re.findall(r"[a-z]+", text.lower())
counts = Counter(word for text in news["train"]["texts"] for word in words(text))
position = {word: i for i, (word, _) in enumerate(counts.most_common(VOCABULARY))}


def word_bag(texts):
    bag = torch.zeros(len(texts), VOCABULARY)
    for row, text in enumerate(texts):
        for word in words(text):
            if word in position:
                bag[row, position[word]] = 1
    return bag


items, test_items = word_bag(news["train"]["texts"]), word_bag(news["test"]["texts"])

average = qwen.mean(0)
corrected, corrected_test = qwen - average, qwen_test - average


def train(items, targets, loss_fn):
    student = nn.Linear(VOCABULARY, 4)
    optimiser = torch.optim.Adam(student.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(300):
        loss = loss_fn(student(items), targets)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return student


def match_teacher(logits, teacher_logits):
    student = F.log_softmax(logits / TEMPERATURE, dim=-1)
    teacher = F.softmax(teacher_logits / TEMPERATURE, dim=-1)
    return TEMPERATURE**2 * F.kl_div(student, teacher, reduction="batchmean")


def right(guesses):
    return (guesses == test_labels).float().mean().item()


torch.manual_seed(0)
few = torch.randperm(len(items))[:HUMAN_LABELS]
students = {
    "student, Qwen's top answers": train(items, corrected.argmax(-1), F.cross_entropy),
    "student, Qwen's probabilities": train(items, corrected, match_teacher),
    f"student, {len(items):,} human labels": train(items, labels, F.cross_entropy),
    f"student, {HUMAN_LABELS} human labels": train(items[few], labels[few], F.cross_entropy),
}

print(f"{len(items):,} news items to learn from, {len(test_items):,} to test on\n")
print(f"{'Qwen, as asked':34s} {right(qwen_test.argmax(-1)):.1%}")
print(f"{'Qwen, averages subtracted':34s} {right(corrected_test.argmax(-1)):.1%}")
for name, student in students.items():
    print(f"{name:34s} {right(student(test_items).argmax(-1)):.1%}")

student = students["student, Qwen's top answers"]
began = time.time()
with torch.no_grad():
    for _ in range(100):
        student(test_items)
microseconds = (time.time() - began) / 100 / len(test_items) * 1e6
print(f"\nQwen:    {saved['milliseconds_an_item']} ms an item")
print(f"student: {microseconds:.1f} microseconds an item, {sum(w.numel() for w in student.parameters()):,} weights")
