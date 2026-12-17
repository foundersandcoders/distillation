# Distillation

Qwen, a small open language model, sorts news items into four topics, and a model about 25,000 times smaller learns the same job from Qwen's answers.

This is the laptop exercise for the Distillation workshop at Founders and Coders.

## What you need

Python, and about 1 GB of disk if you run Qwen yourself.

Qwen's answers to 4,000 news items are already in `answers.json`, so you can train the student without running Qwen.

## Setup

```bash
git clone https://github.com/foundersandcoders/distillation.git
cd distillation
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets
```

## Train the student

```bash
python student.py
```

The first run downloads the news items, which come from the AG News dataset.
It then trains four students, which takes a few seconds, and prints how many of the 1,000 test items each one gets right.

```text
3,000 news items to learn from, 1,000 to test on

Qwen, as asked                     63.7%
Qwen, with its lean corrected      82.3%
student, Qwen's top answers        79.0%
student, Qwen's probabilities      80.4%
student, 3,000 human labels        83.2%
student, 100 human labels          60.0%

Qwen:    81 ms an item
student: 0.8 microseconds an item, 20,004 weights
```

The student is a single layer.
Its input is a list of which of the 5,000 most common words appear in the news item, and its output is four scores, one for each topic.

Qwen answers Business too often.
`student.py` subtracts each topic's average score from Qwen's answers before it uses them, which needs no labels.

## Run Qwen yourself

```bash
python teacher.py
```

This downloads Qwen2.5-0.5B, asks it about each news item and writes its answers to `answers.json`.
On an M2 MacBook it takes about five minutes.

For each item, `teacher.py` reads the score Qwen gives to each of the four topic words as its next word.
So one answer holds a score for every topic, and the student can learn from all four.

To run it on fewer items, change `TRAIN` and `TEST` at the top of the file.

## Stretch goal

Run experiments of your own.
In `student.py` you can change `TEMPERATURE`, `VOCABULARY` and `HUMAN_LABELS`.
In `teacher.py` you can change `MODEL` and `INSTRUCTION`, and `Qwen/Qwen2.5-1.5B-Instruct` is the next size up.

How many human labels does the student need to do as well as it does from Qwen's answers?
