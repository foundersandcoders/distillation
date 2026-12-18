# Distillation

This repository distils Qwen into a model with a single layer.
Qwen sorts news items into four topics, and the single layer is trained from Qwen's answers to do the same job.

## Setup

```bash
git clone https://github.com/foundersandcoders/distillation.git
cd distillation
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets
```

## Run Qwen

```bash
python teacher.py
```

This downloads Qwen2.5-0.5B and 4,000 news items from the AG News dataset, and asks Qwen which topic each news item is about.
For each item, `teacher.py` reads the score Qwen gives to each of the four topic words as its next word.
It writes the four scores to `answers.json`.

To run it on fewer items, change `TRAIN` and `TEST` at the top of the file.

The repository already has an `answers.json` from an earlier run, so `student.py` also works if you skip this step.

## Train the student

```bash
python student.py
```

This trains four students and prints how many of the 1,000 test items each one gets right.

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
`student.py` subtracts each topic's average score from Qwen's scores before it uses them.

## Stretch goal

Run experiments of your own.
In `student.py` you can change `TEMPERATURE`, `VOCABULARY` and `HUMAN_LABELS`.
In `teacher.py` you can change `MODEL` and `INSTRUCTION`, and `Qwen/Qwen2.5-1.5B-Instruct` is the next size up.

How many human labels does the student need to do as well as it does from Qwen's answers?
