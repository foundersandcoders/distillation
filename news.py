from datasets import load_dataset

TOPICS = ["World", "Sports", "Business", "Technology"]


def load(train, test):
    news = load_dataset("fancyzhx/ag_news")
    rows = {
        "train": news["train"].shuffle(seed=0).select(range(train)),
        "test": news["test"].shuffle(seed=0).select(range(test)),
    }
    return {
        name: {"texts": [" ".join(text.split()[:60]) for text in split["text"]], "labels": split["label"]}
        for name, split in rows.items()
    }
