import os
import sys
import json
import torch


PROJECT = "/kaggle/working/MyGPT1"

if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

from tokenizer import CharTokenizer


RAW_PATH = f"{PROJECT}/data/raw/train.txt"

OUTPUT_DIR = f"{PROJECT}/data/processed"


def clean_text(text):

    text = text.replace("\ufeff", "")

    text = text.replace("\r\n", "\n")

    text = text.replace("\r", "\n")

    return text.strip()


def split_dataset(text, train_ratio=0.9):

    split_index = int(
        len(text) * train_ratio
    )

    train_text = text[:split_index]

    val_text = text[split_index:]

    return train_text, val_text


def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # 1. read raw text
    with open(
        RAW_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        raw_text = f.read()

    # 2. clean text
    text = clean_text(raw_text)

    if len(text) < 2:
        raise ValueError(
            "Training corpus is too small."
        )

    # 3. split dataset
    train_text, val_text = split_dataset(text)

    if not train_text or not val_text:
        raise ValueError(
            "Train or validation dataset is empty."
        )

    # 4. create tokenizer
    tokenizer = CharTokenizer()

    vocab_size = tokenizer.build_vocab(
        train_text
    )

    # 5. save vocab
    tokenizer.save_vocab(
        f"{OUTPUT_DIR}/vocab.json"
    )

    # 6. encode
    train_ids = tokenizer.encode(
        train_text
    )

    val_ids = tokenizer.encode(
        val_text
    )

    # 7. convert to Tensor
    train_data = torch.tensor(
        train_ids,
        dtype=torch.long
    )

    val_data = torch.tensor(
        val_ids,
        dtype=torch.long
    )

    # 8. save text
    with open(
        f"{OUTPUT_DIR}/train.txt",
        "w",
        encoding="utf-8"
    ) as f:

        f.write(train_text)

    with open(
        f"{OUTPUT_DIR}/val.txt",
        "w",
        encoding="utf-8"
    ) as f:

        f.write(val_text)

    # 9. save Tensor
    torch.save(
        train_data,
        f"{OUTPUT_DIR}/train_ids.pt"
    )

    torch.save(
        val_data,
        f"{OUTPUT_DIR}/val_ids.pt"
    )

    # 10. report
    data_info = {

        "project": "MyGPT1",

        "tokenizer": "Character-level",

        "train_ratio": 0.9,

        "raw_characters": len(text),

        "train_tokens": len(train_ids),

        "val_tokens": len(val_ids),

        "vocab_size": vocab_size,

        "unk_id": tokenizer.stoi["<UNK>"],

        "train_unk_count": train_ids.count(
            tokenizer.stoi["<UNK>"]
        ),

        "val_unk_count": val_ids.count(
            tokenizer.stoi["<UNK>"]
        )
    }

    with open(
        f"{OUTPUT_DIR}/data_info.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data_info,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("========== MyGPT1 Dataset ==========")

    print("Vocabulary Size:", vocab_size)

    print("Train Tokens:", len(train_ids))

    print("Validation Tokens:", len(val_ids))

    print("Train UNK:", data_info["train_unk_count"])

    print("Validation UNK:", data_info["val_unk_count"])

    print("Dataset Preparation: PASS")

    print("====================================")


if __name__ == "__main__":

    main()
