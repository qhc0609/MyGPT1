import os
from tokenizer import CharTokenizer


PROJECT = "/kaggle/working/MyGPT1"

# 读取训练语料
corpus_path = f"{PROJECT}/data/raw/train.txt"

with open(
    corpus_path,
    "r",
    encoding="utf-8"
) as f:

    text = f.read()


# 创建 Tokenizer
tokenizer = CharTokenizer()

# 建立词表
vocab_size = tokenizer.build_vocab(text)

print("Vocabulary Size:", vocab_size)

print("Character to ID:")

for char, idx in tokenizer.stoi.items():

    print(repr(char), "->", idx)


# 保存词表
vocab_path = f"{PROJECT}/data/processed/vocab.json"

tokenizer.save_vocab(vocab_path)

print("Vocabulary build completed!")
