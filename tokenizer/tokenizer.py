import json
import os


class CharTokenizer:

    def __init__(self):

        self.special_tokens = [
            "<PAD>",
            "<UNK>",
            "<BOS>",
            "<EOS>"
        ]

        self.stoi = {}
        self.itos = {}

        self.vocab_size = 0

    def build_vocab(self, text):

        # 提取所有不同字符并排序
        chars = sorted(set(text))

        # 特殊 Token 放在词表前面
        vocab = self.special_tokens + chars

        # 字符映射为 Token ID
        self.stoi = {
            token: idx
            for idx, token in enumerate(vocab)
        }

        # Token ID 映射为字符
        self.itos = {
            idx: token
            for token, idx in self.stoi.items()
        }

        self.vocab_size = len(self.stoi)

        return self.vocab_size

    def encode(self, text):

        # 字符串转换为 Token ID
        ids = []

        for char in text:

            token_id = self.stoi.get(
                char,
                self.stoi["<UNK>"]
            )

            ids.append(token_id)

        return ids

    def decode(self, ids):

        # Token ID 转换为字符串
        tokens = []

        for token_id in ids:

            token = self.itos.get(
                int(token_id),
                "<UNK>"
            )

            if token in self.special_tokens:
                continue

            tokens.append(token)

        return "".join(tokens)

    def save_vocab(self, path):

        data = {
            "stoi": self.stoi,
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens
        }

        os.makedirs(
            os.path.dirname(path) or ".",
            exist_ok=True
        )

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                ensure_ascii=False,
                indent=4
            )

        print("Vocabulary saved:", path)

    def load_vocab(self, path):

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        self.stoi = data["stoi"]

        self.itos = {
            int(idx): token
            for token, idx in self.stoi.items()
        }

        self.vocab_size = data["vocab_size"]

        self.special_tokens = data["special_tokens"]

        print("Vocabulary loaded:", path)
