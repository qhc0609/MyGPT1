import sys

PROJECT = "/kaggle/working/MyGPT1"

if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

from tokenizer import CharTokenizer


def test_encode_decode():

    text = "你好，MyGPT1"

    tokenizer = CharTokenizer()

    tokenizer.build_vocab(text)

    ids = tokenizer.encode(text)

    decoded = tokenizer.decode(ids)

    assert decoded == text

    print("Encode Decode: PASS")


def test_unknown_character():

    tokenizer = CharTokenizer()

    tokenizer.build_vocab("你好")

    ids = tokenizer.encode("你好吗")

    unk_id = tokenizer.stoi["<UNK>"]

    assert unk_id in ids

    print("Unknown Character: PASS")


def test_vocab_size():

    tokenizer = CharTokenizer()

    tokenizer.build_vocab("你好你好")

    assert tokenizer.vocab_size > 0

    print("Vocabulary Size: PASS")


if __name__ == "__main__":

    test_encode_decode()

    test_unknown_character()

    test_vocab_size()

    print("All Tokenizer Tests Passed!")
