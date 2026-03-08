import tiktoken


class GPT2Tokenizer:

    def __init__(self):
        self.tokenizer = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.tokenizer.n_vocab

        # special token used by GPT2
        self.eot_token = self.tokenizer.encode(
            "<|endoftext|>",
            allowed_special={"<|endoftext|>"}
        )[0]

    def encode(self, text):
        return self.tokenizer.encode(
            text,
            allowed_special={"<|endoftext|>"}
        )

    def decode(self, tokens):
        return self.tokenizer.decode(tokens)