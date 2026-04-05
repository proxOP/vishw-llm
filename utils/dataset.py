import numpy as np


class StoryDataset:

    def __init__(self, stories, tokenizer, max_len=128):
        self.stories = stories
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.stories)

    def __getitem__(self, idx):

        story = self.stories[idx]
        tokens = self.tokenizer.encode(story)

        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len]

        if len(tokens) < self.max_len:
            pad_count = self.max_len - len(tokens)
            tokens = tokens + [self.tokenizer.eot_token] * pad_count

        return np.array(tokens, dtype=np.int32)


def create_gpt_batch(batch_tokens):

    inputs = batch_tokens[:, :-1]
    targets = batch_tokens[:, 1:]

    return inputs, targets
