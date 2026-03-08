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

        # convert story → tokens
        tokens = self.tokenizer.encode(story)

        # truncate if too long
        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len]

        # pad if too short
        if len(tokens) < self.max_len:
            tokens = tokens + [0] * (self.max_len - len(tokens))

        return np.array(tokens, dtype=np.int32)
    
def create_gpt_batch(batch_tokens):

    inputs = batch_tokens[:, :-1]
    targets = batch_tokens[:, 1:]

    return inputs, targets