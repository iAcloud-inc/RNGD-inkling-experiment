"""Encode repeated full prompt pages on the ordered SDK worker socket."""


class PromptEncoder:
    def __init__(self, page_size):
        self.page_size = page_size
        self.base = []
        self.generation = 0

    def encode(self, tokens):
        # Always keep the last input in the literal suffix, as the KV cache does.
        boundary = (len(tokens) - 1) // self.page_size * self.page_size
        if boundary < self.page_size:
            return tokens
        common = min(boundary, len(self.base))
        reference = self.base if common == len(self.base) else self.base[:common]
        if common and tokens[:common] == reference:
            return {"use": self.generation, "length": common, "tail": tokens[common:]}
        if boundary < len(self.base):
            return tokens
        self.generation += 1
        self.base = tokens[:boundary]
        return {"set": self.generation, "base": self.base, "tail": tokens[boundary:]}
