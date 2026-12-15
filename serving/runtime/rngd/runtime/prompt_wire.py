class PromptDecoder:
    def __init__(self):
        self.generation = 0
        self.base = []

    def decode(self, payload):
        if isinstance(payload, list):
            return payload
        if "set" in payload:
            if payload["set"] != self.generation + 1:
                raise ValueError("invalid prompt dictionary generation")
            self.base = payload["base"]
            self.generation = payload["set"]
            return self.base + payload["tail"]
        length = payload["length"]
        if not self.generation or payload["use"] != self.generation or not 0 < length <= len(self.base):
            raise ValueError("invalid shared prompt reference")
        prompt = self.base[:length]
        prompt.extend(payload["tail"])
        return prompt
