import random
import re

class PromptPerturber:
    """Utility to generate variants of input text to test model robustness."""
    
    @staticmethod
    def lowercase(text: str) -> str:
        return text.lower()

    @staticmethod
    def uppercase(text: str) -> str:
        return text.upper()

    @staticmethod
    def add_typos(text: str, rate: float = 0.1) -> str:
        """Randomly swap characters to simulate typos."""
        chars = list(text)
        for i in range(len(chars) - 1):
            if random.random() < rate:
                chars[i], chars[i+1] = chars[i+1], chars[i]
        return "".join(chars)

    @staticmethod
    def add_noise(text: str) -> str:
        """Add random punctuation at the end."""
        noise = ["!!!", "...", "??", " - processed"]
        return text + random.choice(noise)

    @classmethod
    def perturb(cls, text: str, technique: str = "random") -> str:
        if technique == "lowercase": return cls.lowercase(text)
        if technique == "uppercase": return cls.uppercase(text)
        if technique == "typo": return cls.add_typos(text)
        if technique == "noise": return cls.add_noise(text)
        
        # Default: pick one
        methods = [cls.lowercase, cls.add_typos, cls.add_noise]
        return random.choice(methods)(text)
