from __future__ import annotations
from dataclasses import dataclass

@dataclass
class GPTConfig:
    block_size: int = 64 
    vocab_size: int = 50257 
    n_layer: int = 2 
    n_head: int = 4 
    n_embd: int = 64 
    dropout: float = 0.0 
    use_bias: bool = True

    @classmethod
    def from_version(cls, version: str) -> GPTConfig:
        """Factory method to load standard GPT configs """
        configs = {
            "gpt2": {
                "block_size": 1024, 
                "vocab_size": 50257, 
                "n_layer": 12, 
                "n_head": 12, 
                "n_embd": 768, 
                "dropout": 0.1, 
                "use_bias": True
            },
            "gpt2-medium": {
                "block_size": 1024, 
                "vocab_size": 50257, 
                "n_layer": 24, 
                "n_head": 16, 
                "n_embd": 1024, 
                "dropout": 0.1, 
                "use_bias": True
            },
            "gpt2-large": {
                "block_size": 1024, 
                "vocab_size": 50257, 
                "n_layer": 36, 
                "n_head": 20, 
                "n_embd": 1280,
                "dropout": 0.1, 
                "use_bias": True
            },
            "gpt2-xl": {
                "block_size": 1024, 
                "vocab_size": 50257, 
                "n_layer": 48,
                "n_head": 25, 
                "n_embd": 1600, 
                "dropout": 0.1, 
                "use_bias": True
            },
        }

        if version not in configs:
            raise ValueError(f"Unknown GPT version: {version}. Choose from {list(configs.keys())}")

        return cls(**configs[version])

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be perfectly divisible by n_head ({self.n_head})"
            )