import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Test the same Skylight checkout the jobs use (QUAROT_SKYLIGHT_ROOT), else the
# sibling ../skylight-research.
SKYLIGHT_ROOT = Path(
    os.environ.get("QUAROT_SKYLIGHT_ROOT", ROOT.parent / "skylight-research")
).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SKYLIGHT_ROOT))
print(f"Skylight under test: {SKYLIGHT_ROOT}")


@pytest.fixture
def tiny_model():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(42)
    # Nonstandard projection width + GQA reproduce the critical Qwen3-4B shape
    # distinction: head_dim != hidden_size // num_attention_heads.
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=1024,
        attention_bias=False,
        eos_token_id=127,
        pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(config).eval()
