# SPDX-License-Identifier: AGPL-3.0-or-later
"""Create a tiny, real Q8_0 GGUF without downloading a checkpoint."""

from pathlib import Path

import gguf
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.convert_slow_tokenizer import bytes_to_unicode


def write_gguf(root: Path, filename: str = "tiny.gguf", seed: int = 9) -> None:
    torch.manual_seed(seed)
    root.mkdir(exist_ok=True)
    vocab = list(bytes_to_unicode().values()) + [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "ab",
    ]
    config = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=256,
        eos_token_id=256,
    )
    original = Qwen2ForCausalLM(config).eval()
    writer = gguf.GGUFWriter(root / filename, "qwen2")
    writer.add_name("heretic-tiny-qwen2-test")
    writer.add_context_length(512)
    writer.add_embedding_length(32)
    writer.add_block_count(2)
    writer.add_feed_forward_length(64)
    writer.add_head_count(4)
    writer.add_head_count_kv(2)
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    writer.add_rope_freq_base(10000.0)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(vocab)
    writer.add_token_types([1] * 256 + [3, 3, 3, 1])
    writer.add_token_merges(["a b"])
    writer.add_bos_token_id(256)
    writer.add_eos_token_id(256)
    writer.add_pad_token_id(256)
    writer.add_chat_template(
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2, 2)
    for name, tensor in original.state_dict().items():
        mapped = names.get_name(name, try_suffixes=(".weight", ".bias"))
        if mapped is None:
            raise ValueError(f"Unmapped {name}")
        value = tensor.detach().numpy().astype(np.float32)
        # Q8_0 provides a real quantized checkpoint, not only a file-container test.
        if value.ndim == 2:
            value = gguf.quantize(value, gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(mapped, value, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(mapped, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
