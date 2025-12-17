# FlashAttention Implementation in Triton

A memory-efficient implementation of FlashAttention using [Triton](https://github.com/openai/triton), a GPU kernel programming language.

## Overview

This implementation computes the standard scaled dot-product attention:

```
Attention(Q, K, V) = softmax(QK^T / √d) V
```

However, unlike naive implementations that materialize the full attention matrix (which has O(N²) memory complexity), FlashAttention uses:

- **Tiling**: Processes attention in blocks to fit within GPU SRAM
- **Online Softmax**: Computes softmax incrementally using running statistics
- **Kernel Fusion**: Fuses multiple operations into a single kernel to reduce memory traffic

This results in significantly lower memory usage and better performance, especially for long sequences.

## Features

- Memory-efficient attention computation
- Implemented in Triton for high performance
- Supports batched multi-head attention
- Uses FP16 precision for efficiency

## Requirements

- Python 3.8+
- PyTorch
- Triton
- CUDA-capable GPU

## Installation

```bash
pip install torch triton
```

## Usage

```python
import torch
from flash_attention import flash_attention_forward

# Create input tensors
batch_size, num_heads, seq_len, head_dim = 2, 8, 1024, 64
Q = torch.randn(batch_size, num_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
K = torch.randn(batch_size, num_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)
V = torch.randn(batch_size, num_heads, seq_len, head_dim, device="cuda", dtype=torch.float16)

# Compute attention
output = flash_attention_forward(Q, K, V)
```

## Example

Run the example script to test the implementation:

```bash
python example.py
```

## Implementation Details

The kernel uses:
- **Block sizes**: BLOCK_M=128, BLOCK_N=128 (tunable)
- **Online softmax**: Maintains running max and sum for numerical stability
- **Tiling strategy**: Processes queries in blocks of BLOCK_M and keys/values in blocks of BLOCK_N

## References

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) - Tri Dao et al.
- [Triton Documentation](https://triton-lang.org/)

## License

MIT License
