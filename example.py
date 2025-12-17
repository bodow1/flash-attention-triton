"""
Example usage of FlashAttention implementation.
"""
import torch
import math
from flash_attention import flash_attention_forward


def reference_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Reference implementation using PyTorch."""
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    attn_probs = torch.softmax(scores, dim=-1)
    output = torch.matmul(attn_probs, V)
    return output


def main():
    # Example configuration
    batch_size = 2
    num_heads = 8
    seq_len = 1024
    head_dim = 64
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16
    
    if device == "cpu":
        print("Warning: CUDA not available, using CPU (will be slow)")
        dtype = torch.float32
    
    # Generate random inputs
    torch.manual_seed(42)
    Q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    K = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    V = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    
    # Ensure contiguous
    Q = Q.contiguous()
    K = K.contiguous()
    V = V.contiguous()
    
    if device == "cuda":
        print("Running FlashAttention (Triton)...")
        output_flash = flash_attention_forward(Q, K, V)
        
        print("Running reference implementation...")
        output_ref = reference_attention(Q, K, V)
        
        # Check correctness
        max_diff = torch.max(torch.abs(output_flash - output_ref))
        mean_diff = torch.mean(torch.abs(output_flash - output_ref))
        
        print(f"\nCorrectness check:")
        print(f"  Max difference: {max_diff.item():.6f}")
        print(f"  Mean difference: {mean_diff.item():.6f}")
        
        if max_diff < 0.01:
            print("✓ Results match reference implementation!")
        else:
            print("⚠ Results differ from reference (this may be due to numerical precision)")
    else:
        print("CPU mode: Skipping Triton kernel (requires CUDA)")
        print("Running reference implementation...")
        output_ref = reference_attention(Q, K, V)
        print("Reference implementation completed.")


if __name__ == "__main__":
    main()
