"""Check that the encoder handles more than 65,535 nodes in one call (CUDA grid limit of SDPA), forward + backward."""
import torch
from model import UCAE

torch.manual_seed(0)
m = UCAE(21, use_proc=False, n_states=4).cuda()
for B, N, K in [(1, 70000, 15), (8, 15074, 5)]:
    b = dict(x=torch.rand(B, N, 3, device="cuda"), node_valid=torch.ones(B, N, dtype=torch.bool, device="cuda"),
             vals=torch.randn(B, N, K, device="cuda"), bmask=torch.rand(B, N, K, device="cuda") > 0.2,
             log_s=torch.zeros(B, K, device="cuda"), zeta=torch.zeros(B, K, device="cuda"),
             names=torch.randint(0, 21, (B, K), device="cuda"), states=torch.randint(0, 4, (B, K), device="cuda"),
             tags=torch.randn(B, K, 64, device="cuda"), enc_tag=torch.ones(B, K, dtype=torch.bool, device="cuda"),
             logL=torch.zeros(B, device="cuda"))
    with torch.autocast("cuda", dtype=torch.float16):
        h = m.encode(b)
    h.float().pow(2).mean().backward()
    torch.cuda.synchronize()
    print(f"B={B} N={N} K={K}: {B * N} sequences OK, H {tuple(h.shape)}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
          flush=True)
    m.zero_grad(set_to_none=True)
