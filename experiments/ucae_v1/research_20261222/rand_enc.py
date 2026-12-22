"""Control: the encoder keeps its random initial weights, only the decoder and the scale head are trained.
If the reconstruction error stays close to that of the trained encoder, the error at encoded nodes says little about what the encoder learned.
Same command line as ../train.py (the shared code is not changed):
    python rand_enc.py --olbc <folder> --recon --no_proc ... --out <new folder>
The query identity uses the same frozen name / state / tag vectors; mlp_q, the attention blocks and both output heads are trained."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import model

DEC = ("mlp_r", "mlp_q", "dec", "mlp_o", "mlp_s", "up", "gate_q")          # everything else belongs to the encoder
_init = model.UCAE.__init__

def init(self, *a, **k):
    _init(self, *a, **k)
    assert not self.use_proc, "encoder-decoder only"
    for n, p in self.named_parameters():
        p.requires_grad_(n.split(".")[0] in DEC)
    f = lambda g: sum(p.numel() for p in self.parameters() if p.requires_grad == g)
    print(f"random encoder: {f(False)} parameters frozen, {f(True)} trained", flush=True)

model.UCAE.__init__ = init

if __name__ == "__main__":
    import train
    train.main()
