import torch.nn as nn

from speechbrain.lobes.models.transformer import Conformer
from speechbrain.nnet.activations import Swish
from speechbrain.nnet.attention import RelPosEncXL
from speechbrain.nnet.pooling import AttentionPooling

# ─────────────────── Encoder ───────────────────
class ConformerEncoder(nn.Module):
    """
    Conformer encoder
    """
    def __init__(self, input_dim=513, d_model=256, d_ffn=1024, nhead=4, num_layers=12, kernel_size=31, dropout=0.1):
        super(ConformerEncoder, self).__init__()

        # input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            Swish()
        )

        # encoder
        self.encoder = Conformer.ConformerEncoder(
            d_model=d_model,
            d_ffn=d_ffn,
            nhead=nhead,
            num_layers=num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
        )

        self.pos_enc = RelPosEncXL(d_model)


        self.pool = AttentionPooling(input_dim=d_model)

    def forward(self, x_spec, return_all=False):
        # projection
        x_spec_t = x_spec.transpose(1, 2) # (batch, n_time, n_freq)

        # conformer input
        out = self.input_proj(x_spec_t) # （batch, time, feat)
        pos_embs = self.pos_enc(out)
        out, _ = self.encoder(out, pos_embs=pos_embs)

        emb = self.pool(out) # (B, hidden)
        if return_all:
            return emb, out
        else:
            return emb