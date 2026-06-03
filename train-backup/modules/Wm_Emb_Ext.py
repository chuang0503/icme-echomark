import torch
import torch.nn as nn
import torch.nn.functional as F
from speechbrain.nnet.activations import Swish
import torchaudio.transforms as T


from .RIR_Encoder import ConformerEncoder


# ------------------- watermarking -------------------
class WMEmbedderExtractor(nn.Module):
    def __init__(self, msg_len=8, chunk_size=4, hidden_dim=256):
        super(WMEmbedderExtractor, self).__init__()
        assert msg_len % chunk_size == 0, "msg_len must be divisible by chunk_size"
        self.chunk_size = chunk_size
        self.msg_len = msg_len
        self.weight = 2** torch.arange(chunk_size-1, -1, -1)
        self.chunk_codebook = nn.Embedding(2**chunk_size, hidden_dim)
        # embedder

        self.embedder = nn.Sequential(
            nn.Linear(hidden_dim * ((msg_len // chunk_size) + 1), hidden_dim),
            nn.LayerNorm(hidden_dim),
            Swish(),
        )

       # extractor
        # input projection
        self.encoder = ConformerEncoder(input_dim=513, d_model=hidden_dim, d_ffn=1024, nhead=4, num_layers=12, kernel_size=31, dropout=0.1)
        self.extractor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            Swish(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, msg_len+1) # +1 for non-watermarked
        )
    
    def msg_to_chunk_idx(self, msg):
        # message to token (B, msg_len) => (B, num_chunks)
        B, _ = msg.shape
        w = self.weight.to(msg.device)
        msg_chunk = msg.reshape(B, self.msg_len // self.chunk_size, self.chunk_size)
        msg_token_idx = (msg_chunk * w).sum(dim=2).long()
        return msg_token_idx
      
    def wm_embedding(self, msg, emb):
        B, _ = msg.shape
        chunk_idx = self.msg_to_chunk_idx(msg) # (B, num_chunks)
        chunk_emb = self.chunk_codebook(chunk_idx) # (B, num_chunks, hidden_dim)
        # fuze 
        fused_emb = torch.cat([emb, chunk_emb.reshape(B, -1)], dim=-1) # (B, hidden_dim * (num_chunks + 1))
        emb = self.embedder(fused_emb) # (B, hidden_dim)
        # emb = F.normalize(emb, dim=-1, p=2)
        return emb

    def wm_extraction(self, reverb_spec, mode='train'):
        emb = self.encoder(reverb_spec)
        tmp = self.extractor(emb) # (B, msg_len)
        pred_logit = tmp[:, :-1] # (B, msg_len)
        wm_exist = tmp[:, -1] # (B, )
        if mode == 'train':
            wm_exist, out = wm_exist, pred_logit
        elif mode == 'test':
            wm_exist = (wm_exist>0.0).float()
            out = (pred_logit>0.0).float() # (B, msg_len)
        else:
            raise ValueError(f"Invalid mode: {mode}")
        return wm_exist, out
