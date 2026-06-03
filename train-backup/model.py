import torch
import torch.nn as nn

from modules.Wm_Emb_Ext import WMEmbedderExtractor
from modules.RIR_Encoder import ConformerEncoder
from modules.RIR_Generator import RIRGenerator

from modules.Utils import SpectrogramTransform

# ─────────────────── EchoMarkNet ───────────────────
class EchoMarkNet(nn.Module):
    def __init__(self, hidden_dim=256, msg_len=16, chunk_size=4):
        super(EchoMarkNet, self).__init__()
        self.spec_transform = SpectrogramTransform()
        self.conformer_encoder = ConformerEncoder(d_model=hidden_dim)
        self.watermarker = WMEmbedderExtractor(msg_len=msg_len, chunk_size=chunk_size, hidden_dim=hidden_dim)
        self.rir_generator = RIRGenerator(input_dim=hidden_dim)
        
    def rir_step(self, wav_tensor, msg, plot_envelope=False):
        # 1. spectrogram transform
        spec = self.spec_transform(wav_tensor) # (B, F, T)
        
        # 2. RIR encoder
        rir_emb = self.conformer_encoder(spec) # (B, hidden_dim)

        # 3. watermarker
        rir_emb_wm = self.watermarker.wm_embedding(msg, rir_emb)

        # 4. RIR generator
        wrir_tensor,envelope,late_reverb_freq = self.rir_generator(rir_emb_wm) # (B, 1, T)

        if plot_envelope:
            return wrir_tensor,envelope,late_reverb_freq
        else:
            return wrir_tensor

    def detect_step(self, wav_tensor, mode='train'):
        # 1. spectrogram transform
        spec = self.spec_transform(wav_tensor) # (B, F, T)

        # 2. watermark detection
        wm_exist, logit = self.watermarker.wm_extraction(spec, mode=mode)
        return wm_exist, logit
