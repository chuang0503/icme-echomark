import torch
import torch.nn as nn
import torchaudio.transforms as T
import torch.nn.functional as F

from speechbrain.nnet.activations import Swish

from acoustics.bands import octave, octave_low, octave_high
from scipy.signal import firwin
import numpy as np


from icecream import ic
ic.enable()

# --bandpass filters --
def get_bandpass_filters_linear(sr=16000, bp_kernel_size=255, num_filters=64, f_min=20.0, f_max=None, guard=20.0):
    if f_max is None:
        f_max = sr / 2.0 - guard

    assert bp_kernel_size % 2 == 1
    assert f_min > 0 and f_max < sr / 2.0
    assert f_min < f_max
    assert num_filters > 0

    edges = np.linspace(f_min, f_max, num_filters + 1)
    fir_torch = torch.zeros(num_filters, bp_kernel_size, dtype=torch.float32)

    for i in range(num_filters):
        low = edges[i]
        high = edges[i + 1]
        taps = firwin(
            bp_kernel_size,
            [low, high],
            window="hamming",
            fs=sr,
            pass_zero=False,
        )
        fir_torch[i, :] = torch.from_numpy(taps.astype(np.float32))

    return fir_torch, num_filters

class RIRGenerator(nn.Module):
    def __init__(
        self,
        input_dim=256,
        bp_kernel_size=255,
        sr=16000,
        early_rir_duration=0.02,
        rir_duration=1,
        num_filters=128,
        poly_order=8,                 # log-envelope polynomial order (>=1)
        high_order_scales=(0.05, 0.01) # scales for t^2, t^3,... (small -> mostly linear)
    ):
        super().__init__()

        self.sr = sr
        self.early_rir_duration = early_rir_duration
        self.early_rir_length = int(early_rir_duration * sr)

        self.rir_duration = rir_duration
        self.rir_length = int(rir_duration * sr)

        self.bp_kernel_size = bp_kernel_size
        self.bp_filter_weights, self.num_filters = get_bandpass_filters_linear(
            sr=sr,
            bp_kernel_size=bp_kernel_size,
            num_filters=num_filters,
        )

        assert poly_order >= 1
        self.poly_order = poly_order

        # high-order coeff scale: [t^2, t^3, ...]
        # if poly_order=3 -> need 2 scales for k=2,3; if shorter, repeat last
        scales = list(high_order_scales)
        need = max(0, poly_order - 1)  # number of coeffs for k>=2
        if need > 0:
            if len(scales) == 0:
                scales = [0.0]
            if len(scales) < need:
                scales = scales + [scales[-1]] * (need - len(scales))
        self.register_buffer("high_order_scales", torch.tensor(scales, dtype=torch.float32))

        # ---------- early reflection: emb -> (B, 1, rir_length) ----------
        self.early_mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            Swish(),

            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            Swish(),

            nn.Linear(input_dim, self.rir_length),
        )

        # ---------- bandpass filter bank for late noise shaping ----------
        self.filter = nn.Conv1d(
            1,
            self.num_filters,
            kernel_size=bp_kernel_size,
            stride=1,
            padding="same",
            groups=1,
            bias=False,
        )
        self.filter.weight.data = self.bp_filter_weights.unsqueeze(1)
        self.filter.weight.requires_grad = True

        # ---------- shared embedding network ----------
        self.emb_net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GroupNorm(8, input_dim),
            Swish(),

            nn.Linear(input_dim, input_dim),
            nn.GroupNorm(8, input_dim),
            Swish(),

            nn.Linear(input_dim, 512),
            nn.GroupNorm(8, 512),
            Swish(),
        )

        # -------- params --------
        # per-band polynomial coeffs for log-envelope:
        #   log_env_f(t) = c0_f + c1_f * t + c2_f * t^2 + ... + cK_f * t^K
        # size = F * (K+1)
        self.param_dim_poly = self.num_filters * (self.poly_order + 1)

        # energy ratio (early vs late), size=1
        self.param_dim_energy = 1

        total_param_dim = self.param_dim_poly + self.param_dim_energy
        self.param_proj = nn.Linear(512, total_param_dim)

    def _build_envelope(self, poly_raw, t_norm):
        """
        poly_raw: (B, F, K+1) unconstrained
        t_norm:   (T_tail,) in [0,1]
        return envelope: (B, F, T_tail), positive
        """
        B, Filt, K1 = poly_raw.shape
        K = K1 - 1
        assert K == self.poly_order

        # constrain:
        # c1: force negative slope (overall decaying trend)
        c0 = poly_raw[:, :, 0]
        c1 = -F.softplus(poly_raw[:, :, 1])

        coeffs = [c0, c1]

        # higher orders: very small, bounded by tanh
        # k=2..K
        for k in range(2, K + 1):
            scale = self.high_order_scales[k - 2] if (k - 2) < len(self.high_order_scales) else self.high_order_scales[-1]
            coeffs.append(scale * torch.tanh(poly_raw[:, :, k]))

        coeffs = torch.stack(coeffs, dim=-1)  # (B, F, K+1)

        # polynomial on normalized time
        # t_pows: (K+1, T_tail)
        t_pows = torch.stack([t_norm ** p for p in range(K + 1)], dim=0)  # (K+1, T_tail)
        log_env = torch.einsum("bfk,kt->bft", coeffs, t_pows)

        # avoid blow-up / nan
        log_env = torch.clamp(log_env, min=-20.0, max=6.0)
        return torch.exp(log_env)

    def forward(self, rir_emb):
        """
        rir_emb: (B, input_dim)
        """
        B, Din = rir_emb.shape

        # ---------- early RIR ----------
        early_full = self.early_mlp(rir_emb)           # (B, rir_length)
        out = early_full.view(B, 1, self.rir_length)   # (B, 1, T)
        T = out.shape[-1]
        assert T == self.rir_length

        rir = torch.zeros_like(out)
        early = out[:, :, :self.early_rir_length]      # (B,1,early_len)
        early[:,:,0] = 1.0 # direct path
        # ---------- params ----------
        emb = self.emb_net(rir_emb)                    # (B,512)
        params = self.param_proj(emb)                  # (B, F*(K+1)+1)

        poly_raw = params[:, :self.param_dim_poly].view(
            B, self.num_filters, self.poly_order + 1
        )                                              # (B,F,K+1)

        # ---------- late envelope ----------
        T_tail = T - self.early_rir_length
        # normalized time in [0,1] (helps keep polynomial stable)
        t_norm = torch.linspace(0.0, 1.0, T_tail, device=out.device)

        envelope = self._build_envelope(poly_raw, t_norm)    # (B,F,T_tail)
        # envelope = torch.exp(envelope)

        # ---------- noise shaping ----------
        noise = torch.randn(B, 1, T_tail, device=out.device).detach() # (B,1,T_tail)
        filtered_noise = self.filter(noise)                  # (B,F,T_tail)

        # ---------- combine envelope + filtered noise ----------
        late_reverb_freq = envelope * filtered_noise         # (B,F,T_tail)
        late_reverb = late_reverb_freq.sum(dim=1, keepdim=True)  # (B,1,T_tail)

        # superpose
        rir[:, :, :self.early_rir_length] += early
        rir[:, :, self.early_rir_length:] += late_reverb

        return rir, envelope, late_reverb_freq

    def get_learned_filter(self):
        return self.filter



