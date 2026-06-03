import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T


class SpectrogramTransform(nn.Module):
    """
    Convert waveform to complex spectrogram
    """
    def __init__(self, n_fft=1024, win_length=1024, hop_length=256):
        super(SpectrogramTransform, self).__init__()
        self.spec_transform = T.Spectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            power=1, # magnitude spectrogram
            normalized=False,
        )
    
    def log_compression(self, x_spec):
        log_spec = torch.log(torch.clamp(x_spec, min=1e-8))
        return log_spec
    
    def forward(self, x): # (batch, channels, time)
        # remove channel dimension
        if x.dim() == 3 and x.size(1) == 1:
          x = x.squeeze(1)
        spec = self.spec_transform(x) #(batch, n_freq, n_time)
        spec = self.log_compression(spec)
        return spec

def mix_audio_rir(audio, rir):
    """
    Mix audio and rir
    """
    rs = torchaudio.functional.fftconvolve(audio, rir, mode='full')
    rs = rs[..., :audio.size(-1)]
    return rs

def remix_audio_rir(audio, wrir, msg, rs):
    """
    Create a mixed batch of watermarked and non-watermarked samples.
    First B//2: watermarked (convolved with wrir), rest: non-watermarked (original rs)
    Returns shuffled to prevent positional pattern learning.
    """
    B, T = audio.shape[0], audio.shape[-1]
    wrir_idx, audio_idx = torch.randperm(B)[:B//2], torch.randperm(B)[:B//2]
    w_rs = torchaudio.functional.fftconvolve(audio[audio_idx], wrir[wrir_idx], mode='full')
    w_rs = w_rs[..., :T]

    # Clone to avoid in-place modification of inputs
    rs_out = rs.clone()
    msg_out = msg.clone()
    
    rs_out[:B//2,...] = w_rs
    msg_out[:B//2] = msg[wrir_idx]  # Match msg to the wrir used
    wm_exist = torch.zeros(B, dtype=torch.float, device=msg.device)
    wm_exist[:B//2] = 1

    # Shuffle to prevent model from learning positional pattern
    shuffle_idx = torch.randperm(B, device=msg.device)
    rs_out = rs_out[shuffle_idx]
    wm_exist = wm_exist[shuffle_idx]
    msg_out = msg_out[shuffle_idx]

    return rs_out, wm_exist, msg_out




