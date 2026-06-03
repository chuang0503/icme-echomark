import torch

def calculate_drr(rir: torch.Tensor, direct_win_ms: float = 2.0, fs: int = 16000, eps: float = 1e-12):
    """
    DRR (dB), assume t=0 is direct arrival.
    rir: [B, 1, T]
    direct: [0, win)
    reverb: [win, end)
    returns: [B]
    """
    assert rir.dim() == 3 and rir.size(1) == 1, "rir must be (B,1,T)"
    win = max(1, int(direct_win_ms * fs / 1000.0))

    direct = rir[:, 0, :win]       # [B, win]
    reverb = rir[:, 0, win:]       # [B, T-win]

    E_d = (direct ** 2).sum(dim=-1)
    E_r = (reverb ** 2).sum(dim=-1)

    return 10.0 * torch.log10((E_d + eps) / (E_r + eps))


def calculate_c50(rir: torch.Tensor, fs: int = 16000, eps: float = 1e-12):
    """
    C50 (dB), assume t=0 is direct arrival.
    rir: [B, 1, T]
    early: [0, 50ms)
    late : [50ms, end)
    returns: [B]
    """
    assert rir.dim() == 3 and rir.size(1) == 1, "rir must be (B,1,T)"
    n50 = int(0.050 * fs)

    early = rir[:, 0, :n50]
    late  = rir[:, 0, n50:]

    E_e = (early ** 2).sum(dim=-1)
    E_l = (late  ** 2).sum(dim=-1)

    return 10.0 * torch.log10((E_e + eps) / (E_l + eps))


def get_simple_rt60(rir: torch.Tensor, sr: int = 16000, eps: float = 1e-12,
                    fit_db_low: float = -35.0, fit_db_high: float = -5.0, min_points: int = 10):
    """
    RT60 via Schroeder EDC + linear regression on EDC_dB between [fit_db_low, fit_db_high].
    Assume t=0 is direct arrival. Ignore truncation/noise handling.

    rir: [B, 1, T]
    returns: [B] RT60 in seconds (0 if fit fails)
    """
    assert rir.dim() == 3 and rir.size(1) == 1, "rir must be (B,1,T)"
    B, _, T = rir.shape
    rt60 = torch.zeros(B, device=rir.device, dtype=rir.dtype)

    x = rir[:, 0, :]                         # [B,T]
    e = x.pow(2)                             # [B,T]
    edc = torch.flip(torch.cumsum(torch.flip(e, dims=[-1]), dim=-1), dims=[-1])  # [B,T]
    edc = edc / (edc[:, :1] + eps)
    edc_db = 10.0 * torch.log10(edc + eps)   # [B,T]

    for i in range(B):
        y = edc_db[i]
        mask = (y <= fit_db_high) & (y >= fit_db_low)
        idx = torch.where(mask)[0]
        if idx.numel() < min_points:
            continue

        t = idx.to(rir.dtype) / sr
        yy = y[idx]

        A = torch.stack([t, torch.ones_like(t)], dim=-1)  # [N,2]
        sol = torch.linalg.lstsq(A, yy.unsqueeze(-1)).solution.squeeze(-1)
        slope = sol[0]  # dB/s

        if slope < 0:
            rt60[i] = -60.0 / (slope + eps)

    return rt60

if __name__ == "__main__":
    rir = torch.randn(1, 1, 16000)
    print(calculate_drr(rir))
    print(calculate_c50(rir))
    print(get_simple_rt60(rir))