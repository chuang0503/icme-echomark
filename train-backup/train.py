import logging
import torch
import torchaudio
import os
from datetime import datetime
import warnings

from torch.utils.data import random_split, ConcatDataset

from model import EchoMarkNet
from new_dataloader import get_dataloader, MyLibriSpeech, RIRS_Dataset, BUT_Dataset, Noise_Dataset, add_noise
from loss_fn import MSSTFT_Loss, WM_Hinge_Loss, EDCLoss, UW_Loss
from modules.Utils import mix_audio_rir, remix_audio_rir
from modules.Metrics import calculate_drr, calculate_c50, get_simple_rt60
from icecream import ic
from tqdm import tqdm

ic.disable()
warnings.filterwarnings("ignore")

# ─────────────────── logger ───────────────────    
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
for h in (logging.StreamHandler(), logging.FileHandler("training.log")):
    h.setFormatter(fmt); logger.addHandler(h)

# ─────────────────── training loop ───────────────────
def train_loop(audio_dl_train, audio_dl_val, rir_dl_train, rir_dl_val, noise_dl_train, noise_dl_val, msg_len=5,
               chunk_size=4, epochs=100, lr=1e-5, device="cuda"):
    experiment_time = datetime.now().strftime('%m%d_%H%M')
    echo_mark_net = EchoMarkNet(msg_len=msg_len, chunk_size=chunk_size).to(device)

    # train from checkpoint
    checkpoint = "checkpoints/echo_mark_net_epoch_250.pth"  # archived path scrubbed
    if os.path.exists(checkpoint):
        echo_mark_net.load_state_dict(torch.load(checkpoint, map_location=device)["echo_mark_net_state_dict"])
    
    ms_loss, wm_loss, edc_loss, uw_loss = MSSTFT_Loss(), WM_Hinge_Loss(msg_len=msg_len), EDCLoss(), UW_Loss(num_losses=2)
    ms_loss.to(device)
    wm_loss.to(device)
    edc_loss.to(device)
    uw_loss.to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": echo_mark_net.parameters()},
            {"params": uw_loss.parameters(), "lr": 1e-4},
        ],
        lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, threshold=1e-3, min_lr=1e-6
    )
    for ep in range(1, epochs + 1):
        # ---- train ----
        echo_mark_net.train()
        # Training progress bar
        running_loss = 0.0
        running_rir_metric = 0.0
        running_decode_metric = 0.0
        train_pbar = tqdm(zip(audio_dl_train, rir_dl_train, noise_dl_train), total=len(audio_dl_train), desc=f"Epoch {ep}/{epochs} [Train]")
        for audio, rir_tuple, noise in train_pbar:
            rir, orig_length = rir_tuple
            audio, rir, noise = audio.to(device), rir.to(device), noise.to(device)
            orig_length = orig_length.to(device)

            # 0. data preparation
            B, T = audio.shape[0], audio.shape[-1]

            rs = mix_audio_rir(audio, rir)

            # add noise
            snr_db = torch.randint(0, 20, (B, 1), device=device)
            rs_noisy = add_noise(rs, noise, snr_db) if torch.rand(1) < 0.5 else rs

            # generate msg
            msg = torch.randint(0, 2, (B, msg_len), device=device)

            optimizer.zero_grad()

            # 1. RIR step
            wrir_tensor = echo_mark_net.rir_step(rs_noisy, msg)

            # remix
            rs_out, wm_exist, msg_out = remix_audio_rir(audio, wrir_tensor, msg, rs)
            # add noise
            snr_db = torch.randint(0, 20, (B, 1), device=device)
            rs_out_noisy = add_noise(rs_out, noise, snr_db) if torch.rand(1) < 0.5 else rs_out

            #
            wm_logit, msg_logit = echo_mark_net.detect_step(rs_out_noisy, mode='train')
            # loss - compute once, reuse
            ms_loss_val = ms_loss(wrir_tensor, rir)
            edc_loss_val = edc_loss(wrir_tensor, rir)
            decode_loss_val = wm_loss(wm_logit, msg_logit, wm_exist, msg_out)
            total_loss = uw_loss([ms_loss_val, edc_loss_val]) + decode_loss_val
            # total_loss = ms_loss_val + edc_loss_val + decode_loss_val
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(echo_mark_net.parameters(), max_norm=1.0)
            optimizer.step()

            decode_metric = decode_loss_val.item()
            running_loss += total_loss.item()
            rir_metric = ms_loss_val.item() + edc_loss_val.item()
            running_rir_metric += rir_metric
            running_decode_metric += decode_metric
            
            # Update progress bar with current batch metrics
            train_pbar.set_postfix({
                'loss': f'{total_loss.item():.2f}',
                'rir_metric': f'{rir_metric:.2f}',
                'decode_metric': f'{decode_metric:.2f}'
            })

        tr_loss = running_loss / len(audio_dl_train)
        tr_rir_metric = running_rir_metric / len(audio_dl_train)
        tr_decode_metric = running_decode_metric / len(audio_dl_train)
        
        print(f"Epoch {ep}/{epochs} | train_loss: {tr_loss:.2f} | rir_metric: {tr_rir_metric:.2f} | decode: {tr_decode_metric:.2f} | lr: {optimizer.param_groups[0]['lr']:.2e}", flush=True)
        logger.info(f"Epoch {ep}/{epochs} | train_loss: {tr_loss:.2f} | rir_metric: {tr_rir_metric:.2f} | decode: {tr_decode_metric:.2f} | lr: {optimizer.param_groups[0]['lr']:.2e}")

        # ---- val (every 10 epochs) ----
        if ep % 10 == 0:
            echo_mark_net.eval()
            running_drr_rmse = 0.0
            running_c50_rmse = 0.0
            running_rt60_rmse = 0.0
            running_wm_correct = 0.0
            running_bit_error = 0.0
            running_total_loss = 0.0
            # Validation progress bar
            with torch.no_grad():
                val_pbar = tqdm(zip(audio_dl_val, rir_dl_val, noise_dl_val), total=len(audio_dl_val), desc=f"Epoch {ep}/{epochs} [Val]")
                for audio, rir_tuple, noise in val_pbar:
                    rir, orig_length = rir_tuple
                    orig_length = orig_length.to(device)
                    audio, rir, noise = audio.to(device), rir.to(device), noise.to(device)
                    B, T = audio.shape[0], audio.shape[-1]

                    # mix
                    rs = mix_audio_rir(audio, rir)

                    # add noise
                    snr_db = torch.randint(0, 20, (B, 1), device=device)
                    rs_noisy = add_noise(rs, noise, snr_db) if torch.rand(1) < 0.5 else rs

                    # msg
                    msg = torch.randint(0, 2, (B, msg_len), device=device)

                    # 1. RIR step
                    wrir_tensor = echo_mark_net.rir_step(rs_noisy, msg)

                    # re-mix
                    rs_out, wm_exist, msg_out = remix_audio_rir(audio, wrir_tensor, msg, rs)
                    # add noise
                    snr_db = torch.randint(0, 20, (B, 1), device=device)
                    rs_out_noisy = add_noise(rs_out, noise, snr_db) if torch.rand(1) < 0.5 else rs_out

                    # 2. detect step
                    wm_logit, msg_logit = echo_mark_net.detect_step(rs_out_noisy, mode='test')

                    # metrics
                    drr_rmse = torch.sqrt((calculate_drr(wrir_tensor) - calculate_drr(rir)).pow(2).mean()).item()
                    c50_rmse = torch.sqrt((calculate_c50(wrir_tensor) - calculate_c50(rir)).pow(2).mean()).item()
                    rt60_rmse = torch.sqrt((get_simple_rt60(wrir_tensor) - get_simple_rt60(rir)).pow(2).mean()).item()

                    # loss monitor
                    total_loss = ms_loss(wrir_tensor, rir) + edc_loss(wrir_tensor, rir) + wm_loss(wm_logit, msg_logit, wm_exist, msg_out)
                    running_total_loss += total_loss.item()
                    
                    # wm_logit is float (0.0/1.0), wm_exist is float (0.0/1.0) from remix_audio_rir
                    wm_correct = (wm_logit == wm_exist).sum()
                    bit_error = (msg_logit[wm_exist==1,:] != msg_out[wm_exist==1,:].float()).sum()
                    running_drr_rmse += drr_rmse
                    running_c50_rmse += c50_rmse
                    running_rt60_rmse += rt60_rmse
                    running_wm_correct += wm_correct.item()
                    running_bit_error += bit_error.item()

            val_total_loss = running_total_loss / len(audio_dl_val)
            scheduler.step(val_total_loss)

            # metrics
            val_drr_rmse = running_drr_rmse / len(audio_dl_val)
            val_c50_rmse = running_c50_rmse / len(audio_dl_val)
            val_rt60_rmse = running_rt60_rmse / len(audio_dl_val)
            num_wm_samples = B // 2  # half are watermarked in remix_audio_rir
            val_wm_acc = running_wm_correct / len(audio_dl_val) / B  # accuracy over all B samples
            val_ber = running_bit_error / len(audio_dl_val) / num_wm_samples / msg_len  # BER over watermarked only
            
            print(f"Epoch {ep}/{epochs} | val_drr_rmse: {val_drr_rmse:.2f} | val_c50_rmse: {val_c50_rmse:.2f} | val_rt60_rmse: {val_rt60_rmse:.2f} | val_wm_acc: {val_wm_acc:.2f} | val_ber: {val_ber:.2f}", flush=True)
            logger.info(f"Epoch {ep}/{epochs} | val_drr_rmse: {val_drr_rmse:.2f} | val_c50_rmse: {val_c50_rmse:.2f} | val_rt60_rmse: {val_rt60_rmse:.2f} | val_wm_acc: {val_wm_acc:.2f} | val_ber: {val_ber:.2f}")      
            
            checkpoint_dir = f"checkpoints/{experiment_time}"
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            torch.save({
                'epoch': ep,
                'echo_mark_net_state_dict': echo_mark_net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, f'{checkpoint_dir}/echo_mark_net_epoch_{ep}.pth')
            print(f"Model saved at epoch {ep}")
            logger.info(f"Model saved at epoch {ep}")



# ─────────────────── main ───────────────────
def main():
    audio_dataset_train = MyLibriSpeech(url="dev-clean",sr=16000, duration=2) # change to train-clean-100 when you're ready
    audio_dataset_val = MyLibriSpeech(url="test-clean",sr=16000, duration=2)

    rir_1 = BUT_Dataset(sr=16000, duration=2)
    rir_2 = RIRS_Dataset(sr=16000, duration=2)

    rir_dataset = ConcatDataset([rir_1, rir_2])
    rir_train, rir_val = random_split(rir_dataset, [0.8, 0.2])

    noise_dataset = Noise_Dataset(sr=16000, duration=2)

    audio_dl_train, rir_dl_train, noise_dl_train = get_dataloader(audio_dataset_train, rir_train, noise_dataset, batch_size=16, num_workers=48, persistent_workers=True, pin_memory=True)
    audio_dl_val, rir_dl_val, noise_dl_val = get_dataloader(audio_dataset_val, rir_val, noise_dataset, batch_size=16, num_workers=48, persistent_workers=True, pin_memory=True)
    print("Starting training...")
    #
    train_loop(audio_dl_train, audio_dl_val, rir_dl_train, rir_dl_val, noise_dl_train, noise_dl_val, msg_len=12, chunk_size=4, epochs=500, lr=1e-4)

if __name__ == "__main__":
    main()
