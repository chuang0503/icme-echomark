"""Distributed training script for the EchoMarkNet model."""

import logging
import os
import warnings
from datetime import datetime

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from loss_fn import EDCLoss, MSSTFT_Loss, UW_Loss, WM_Hinge_Loss
from model import EchoMarkNet
from modules.Metrics import calculate_c50, calculate_drr, get_simple_rt60
from modules.Utils import mix_audio_rir, remix_audio_rir
from lhotse_dataloader import add_noise, get_dataloader_ddp, set_epoch

warnings.filterwarnings("ignore")


class DdpEchoMarkNet(EchoMarkNet):
    """Expose EchoMarkNet batch work through forward so DDP can wrap it."""

    def forward(
        self,
        wav_tensor=None,
        msg=None,
        step="rir",
        detect_mode="train",
        plot_envelope=False,
        audio=None,
        rir=None,
        noise=None,
    ):
        if step == "rir":
            if msg is None:
                raise ValueError("msg is required for step='rir'")
            return self.rir_step(wav_tensor, msg, plot_envelope=plot_envelope)
        if step == "detect":
            return self.detect_step(wav_tensor, mode=detect_mode)
        if step == "batch":
            if audio is None or rir is None or noise is None or msg is None:
                raise ValueError("audio, rir, noise, and msg are required for step='batch'")

            B = audio.shape[0]
            rs = mix_audio_rir(audio, rir)

            snr_db = torch.randint(0, 20, (B, 1), device=audio.device)
            rs_noisy = add_noise(rs, noise, snr_db) if torch.rand(1, device=audio.device) < 0.5 else rs

            wrir_tensor = self.rir_step(rs_noisy, msg)
            rs_out, wm_exist, msg_out = remix_audio_rir(audio, wrir_tensor, msg, rs)

            snr_db = torch.randint(0, 20, (B, 1), device=audio.device)
            rs_out_noisy = add_noise(rs_out, noise, snr_db) if torch.rand(1, device=audio.device) < 0.5 else rs_out

            wm_out, msg_out_pred = self.detect_step(rs_out_noisy, mode=detect_mode)
            return wrir_tensor, wm_out, msg_out_pred, wm_exist, msg_out
        raise ValueError(f"Invalid DDP forward step: {step}")


def ddp_setup():
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def setup_logger(local_rank):
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    if local_rank == 0:
        for handler in (logging.StreamHandler(), logging.FileHandler("training.log")):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    else:
        logger.addHandler(logging.NullHandler())
    return logger


def load_checkpoint(model, checkpoint, device, logger, local_rank):
    assert os.path.exists(checkpoint), f"Checkpoint not found: {checkpoint}"
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["echo_mark_net_state_dict"])
    if local_rank == 0:
        logger.info(f"Loaded checkpoint: {checkpoint}")


def train_loop(
    dl_train,
    dl_val,
    local_rank,
    logger,
    msg_len=12,
    chunk_size=4,
    epochs=500,
    lr=1e-4,
    checkpoint=None,
):
    device = f"cuda:{local_rank}"
    experiment_time = datetime.now().strftime("%m%d_%H%M")

    echo_mark_net = DdpEchoMarkNet(msg_len=msg_len, chunk_size=chunk_size).to(device)
    if checkpoint is not None:
        load_checkpoint(echo_mark_net, checkpoint, device, logger, local_rank)

    echo_mark_net = DDP(
        echo_mark_net,
        device_ids=[local_rank],
    )

    ms_loss = MSSTFT_Loss().to(device)
    wm_loss = WM_Hinge_Loss(msg_len=msg_len).to(device)
    edc_loss = EDCLoss().to(device)
    uw_loss = UW_Loss(num_losses=2).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": echo_mark_net.parameters()},
            {"params": uw_loss.parameters(), "lr": 1e-4},
        ],
        lr=lr,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        threshold=1e-3,
        min_lr=1e-6,
    )

    for ep in range(1, epochs + 1):
        echo_mark_net.train()
        set_epoch(dl_train, ep)

        running_loss = 0.0
        running_rir_metric = 0.0
        running_decode_metric = 0.0
        n_train_batches = 0

        train_pbar = tqdm(
            dl_train,
            desc=f"Epoch {ep}/{epochs} [Train]",
            disable=(local_rank != 0),
        )

        for audio, rir, orig_length, noise in train_pbar:
            audio = audio.to(device, non_blocking=True)
            rir = rir.to(device, non_blocking=True)
            noise = noise.to(device, non_blocking=True)
            orig_length = orig_length.to(device, non_blocking=True)

            msg = torch.randint(0, 2, (audio.shape[0], msg_len), device=device)

            optimizer.zero_grad(set_to_none=True)

            wrir_tensor, wm_logit, msg_logit, wm_exist, msg_out = echo_mark_net(
                step="batch",
                audio=audio,
                rir=rir,
                noise=noise,
                msg=msg,
                detect_mode="train",
            )

            ms_loss_val = ms_loss(wrir_tensor, rir)
            edc_loss_val = edc_loss(wrir_tensor, rir)
            decode_loss_val = wm_loss(wm_logit, msg_logit, wm_exist, msg_out)
            total_loss = uw_loss([ms_loss_val, edc_loss_val]) + decode_loss_val

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(echo_mark_net.parameters(), max_norm=1.0)
            optimizer.step()

            decode_metric = decode_loss_val.item()
            rir_metric = ms_loss_val.item() + edc_loss_val.item()
            running_loss += total_loss.item()
            running_rir_metric += rir_metric
            running_decode_metric += decode_metric
            n_train_batches += 1

            if local_rank == 0:
                train_pbar.set_postfix(
                    {
                        "loss": f"{total_loss.item():.2f}",
                        "rir_metric": f"{rir_metric:.2f}",
                        "decode_metric": f"{decode_metric:.2f}",
                    }
                )

        tr_loss = running_loss / n_train_batches
        tr_rir_metric = running_rir_metric / n_train_batches
        tr_decode_metric = running_decode_metric / n_train_batches

        if local_rank == 0:
            print(
                f"Epoch {ep}/{epochs} | train_loss: {tr_loss:.2f} | "
                f"rir_metric: {tr_rir_metric:.2f} | decode: {tr_decode_metric:.2f} | "
                f"lr: {optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )
            logger.info(
                f"Epoch {ep}/{epochs} | train_loss: {tr_loss:.2f} | "
                f"rir_metric: {tr_rir_metric:.2f} | decode: {tr_decode_metric:.2f} | "
                f"lr: {optimizer.param_groups[0]['lr']:.2e}"
            )

        if ep % 10 == 0:
            echo_mark_net.eval()
            running_drr_rmse = 0.0
            running_c50_rmse = 0.0
            running_rt60_rmse = 0.0
            running_wm_correct = 0.0
            running_bit_error = 0.0
            running_total_loss = 0.0
            running_samples = 0
            running_wm_samples = 0

            n_val_batches = 0
            val_pbar = tqdm(
                dl_val,
                desc=f"Epoch {ep}/{epochs} [Val]",
                disable=(local_rank != 0),
            )

            with torch.no_grad():
                for audio, rir, orig_length, noise in val_pbar:
                    audio = audio.to(device, non_blocking=True)
                    rir = rir.to(device, non_blocking=True)
                    noise = noise.to(device, non_blocking=True)
                    orig_length = orig_length.to(device, non_blocking=True)

                    B = audio.shape[0]
                    msg = torch.randint(0, 2, (B, msg_len), device=device)
                    wrir_tensor, wm_pred, msg_pred, wm_exist, msg_out = echo_mark_net(
                        step="batch",
                        audio=audio,
                        rir=rir,
                        noise=noise,
                        msg=msg,
                        detect_mode="test",
                    )

                    drr_rmse = torch.sqrt((calculate_drr(wrir_tensor) - calculate_drr(rir)).pow(2).mean()).item()
                    c50_rmse = torch.sqrt((calculate_c50(wrir_tensor) - calculate_c50(rir)).pow(2).mean()).item()
                    rt60_rmse = torch.sqrt((get_simple_rt60(wrir_tensor) - get_simple_rt60(rir)).pow(2).mean()).item()

                    running_total_loss += (ms_loss(wrir_tensor, rir) + edc_loss(wrir_tensor, rir)).item()
                    running_drr_rmse += drr_rmse
                    running_c50_rmse += c50_rmse
                    running_rt60_rmse += rt60_rmse
                    running_wm_correct += (wm_pred == wm_exist).sum().item()

                    wm_mask = wm_exist == 1
                    running_bit_error += (msg_pred[wm_mask, :] != msg_out[wm_mask, :].float()).sum().item()
                    running_samples += B
                    running_wm_samples += wm_mask.sum().item()
                    n_val_batches += 1

            val_total_loss = running_total_loss / n_val_batches
            scheduler.step(val_total_loss)

            val_drr_rmse = running_drr_rmse / n_val_batches
            val_c50_rmse = running_c50_rmse / n_val_batches
            val_rt60_rmse = running_rt60_rmse / n_val_batches
            val_wm_acc = running_wm_correct / max(running_samples, 1)
            val_ber = running_bit_error / max(running_wm_samples * msg_len, 1)

            if local_rank == 0:
                print(
                    f"Epoch {ep}/{epochs} | val_drr_rmse: {val_drr_rmse:.2f} | "
                    f"val_c50_rmse: {val_c50_rmse:.2f} | val_rt60_rmse: {val_rt60_rmse:.2f} | "
                    f"val_wm_acc: {val_wm_acc:.2f} | val_ber: {val_ber:.2f}",
                    flush=True,
                )
                logger.info(
                    f"Epoch {ep}/{epochs} | val_drr_rmse: {val_drr_rmse:.2f} | "
                    f"val_c50_rmse: {val_c50_rmse:.2f} | val_rt60_rmse: {val_rt60_rmse:.2f} | "
                    f"val_wm_acc: {val_wm_acc:.2f} | val_ber: {val_ber:.2f}"
                )

                checkpoint_dir = f"checkpoints/{experiment_time}"
                os.makedirs(checkpoint_dir, exist_ok=True)
                torch.save(
                    {
                        "epoch": ep,
                        "echo_mark_net_state_dict": echo_mark_net.module.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    f"{checkpoint_dir}/echo_mark_net_epoch_{ep}.pth",
                )
                logger.info(f"Model saved at epoch {ep}")


def main():
    local_rank = ddp_setup()
    logger = setup_logger(local_rank)

    try:
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("--data-dir", default="train/data")
        p.add_argument("--checkpoint", default=None, help="Optional path to resume from")
        args, _ = p.parse_known_args()

        if local_rank == 0:
            print("Loading training data...")

        dl_train = get_dataloader_ddp(
            args.data_dir, split="train", batch_size=16, num_workers=8,
            persistent_workers=True, pin_memory=True,
            rank=local_rank, world_size=dist.get_world_size(),
        )
        dl_val = get_dataloader_ddp(
            args.data_dir, split="val", batch_size=16, num_workers=8,
            persistent_workers=True, pin_memory=True,
            rank=local_rank, world_size=dist.get_world_size(),
        )

        if local_rank == 0:
            print("Starting training...")

        train_loop(
            dl_train,
            dl_val,
            local_rank,
            logger,
            msg_len=12,
            chunk_size=4,
            epochs=500,
            lr=1e-4,
            checkpoint=args.checkpoint,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
