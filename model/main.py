import argparse
import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn.functional as F
from tqdm import tqdm

import optuna
import wandb

from SelfiesTokenizer import SelfiesTokenizer
from TransformerVAE import TransformerVAE
from SelfiesCsvDataset import SelfiesCsvDataset


# ==========================
# LOSS (ELBO)
# ==========================

def vae_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    pad_id: int,
    kld_weight: float = 1.0,
):
    """
    logits: (B, L, V)
    y:      (B, L)
    """
    B, L, V = logits.shape
    logits_flat = logits.view(B * L, V)
    y_flat = y.view(B * L)

    recon_loss = F.cross_entropy(logits_flat, y_flat, ignore_index=pad_id)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    loss = recon_loss + kld_weight * kld
    return loss, recon_loss, kld


@torch.no_grad()
def reconstruction_accuracies(
    logits: torch.Tensor,  # (B, L, V)
    y: torch.Tensor,       # (B, L)
    pad_id: int,
) -> tuple[float, float, int, int]:
    """
    Zwraca:
      token_acc (0..1),
      seq_acc (0..1),
      non_pad_tokens (int),
      batch_size (int)
    Token acc liczony po wszystkich nie-PAD tokenach.
    Seq acc: sekwencja trafiona 1:1 na pozycjach nie-PAD (dla danego przykładu).
    """
    pred = logits.argmax(dim=-1)  # (B, L)

    non_pad = (y != pad_id)       # (B, L) bool
    non_pad_tokens = int(non_pad.sum().item())

    # token accuracy
    if non_pad_tokens == 0:
        token_acc = float("nan")
    else:
        token_acc = (pred[non_pad] == y[non_pad]).float().mean().item()

    # sequence accuracy (dla każdej sekwencji: wszystkie nie-PAD pozycje muszą się zgadzać)
    # Jeśli sekwencja ma 0 nie-PAD tokenów, nie powinna się zdarzyć; traktujemy jako False.
    per_seq_correct = (pred == y) | (~non_pad)        # na PAD nie wymagamy zgodności
    seq_correct = per_seq_correct.all(dim=1)          # (B,)
    seq_acc = seq_correct.float().mean().item()

    return token_acc, seq_acc, non_pad_tokens, y.size(0)


@torch.no_grad()
def evaluate(
    model: TransformerVAE,
    dataloader: DataLoader,
    pad_id: int,
    kld_weight: float = 1.0,
):
    model.eval()
    total_loss = 0.0
    total_recon = 0.0
    total_kld = 0.0

    total_tokens = 0  # liczba nie-PAD tokenów (do uśredniania lossów)
    total_token_correct = 0  # suma poprawnych nie-PAD tokenów
    total_seq_correct = 0    # suma sekwencji trafionych 1:1
    total_seqs = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for batch in dataloader:
        x = batch["input_ids"].to(device)  # (B, L)
        logits, mu, logvar, y = model(x)   # logits: (B, L-1, V), y: (B, L-1)

        loss, recon_loss, kld = vae_loss(
            logits, y, mu, logvar, pad_id=pad_id, kld_weight=kld_weight
        )

        non_pad = (y != pad_id)
        n_tokens = int(non_pad.sum().item())
        total_tokens += n_tokens

        total_loss += loss.item() * n_tokens
        total_recon += recon_loss.item() * n_tokens
        total_kld += kld.item() * n_tokens

        # accuracies
        pred = logits.argmax(dim=-1)  # (B, L-1)

        if n_tokens > 0:
            total_token_correct += int((pred[non_pad] == y[non_pad]).sum().item())

        per_seq_correct = (pred == y) | (~non_pad)
        seq_correct = per_seq_correct.all(dim=1)  # (B,)
        total_seq_correct += int(seq_correct.sum().item())
        total_seqs += y.size(0)

    if total_tokens == 0 or total_seqs == 0:
        return (
            float("nan"), float("nan"), float("nan"),
            float("nan"), float("nan")
        )

    avg_loss = total_loss / total_tokens
    avg_recon = total_recon / total_tokens
    avg_kld = total_kld / total_tokens

    token_acc = total_token_correct / total_tokens
    seq_acc = total_seq_correct / total_seqs

    return avg_loss, avg_recon, avg_kld, token_acc, seq_acc


# ==========================
# GLOBAL SPLIT (shared by main + optuna)
# ==========================

full_dataset: Optional[Dataset] = None
train_indices_full: List[int] = []
val_indices: List[int] = []
tokenizer_global: Optional[SelfiesTokenizer] = None


def prepare_global_dataset_and_split(args):
    global full_dataset, train_indices_full, val_indices, tokenizer_global

    if tokenizer_global is None or full_dataset is None or not train_indices_full:
        torch.manual_seed(args.seed)

        tokenizer_global = SelfiesTokenizer(args.vocab_path)
        full_dataset = SelfiesCsvDataset(args.csv_path, tokenizer_global, args.max_len)

        n_total = len(full_dataset)
        n_val = int(args.val_split * n_total)

        g = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(n_total, generator=g).tolist()
        val_indices = indices[:n_val]
        train_indices_full = indices[n_val:]

        print(f"Całkowita liczba próbek: {n_total}")
        print(f"Train: {len(train_indices_full)}, Val: {len(val_indices)}")

    return tokenizer_global, full_dataset, train_indices_full, val_indices


# ==========================
# TRAIN (final)
# ==========================

def run_train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device)

    torch.manual_seed(args.seed)

    tokenizer, dataset, train_idx_full, val_idx = prepare_global_dataset_and_split(args)
    vocab_size = len(tokenizer.itos)
    pad_id = tokenizer.pad_id
    print(f"Vocab size: {vocab_size}, PAD id: {pad_id}")

    # seed jak w trialach (opcjonalnie)
    torch.manual_seed(args.trial_seed)

    n_train_full = len(train_idx_full)
    n_train_sub = max(1, int(n_train_full * args.train_frac))
    train_indices = train_idx_full[:n_train_sub]
    print(f"Używam {n_train_sub} / {n_train_full} próbek treningowych (train_frac={args.train_frac})")

    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers>0))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers>0))

    model = TransformerVAE(
        vocab_size=vocab_size,
        pad_id=pad_id,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        dim_feedforward=args.dim_feedforward,
        latent_dim=args.latent_dim,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    wandb_run = None
    if not args.no_wandb:
        wandb_run = wandb.init(
            project=args.project_name,
            reinit="finish_previous",
            config=vars(args),
        )

    best_val_loss = float("inf")
    save_path = Path(args.save_path)

    print("Start treningu...")
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        total_loss = total_recon = total_kld = 0.0
        total_tokens = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            x = batch["input_ids"].to(device)
            logits, mu, logvar, y = model(x)
            loss, recon_loss, kld = vae_loss(logits, y, mu, logvar, pad_id, args.kld_weight)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            non_pad = (y != pad_id).sum().item()
            total_tokens += non_pad
            total_loss += loss.item() * non_pad
            total_recon += recon_loss.item() * non_pad
            total_kld += kld.item() * non_pad

        train_loss = total_loss / total_tokens
        train_recon = total_recon / total_tokens
        train_kld = total_kld / total_tokens

        val_loss, val_recon, val_kld, val_token_acc, val_seq_acc = evaluate(
            model, val_loader, pad_id, kld_weight=args.kld_weight
        )

        print(val_loss, val_recon, val_kld, val_token_acc, val_seq_acc)


        if wandb_run is not None:
            wandb.log({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_recon": train_recon,
                "train_kld": train_kld,
                "val_loss": val_loss,
                "val_recon": val_recon,
                "val_kld": val_kld,
                "val_token_acc": val_token_acc,
                "val_seq_acc": val_seq_acc,
            })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_path": str(args.vocab_path),
                    "config": {
                        "MAX_LEN": args.max_len,
                        "LATENT_DIM": args.latent_dim,
                        "D_MODEL": args.d_model,
                        "NHEAD": args.nhead,
                        "NUM_ENCODER_LAYERS": args.num_encoder_layers,
                        "NUM_DECODER_LAYERS": args.num_decoder_layers,
                        "DIM_FEEDFORWARD": args.dim_feedforward,
                        "KLD_WEIGHT": args.kld_weight,
                        "DROPOUT": args.dropout,
                    },
                },
                save_path,
            )
            print(f"Zapisano nowy najlepszy model do: {save_path}")

    if wandb_run is not None:
        wandb_run.finish()


# ==========================
# OPTUNA
# ==========================

def objective(trial: optuna.trial.Trial, args, device):
    trial_seed = args.seed + trial.number
    torch.manual_seed(trial_seed)

    latent_dim = trial.suggest_categorical("latent_dim", [32, 64, 128, 256])
    d_model = trial.suggest_categorical("d_model", [128, 256, 384])
    nhead = trial.suggest_categorical("nhead", [4, 8])
    num_encoder_layers = trial.suggest_int("num_encoder_layers", 2, 6)
    num_decoder_layers = trial.suggest_int("num_decoder_layers", 2, 6)
    ff_factor = trial.suggest_categorical("ff_factor", [4, 8])
    dim_feedforward = ff_factor * d_model
    kld_weight = trial.suggest_float("kld_weight", 0.1, 2.0, log=True)
    train_frac = trial.suggest_float("train_frac", 0.3, 1.0)
    lr = trial.suggest_float("lr", 3e-5, 3e-4, log=True)

    # stały split (z globali)
    global full_dataset, train_indices_full, val_indices, tokenizer_global

    n_train_full = len(train_indices_full)
    n_train_sub = max(1, int(n_train_full * train_frac))
    train_indices = train_indices_full[:n_train_sub]

    train_ds = Subset(full_dataset, train_indices)
    val_ds = Subset(full_dataset, val_indices)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers>0))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers>0))

    model = TransformerVAE(
        vocab_size=len(tokenizer_global.itos),
        pad_id=tokenizer_global.pad_id,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        dim_feedforward=dim_feedforward,
        latent_dim=latent_dim,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    wandb_run = None
    if not args.no_wandb:
        wandb_run = wandb.init(
            project=args.project_name,
            reinit="finish_previous",
            config={
                "trial_number": trial.number,
                "trial_seed": trial_seed,
                "latent_dim": latent_dim,
                "d_model": d_model,
                "nhead": nhead,
                "num_encoder_layers": num_encoder_layers,
                "num_decoder_layers": num_decoder_layers,
                "dim_feedforward": dim_feedforward,
                "ff_factor": ff_factor,
                "kld_weight": kld_weight,
                "train_frac": train_frac,
                "lr": lr,
                "max_len": args.max_len,
                "batch_size": args.batch_size,
                "epochs": args.epochs_per_trial,
            },
        )

    pad_id = tokenizer_global.pad_id
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs_per_trial + 1):
        model.train()
        total_loss = total_recon = total_kld = 0.0
        total_tokens = 0

        for batch in tqdm(train_loader, desc=f"Trial {trial.number} Epoch {epoch} [train]", leave=False):
            x = batch["input_ids"].to(device)
            logits, mu, logvar, y = model(x)

            loss, recon_loss, kld = vae_loss(logits, y, mu, logvar, pad_id, kld_weight)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            non_pad = (y != pad_id).sum().item()
            total_tokens += non_pad
            total_loss += loss.item() * non_pad
            total_recon += recon_loss.item() * non_pad
            total_kld += kld.item() * non_pad

        train_loss = total_loss / total_tokens
        train_recon = total_recon / total_tokens
        train_kld = total_kld / total_tokens

        val_loss, val_recon, val_kld, val_token_acc, val_seq_acc = evaluate(
            model, val_loader, pad_id, kld_weight=kld_weight
        )

        if wandb_run is not None:
            wandb.log({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_recon": train_recon,
                "train_kld": train_kld,
                "val_loss": val_loss,
                "val_recon": val_recon,
                "val_kld": val_kld,
                "val_token_acc": val_token_acc,
                "val_seq_acc": val_seq_acc,
            })

        trial.report(val_loss, epoch)
        if trial.should_prune():
            if wandb_run is not None:
                wandb_run.finish()
            raise optuna.TrialPruned()

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    if wandb_run is not None:
        wandb_run.finish()

    return best_val_loss


def run_optuna(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device)

    torch.manual_seed(args.seed)
    prepare_global_dataset_and_split(args)

    study = optuna.create_study(
        direction="minimize",
        study_name=args.study_name,
        storage=args.storage_url,
        load_if_exists=True,
    )

    func = lambda trial: objective(trial, args, device)
    study.optimize(func, n_trials=args.n_trials, gc_after_trial=True)

    print("Najlepszy trial:")
    best = study.best_trial
    print("  Value (best val_loss):", best.value)
    print("  Params:")
    for k, v in best.params.items():
        print(f"    {k}: {v}")

    out_path = Path(args.study_out_json)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_value": best.value,
                "best_params": best.params,
                "trials": [
                    {"number": t.number, "value": t.value, "params": t.params, "state": str(t.state)}
                    for t in study.trials
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Zapisano podsumowanie study do: {out_path}")


# ==========================
# ARGPARSE
# ==========================

def build_parser():
    p = argparse.ArgumentParser(description="Train/Optuna for SELFIES TransformerVAE (CSV input).")

    # mode
    p.add_argument("--mode", choices=["train", "optuna"], default="train")

    # data
    p.add_argument("--csv_path", type=str, default="data/smiles_selfies_full.csv")
    p.add_argument("--vocab_path", type=str, default="selfies_vocab.json")
    p.add_argument("--max_len", type=int, default=96)
    p.add_argument("--val_split", type=float, default=0.1)

    # training common
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trial_seed", type=int, default=42)
    p.add_argument("--train_frac", type=float, default=1.0)
    p.add_argument("--cpu", action="store_true")

    # model (train)
    p.add_argument("--latent_dim", type=int, default=256)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_encoder_layers", type=int, default=6)
    p.add_argument("--num_decoder_layers", type=int, default=5)
    p.add_argument("--dim_feedforward", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)

    # optimization (train)
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--kld_weight", type=float, default=0.1)
    p.add_argument("--save_path", type=str, default="transformer_vae_best.pt")

    # wandb
    p.add_argument("--project_name", type=str, default="chem-selfies-vae")
    p.add_argument("--no_wandb", action="store_true")

    # optuna
    p.add_argument("--n_trials", type=int, default=100)
    p.add_argument("--epochs_per_trial", type=int, default=20)
    p.add_argument("--study_name", type=str, default="selfies_transformer_vae")
    p.add_argument("--storage_url", type=str, default="sqlite:///optuna_selfies_vae.db")
    p.add_argument("--study_out_json", type=str, default="optuna_selfies_vae_study.json")

    return p


def main():
    args = build_parser().parse_args()
    if args.mode == "train":
        run_train(args)
    else:
        run_optuna(args)


if __name__ == "__main__":
    main()
