"""
BERT+TextCNN hyperparameter search using Optuna TPE sampler.

Same search strategy as FastText / TextCNN / LSTM:
  - 8 trials, TPE sampler, seed=42
  - Search space: lr [1e-4, 1e-1] log-uniform, batch_size {16, 32, 64}
  - Each trial: 5 search epochs
  - Best trial: full 10-epoch training, saves to checkpoints/best_model.pt

Batch size options are smaller than other models because BERT is memory-heavy.
"""
import os
import csv
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

import optuna
from optuna.samplers import TPESampler

from data_preprocess import load_and_preprocess
from data_loader import create_dataloaders
from model import BertTextCNN


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_trial(
    trial: optuna.Trial,
    lr: float,
    batch_size: int,
    tr_ids: list,
    tr_masks: list,
    tr_labels: torch.Tensor,
    ev_ids: list,
    ev_masks: list,
    ev_labels: torch.Tensor,
    bert_dir: str,
    kernel_sizes: tuple = (3, 4, 5),
    num_filters: int = 100,
    dropout: float = 0.5,
    num_epochs: int = 5,
    weight_decay: float = 1e-5,
    device: torch.device = None,
) -> float:
    """Train for num_epochs, return best eval accuracy."""
    train_loader, eval_loader = create_dataloaders(
        tr_ids, tr_masks, ev_ids, ev_masks, tr_labels, ev_labels, batch_size=batch_size
    )

    model = BertTextCNN(
        bert_dir=bert_dir,
        num_classes=4,
        kernel_sizes=kernel_sizes,
        num_filters=num_filters,
        dropout=dropout,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss()

    best_eval_acc = 0.0

    def evaluate() -> tuple[float, float]:
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for input_ids, attention_mask, labels in eval_loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                total_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return total_loss / total, correct / total

    for epoch in range(1, num_epochs + 1):
        model.train()
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        eval_loss, eval_acc = evaluate()
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc

        scheduler.step(eval_loss)
        trial.report(eval_acc, epoch)

    return best_eval_acc


_search_state = {}


def objective(trial: optuna.Trial) -> float:
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

    print(
        f"\n[Search] Trial {trial.number + 1}/8: "
        f"lr={lr:.2e}, batch_size={batch_size}"
    )

    best_acc = train_one_trial(
        trial=trial,
        lr=lr,
        batch_size=batch_size,
        tr_ids=_search_state["tr_ids"],
        tr_masks=_search_state["tr_masks"],
        tr_labels=_search_state["tr_labels"],
        ev_ids=_search_state["ev_ids"],
        ev_masks=_search_state["ev_masks"],
        ev_labels=_search_state["ev_labels"],
        bert_dir=_search_state["bert_dir"],
        kernel_sizes=_search_state["kernel_sizes"],
        num_filters=_search_state["num_filters"],
        dropout=_search_state["dropout"],
        num_epochs=_search_state["search_epochs"],
        device=_search_state["device"],
    )

    print(f"[Search] Trial {trial.number + 1}/8 finished: best_eval_acc={best_acc:.4f}")
    return best_acc


def search_and_train(
    data_dir: str = "../ag_news/data",
    bert_dir: str = "../bert-base-uncased",
    max_seq_len: int = 128,
    eval_ratio: float = 0.1,
    kernel_sizes: tuple = (3, 4, 5),
    num_filters: int = 100,
    dropout: float = 0.5,
    search_epochs: int = 5,
    full_epochs: int = 10,
    n_trials: int = 8,
    weight_decay: float = 1e-5,
    log_interval: int = 100,
    seed: int = 42,
    checkpoint_dir: str = "checkpoints",
    log_dir: str = "logs",
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    set_seed(seed)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    device = torch.device(device_str)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Using device: {device}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Search epochs: {search_epochs}, "
          f"Full epochs: {full_epochs}, Trials: {n_trials}")

    # ---- Load data once --------------------------------------------------------
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading data...")
    (train_input_ids, train_attention_masks,
     test_input_ids, test_attention_masks,
     train_labels, test_labels) = load_and_preprocess(
        data_dir=data_dir, bert_dir=bert_dir, max_seq_len=max_seq_len
    )

    num_train = int(len(train_input_ids) * (1 - eval_ratio))
    tr_ids = train_input_ids[:num_train]
    tr_masks = train_attention_masks[:num_train]
    tr_labels = train_labels[:num_train]
    ev_ids = train_input_ids[num_train:]
    ev_masks = train_attention_masks[num_train:]
    ev_labels = train_labels[num_train:]
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] "
        f"Train: {len(tr_ids)}  Eval: {len(ev_ids)}  Test: {len(test_input_ids)}"
    )

    _search_state["tr_ids"] = tr_ids
    _search_state["tr_masks"] = tr_masks
    _search_state["tr_labels"] = tr_labels
    _search_state["ev_ids"] = ev_ids
    _search_state["ev_masks"] = ev_masks
    _search_state["ev_labels"] = ev_labels
    _search_state["bert_dir"] = bert_dir
    _search_state["kernel_sizes"] = kernel_sizes
    _search_state["num_filters"] = num_filters
    _search_state["dropout"] = dropout
    _search_state["search_epochs"] = search_epochs
    _search_state["device"] = device

    # ---- Optuna search ---------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting hyperparameter search ({n_trials} trials)")
    print(f"{'='*60}")

    sampler = TPESampler(seed=seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name="bert-textcnn-hparam-search",
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # ---- Results summary -------------------------------------------------------
    best_trial = study.best_trial
    print(f"\n{'='*60}")
    print(f"Hyperparameter search complete")
    print(f"{'='*60}")
    print(f"Best trial: #{best_trial.number + 1}")
    print(f"Best eval accuracy: {best_trial.value:.4f}")
    print(f"Best hyperparameters: {best_trial.params}")

    history_path = os.path.join(log_dir, "hparam_search.csv")
    with open(history_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "lr", "batch_size", "best_eval_acc"])
        for t in study.trials:
            writer.writerow([t.number + 1, t.params["lr"], t.params["batch_size"], t.value])
    print(f"Search history saved to {history_path}")

    # ---- Full training with best hparams ---------------------------------------
    best_lr = best_trial.params["lr"]
    best_batch_size = best_trial.params["batch_size"]

    print(f"\n{'='*60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Full training with best hparams")
    print(f"lr={best_lr:.2e}, batch_size={best_batch_size}, epochs={full_epochs}")
    print(f"{'='*60}")

    train_loader, eval_loader = create_dataloaders(
        tr_ids, tr_masks, ev_ids, ev_masks, tr_labels, ev_labels,
        batch_size=best_batch_size
    )

    model = BertTextCNN(
        bert_dir=bert_dir,
        num_classes=4,
        kernel_sizes=kernel_sizes,
        num_filters=num_filters,
        dropout=dropout,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[{datetime.now().strftime('%H:%M:%S')}] "
          f"Trainable params: {trainable:,} / {total:,}")

    optimizer = Adam(model.parameters(), lr=best_lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss()

    log_path = os.path.join(log_dir, "training_log.csv")
    log_file = open(log_path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["step", "train_loss", "eval_loss", "eval_accuracy"])
    log_file.flush()

    writer.writerow(["# lr", best_lr])
    writer.writerow(["# batch_size", best_batch_size])
    log_file.flush()

    global_step = 0
    best_eval_acc = 0.0

    def evaluate() -> tuple[float, float]:
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for input_ids, attention_mask, labels in eval_loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                total_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return total_loss / total, correct / total

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting full training...")
    for epoch in range(1, full_epochs + 1):
        model.train()
        train_loss_accum = 0.0
        train_steps = 0

        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_accum += loss.item()
            train_steps += 1
            global_step += 1

            if global_step % log_interval == 0:
                avg_train_loss = train_loss_accum / train_steps
                eval_loss, eval_acc = evaluate()

                writer.writerow([global_step, avg_train_loss, eval_loss, eval_acc])
                log_file.flush()

                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    f"Epoch {epoch:2d} | Step {global_step:6d} | "
                    f"Train Loss: {avg_train_loss:.4f} | "
                    f"Eval Loss: {eval_loss:.4f} | Eval Acc: {eval_acc:.4f}"
                )

                train_loss_accum = 0.0
                train_steps = 0
                model.train()

        eval_loss, eval_acc = evaluate()
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] "
            f"=== Epoch {epoch:2d} Finished === "
            f"Eval Loss: {eval_loss:.4f} | Eval Acc: {eval_acc:.4f}"
        )

        old_lr_val = optimizer.param_groups[0]["lr"]
        scheduler.step(eval_loss)
        new_lr_val = optimizer.param_groups[0]["lr"]
        if new_lr_val < old_lr_val:
            print(f"  -> LR reduced: {old_lr_val:.2e} -> {new_lr_val:.2e}")

        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "eval_loss": eval_loss,
                    "eval_accuracy": eval_acc,
                    "num_classes": 4,
                    "kernel_sizes": kernel_sizes,
                    "num_filters": num_filters,
                    "dropout": dropout,
                    "max_seq_len": max_seq_len,
                    "best_hparams": {"lr": best_lr, "batch_size": best_batch_size},
                },
                os.path.join(checkpoint_dir, "best_model.pt"),
            )
            print(f"  -> Best model saved (acc={best_eval_acc:.4f})")

        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            os.path.join(checkpoint_dir, "latest_checkpoint.pt"),
        )

    log_file.close()
    print(
        f"\n[{datetime.now().strftime('%H:%M:%S')}] "
        f"All done. Best eval acc: {best_eval_acc:.4f}. "
        f"Best hparams: lr={best_lr:.2e}, batch_size={best_batch_size}"
    )
    print(f"Training log: {log_path}")
    print(f"Search history: {history_path}")
    print(f"Best model: {os.path.join(checkpoint_dir, 'best_model.pt')}")
    print(f"\nRun 'python evaluate.py' to evaluate on test set.")


if __name__ == "__main__":
    search_and_train()
