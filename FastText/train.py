"""
FastText training script for AG News classification.

Logs training loss and eval loss/accuracy every K steps to CSV.
Saves model and optimizer checkpoints.
Uses Adam optimizer with ReduceLROnPlateau scheduler.
"""
import os
import csv
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from data_preprocess import load_and_preprocess, save_vocab
from data_loader import create_dataloaders
from model import FastText


def train(
    # Data
    data_dir: str = "../ag_news/data",
    vocab_size: int = 50000,
    min_freq: int = 2,
    eval_ratio: float = 0.1,
    # Model
    embedding_dim: int = 100,
    # Training
    batch_size: int = 64,
    num_epochs: int = 10,
    lr: float = 0.001,
    weight_decay: float = 1e-5,
    log_interval: int = 100,
    # Output
    checkpoint_dir: str = "checkpoints",
    log_dir: str = "logs",
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    device = torch.device(device_str)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Using device: {device}")

    # ---- Load & preprocess ---------------------------------------------------
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading data...")
    train_ids, test_ids, train_labels, test_labels, vocab = load_and_preprocess(
        data_dir=data_dir, max_size=vocab_size, min_freq=min_freq
    )

    # Split train into train/eval
    num_train = int(len(train_ids) * (1 - eval_ratio))
    tr_ids = train_ids[:num_train]
    tr_labels = train_labels[:num_train]
    ev_ids = train_ids[num_train:]
    ev_labels = train_labels[num_train:]
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] "
        f"Train: {len(tr_ids)}  Eval: {len(ev_ids)}  Test: {len(test_ids)}  Vocab: {len(vocab)}"
    )

    save_vocab(vocab, os.path.join(checkpoint_dir, "vocab.pt"))

    train_loader, eval_loader = create_dataloaders(
        tr_ids, ev_ids, tr_labels, ev_labels, batch_size=batch_size
    )

    # ---- Model, optimizer, scheduler, loss -----------------------------------
    model = FastText(
        vocab_size=len(vocab),
        embedding_dim=embedding_dim,
        num_classes=4,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss()

    # ---- Logging -------------------------------------------------------------
    log_path = os.path.join(log_dir, "training_log.csv")
    log_file = open(log_path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["step", "train_loss", "eval_loss", "eval_accuracy"])
    log_file.flush()

    global_step = 0
    best_eval_acc = 0.0

    def evaluate() -> tuple[float, float]:
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels, offsets in eval_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                offsets = offsets.to(device)
                logits = model(inputs, offsets)
                loss = criterion(logits, labels)
                total_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return total_loss / total, correct / total

    # ---- Training loop -------------------------------------------------------
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting training...")
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss_accum = 0.0
        train_steps = 0

        for inputs, labels, offsets in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            offsets = offsets.to(device)

            optimizer.zero_grad()
            logits = model(inputs, offsets)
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

        # End of epoch evaluation
        eval_loss, eval_acc = evaluate()
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] "
            f"=== Epoch {epoch:2d} Finished === "
            f"Eval Loss: {eval_loss:.4f} | Eval Acc: {eval_acc:.4f}"
        )

        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(eval_loss)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr < old_lr:
            print(f"  -> LR reduced: {old_lr:.2e} -> {new_lr:.2e}")

        # Save best model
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
                    "vocab_size": len(vocab),
                    "embedding_dim": embedding_dim,
                    "num_classes": 4,
                },
                os.path.join(checkpoint_dir, "best_model.pt"),
            )
            print(f"  -> Best model saved (acc={best_eval_acc:.4f})")

        # Save latest checkpoint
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
        f"[{datetime.now().strftime('%H:%M:%S')}] "
        f"Training complete. Best eval acc: {best_eval_acc:.4f}. Log: {log_path}"
    )


if __name__ == "__main__":
    train()
