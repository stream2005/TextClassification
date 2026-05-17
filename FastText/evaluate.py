"""
FastText evaluation script.

Loads the best checkpoint and evaluates on the AG News test set.
Outputs per-class metrics and saves results to CSV.
"""
import os
import csv
from datetime import datetime

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from data_preprocess import load_and_preprocess, load_vocab
from data_loader import AGNewsDataset, collate_fn
from model import FastText


def evaluate(
    checkpoint_path: str = "checkpoints/best_model.pt",
    vocab_path: str = "checkpoints/vocab.pt",
    data_dir: str = "../ag_news/data",
    batch_size: int = 64,
    output_dir: str = "logs",
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(device_str)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Using device: {device}")

    # ---- Load vocab and data -------------------------------------------------
    vocab = load_vocab(vocab_path)
    _, test_ids, _, test_labels, _ = load_and_preprocess(
        data_dir=data_dir, max_size=50000, min_freq=2
    )

    test_dataset = AGNewsDataset(test_ids, test_labels)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # ---- Load model -----------------------------------------------------------
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = FastText(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        num_classes=checkpoint["num_classes"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] "
        f"Loaded checkpoint: epoch={checkpoint['epoch']}, "
        f"eval_acc={checkpoint['eval_accuracy']:.4f}"
    )

    # ---- Evaluate on test set ------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    # Per-class tracking
    class_names = ["World", "Sports", "Business", "Sci/Tech"]
    per_class_correct = [0] * 4
    per_class_total = [0] * 4

    # Confusion matrix counts: confusion[i][j] = true i predicted j
    confusion = [[0] * 4 for _ in range(4)]

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels, offsets in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            offsets = offsets.to(device)

            logits = model(inputs, offsets)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            for i in range(len(labels)):
                true = labels[i].item()
                pred = preds[i].item()
                per_class_correct[true] += int(true == pred)
                per_class_total[true] += 1
                confusion[true][pred] += 1

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    # ---- Compute metrics -----------------------------------------------------
    test_loss = total_loss / total
    test_acc = correct / total

    # Per-class precision, recall, f1
    per_class_precision = []
    per_class_recall = []
    per_class_f1 = []
    for i in range(4):
        tp = confusion[i][i]
        fp = sum(confusion[j][i] for j in range(4)) - tp
        fn = sum(confusion[i][j] for j in range(4)) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class_precision.append(precision)
        per_class_recall.append(recall)
        per_class_f1.append(f1)

    # Macro averages
    macro_precision = sum(per_class_precision) / 4
    macro_recall = sum(per_class_recall) / 4
    macro_f1 = sum(per_class_f1) / 4

    # ---- Print results -------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Test Results")
    print(f"{'='*60}")
    print(f"Test Loss:         {test_loss:.4f}")
    print(f"Test Accuracy:     {test_acc:.4f} ({correct}/{total})")
    print(f"Macro Precision:   {macro_precision:.4f}")
    print(f"Macro Recall:      {macro_recall:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"\nPer-class metrics:")
    print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print(f"{'-'*48}")
    for i in range(4):
        print(
            f"{class_names[i]:<12} {per_class_precision[i]:<12.4f} "
            f"{per_class_recall[i]:<12.4f} {per_class_f1[i]:<12.4f}"
        )

    # Confusion matrix
    print(f"\nConfusion Matrix (rows=true, cols=predicted):")
    print(f"{'':<12} {'World':<8} {'Sports':<8} {'Business':<8} {'Sci/Tech':<8}")
    for i in range(4):
        print(
            f"{class_names[i]:<12} "
            f"{confusion[i][0]:<8} {confusion[i][1]:<8} "
            f"{confusion[i][2]:<8} {confusion[i][3]:<8}"
        )

    # ---- Save results to CSV -------------------------------------------------
    results_path = os.path.join(output_dir, "test_results.csv")
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "class",
                "precision",
                "recall",
                "f1",
                "correct",
                "total",
                "accuracy",
            ]
        )
        for i in range(4):
            writer.writerow(
                [
                    class_names[i],
                    f"{per_class_precision[i]:.4f}",
                    f"{per_class_recall[i]:.4f}",
                    f"{per_class_f1[i]:.4f}",
                    per_class_correct[i],
                    per_class_total[i],
                    f"{per_class_correct[i] / per_class_total[i]:.4f}" if per_class_total[i] > 0 else "N/A",
                ]
            )
        writer.writerow([])
        writer.writerow(["overall"])
        writer.writerow(["metric", "value"])
        writer.writerow(["test_loss", f"{test_loss:.4f}"])
        writer.writerow(["test_accuracy", f"{test_acc:.4f}"])
        writer.writerow(["macro_precision", f"{macro_precision:.4f}"])
        writer.writerow(["macro_recall", f"{macro_recall:.4f}"])
        writer.writerow(["macro_f1", f"{macro_f1:.4f}"])

    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    evaluate()
