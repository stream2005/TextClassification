"""
BERT+TextCNN evaluation script.

Loads the best checkpoint and evaluates on the AG News test set.
Outputs per-class metrics, confusion matrix, and saves results to CSV.
"""
import os
import csv
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_preprocess import load_and_preprocess
from data_loader import AGNewsBertDataset, collate_fn
from model import BertTextCNN


def evaluate(
    checkpoint_path: str = "checkpoints/best_model.pt",
    data_dir: str = "../ag_news/data",
    bert_dir: str = "../bert-base-uncased",
    batch_size: int = 64,
    output_dir: str = "logs",
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(device_str)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Using device: {device}")

    # ---- Load checkpoint ----------------------------------------------------
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    max_seq_len = checkpoint.get("max_seq_len", 128)

    # ---- Load test data ------------------------------------------------------
    _, _, test_input_ids, test_attention_masks, _, test_labels = load_and_preprocess(
        data_dir=data_dir, bert_dir=bert_dir, max_seq_len=max_seq_len
    )

    test_dataset = AGNewsBertDataset(test_input_ids, test_attention_masks, test_labels)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # ---- Load model -----------------------------------------------------------
    model = BertTextCNN(
        bert_dir=bert_dir,
        num_classes=checkpoint["num_classes"],
        kernel_sizes=checkpoint.get("kernel_sizes", (3, 4, 5)),
        num_filters=checkpoint.get("num_filters", 100),
        dropout=checkpoint.get("dropout", 0.5),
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

    class_names = ["World", "Sports", "Business", "Sci/Tech"]
    per_class_correct = [0] * 4
    per_class_total = [0] * 4
    confusion = [[0] * 4 for _ in range(4)]

    with torch.no_grad():
        for input_ids, attention_mask, labels in test_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            logits = model(input_ids, attention_mask)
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

    # ---- Compute metrics -----------------------------------------------------
    test_loss = total_loss / total
    test_acc = correct / total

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

    macro_precision = sum(per_class_precision) / 4
    macro_recall = sum(per_class_recall) / 4
    macro_f1 = sum(per_class_f1) / 4

    # ---- Print results -------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"BERT+TextCNN Test Results")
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
        writer.writerow(["class", "precision", "recall", "f1", "correct", "total", "accuracy"])
        for i in range(4):
            writer.writerow([
                class_names[i],
                f"{per_class_precision[i]:.4f}",
                f"{per_class_recall[i]:.4f}",
                f"{per_class_f1[i]:.4f}",
                per_class_correct[i],
                per_class_total[i],
                f"{per_class_correct[i] / per_class_total[i]:.4f}" if per_class_total[i] > 0 else "N/A",
            ])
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
