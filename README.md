# 文本分类架构在 AG News 数据集上的对比研究

从浅层词嵌入到冻结 BERT + 注意力增强 BiLSTM 的六种文本分类模型系统对比。

## 目录结构

```
textClassifier/
├── FastText/                  # FastText 模型
├── TextCNN/                   # TextCNN 模型 (Kim 2014)
├── LSTM/                      # BiLSTM 模型
├── BERT_TextCNN/              # BERT + TextCNN 模型
├── BERT_LSTM/                 # BERT + BiLSTM 基线模型
├── BERT_LSTM_PRO/             # 注意力增强 BERT + BiLSTM（提出模型）
├── ag_news/                   # AG News 数据集
├── bert-base-uncased/         # 本地 BERT 权重
└── 任务二报告.pdf
```

每个模型目录包含相同的文件结构：
```
BERT_LSTM_PRO/
├── data_preprocess.py    # 数据预处理（BERT tokenize 或构建词表）
├── data_loader.py        # DataLoader 与 collate_fn
├── model.py              # 模型定义
├── train.py              # 训练 + 验证循环
└── evaluate.py           # 测试集评估 + 指标输出
```

## 环境依赖

```
Python >= 3.8
torch >= 2.0
transformers >= 4.30
pandas
numpy
scikit-learn
matplotlib
```

## 使用方法

### 1. 准备数据

将 AG News 数据集放置于 `ag_news/` 下，BERT 预训练权重放置于 `bert-base-uncased/` 下。

数据格式（CSV）：三列 `"label","title","description"`，标签 1-4 分别对应 World、Sports、Business、Sci/Tech。

### 2. 训练模型

```bash
cd BERT_LSTM_PRO
python train.py
```

训练配置：
- 优化器：Adam（weight_decay=1e-5）
- 学习率调度：ReduceLROnPlateau（factor=0.5, patience=1）
- 损失函数：CrossEntropyLoss
- 轮数：10 epoch
- 训练/验证划分：90% / 10%
- 随机种子：42

验证准确率最高的模型检查点将自动保存。

### 3. 评估模型

```bash
cd BERT_LSTM_PRO
python evaluate.py
```

输出测试集上的准确率、宏平均精确率/召回率/F1、各类别 F1 分数，以及混淆矩阵。
