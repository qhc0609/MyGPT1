# MyGPT1：从零构建大语言模型

从零编写代码，完成一个可训练、可推理、可生成文本的 GPT 模型。核心模块自行实现，PyTorch 只负责张量计算与自动求导。

## 当前进度

- DEV-001：工程初始化与项目骨架（已完成）
- DEV-002：自研字符级 Tokenizer（已完成）
- DEV-003：训练语料准备与数据预处理（已完成）

## 目录结构

```
MyGPT1/
├── configs/                 模型与训练配置
├── data/raw/                原始语料
├── data/processed/          处理后的词表与数据
├── tokenizer/               字符级 Tokenizer
├── model/                   GPT 核心网络结构
├── training/                数据集、训练与 checkpoint
├── inference/               文本生成
├── tests/                   单元测试
├── train.py                 训练入口
└── generate.py              推理入口
```

## DEV-002 运行方式

```bash
python tokenizer/build_vocab.py
python tests/test_tokenizer.py
```

预期输出：

```
Vocabulary Size: 82
Vocabulary saved: data/processed/vocab.json
Vocabulary build completed!
Encode Decode: PASS
Unknown Character: PASS
Vocabulary Size: PASS
All Tokenizer Tests Passed!
```

## DEV-003 运行方式

```bash
python data/prepare_data.py
```

预期输出：

```
Vocabulary Size: 126
Train Tokens: 7748
Validation Tokens: 861
Train UNK: 0
Validation UNK: 0
Dataset Preparation: PASS
```

## 开发原则

先实现、再验证、再理解、再优化。每个模块独立实现、独立测试、独立验收，最终组合成完整 GPT。
