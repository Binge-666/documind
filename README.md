---
title: DocuMind
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: true
license: mit
hardware: zero-a100
---

# 🧠 DocuMind - Smart Document Analyzer

> AI-powered document analysis and OCR tool | AI驱动的文档分析与OCR工具

## ✨ Features | 功能特性

| Feature | Description | 技术 |
|---------|-------------|------|
| 📄 Document Analysis | Parse PDF, Word, TXT files | PyPDF2, python-docx |
| 🤖 AI Summary | Generate intelligent summaries | GPT-2 (1.5B) |
| 🔍 OCR Recognition | Extract text from images | EasyOCR |
| 🌐 Bilingual | Chinese & English support | - |

## 🚀 Quick Start | 快速开始

```bash
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860 | 打开 http://localhost:7860

## 📋 Requirements | 要求

- ✅ AI Model ≤ 32B params (GPT-2: 1.5B)
- ✅ Hugging Face ecosystem
- ✅ Deployed on HF Spaces

## 🛠️ Tech Stack | 技术栈

- **UI**: Gradio
- **NLP**: GPT-2 (Hugging Face Transformers)
- **OCR**: EasyOCR
- **Document**: PyPDF2, python-docx

## 📄 License

MIT
