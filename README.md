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
---

# 🧠 DocuMind - 智能文档分析助手

上传文档，AI将帮您分析、摘要和问答。

## 功能

- 📄 支持PDF、Word、TXT文档上传
- 🔍 智能文档解析
- 📝 自动生成摘要
- 🤖 AI模型：GPT-2（1.5B参数）
- 🌐 中英文双语支持

## 技术栈

- **界面框架**：Gradio
- **AI模型**：GPT-2（Hugging Face Transformers）
- **文档解析**：PyPDF2, python-docx

## 黑客马拉松要求

- ✅ 使用≤32B参数的AI模型（GPT-2，1.5B参数）
- ✅ 使用Hugging Face生态系统
- ✅ 部署到Hugging Face Spaces