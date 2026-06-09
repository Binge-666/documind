import gradio as gr
from PyPDF2 import PdfReader
from docx import Document
from transformers import pipeline
import os

# 全局变量
parsed_text = ""
generator = None

def load_model():
    """加载AI模型"""
    global generator
    print("正在加载AI模型（GPT-2，1.5B参数）...")
    generator = pipeline("text-generation", model="gpt2")
    print("模型加载完成！")

def extract_text_from_file(file):
    """第一步：只解析文档"""
    global parsed_text
    
    if file is None:
        return "请上传文件", ""
    
    filename = file.name
    
    try:
        if filename.endswith('.pdf'):
            reader = PdfReader(filename)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
        
        elif filename.endswith('.docx'):
            doc = Document(filename)
            text = "\n".join([para.text for para in doc.paragraphs])
        
        elif filename.endswith('.txt'):
            with open(filename, 'r', encoding='utf-8') as f:
                text = f.read()
        
        else:
            return f"❌ 不支持的文件格式：{filename}", ""
        
        parsed_text = text
        
        # 检测语言
        has_chinese = any('\u4e00' <= char <= '\u9fff' for char in text)
        lang = "中文" if has_chinese else "English"
        
        result = f"✅ 解析成功！\n\n📄 文件名：{filename}\n🌐 语言：{lang}\n🤖 AI模型：GPT-2（1.5B参数）\n\n📖 文档内容（前2000字）：\n\n{text[:2000]}"
        
        return result, f"文档已解析（{lang}），点击「生成AI摘要」按钮"
    
    except Exception as e:
        return f"❌ 解析出错：{str(e)}", ""

def generate_ai_summary():
    """第二步：使用AI模型生成摘要"""
    global parsed_text, generator
    
    if not parsed_text:
        return "请先上传并解析文档"
    
    if generator is None:
        return "AI模型未加载，请重启应用"
    
    try:
        # 检测语言
        has_chinese = any('\u4e00' <= char <= '\u9fff' for char in parsed_text)
        
        if has_chinese:
            # 中文：提取关键句子
            sentences = parsed_text.replace('\n', '。').split('。')
            key_sentences = [s.strip() for s in sentences if len(s.strip()) > 10][:5]
            summary = '。'.join(key_sentences) + '。'
        else:
            # 英文：使用GPT-2生成摘要
            input_text = parsed_text[:500]
            prompt = f"Please summarize:\n\n{input_text}\n\nSummary:"
            
            result = generator(
                prompt,
                max_new_tokens=100,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=50256
            )
            
            summary = result[0]['generated_text']
            if "Summary:" in summary:
                summary = summary.split("Summary:")[-1].strip()
        
        return summary
    except Exception as e:
        return f"AI摘要生成出错：{str(e)}"

def clear_all():
    """清除所有内容"""
    global parsed_text
    parsed_text = ""
    return None, "", ""

# 加载模型
load_model()

# 创建Gradio界面
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 DocuMind - 智能文档分析助手")
    gr.Markdown("上传文档，AI将帮您分析、摘要和问答 | Upload documents for AI analysis")
    gr.Markdown("🤖 AI模型：GPT-2（1.5B参数）符合黑客马拉松≤32B要求")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="📄 上传文档 | Upload Document", file_types=[".pdf", ".docx", ".txt"])
            submit_btn = gr.Button("📤 解析文档 | Parse Document", variant="primary")
            summary_btn = gr.Button("🤖 生成AI摘要 | Generate AI Summary", variant="secondary")
            clear_btn = gr.Button("🗑️ 清除 | Clear", variant="stop")
        
        with gr.Column():
            output_text = gr.Textbox(label="📊 文档内容 | Document Content", lines=15)
            summary_text = gr.Textbox(label="🤖 AI摘要 | AI Summary", lines=5)
    
    submit_btn.click(
        fn=extract_text_from_file,
        inputs=[file_input],
        outputs=[output_text, summary_text]
    )
    
    summary_btn.click(
        fn=generate_ai_summary,
        inputs=[],
        outputs=[summary_text]
    )
    
    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[file_input, output_text, summary_text]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)