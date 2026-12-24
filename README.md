# 🎓 AI 学术导师 Agent (AI Academic Mentor)

基于 LangChain + DeepSeek + Streamlit 搭建的个人 AI 学术导师。

## ✨ 核心功能
- **意图分流**：自动识别搜论文、精读 PDF、概念答疑与前沿动态
- **arXiv 实时检索**：自动将中文问题转为英文关键词并抓取真实论文
- **PDF 全文精读**：直连下载 arXiv 论文全文，按痛点/架构/落地步骤/局限深度拆解
- **多轮对话记忆**：支持针对同一篇论文连续追问

## 🚀 本地运行方式
1. 安装依赖：`pip install -r requirements.txt`
2. 启动网页：`streamlit run app.py`
3. 在左侧边栏填入你的 DeepSeek API Key 即可开始使用