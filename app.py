import re
import os
import ssl
import urllib.request
import arxiv
import streamlit as st
from pypdf import PdfReader
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# ==========================================
# 1. 页面基础设置
# ==========================================
st.set_page_config(page_title="AI 学术导师", page_icon="🎓", layout="centered")
st.title("🎓 你的 AI 专属学术导师")
st.caption("支持意图分流 · 实时查 arXiv 论文 · 全文 PDF 精读 · 多轮对话记忆")

# ==========================================
# 2. 左侧边栏（填密钥、选模型、清空记忆）
# ==========================================
with st.sidebar:
    st.header("⚙️ 导师设置")
    # 本地自用可以把你的 sk- 密钥填进 value="" 里免得每次输入；以后上传 GitHub 前记得删空！
    api_key = st.text_input(
        "DeepSeek API Key",
        value="",
        type="password",
        placeholder="请输入 sk- 开头的密钥"
    )
    model_name = st.selectbox("选择模型", ["deepseek-flash", "deepseek-chat"], index=0)

    st.divider()
    if st.button("🧹 清空对话记忆", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.markdown(
        "**💡 试试这样问我：**\n"
        "- 帮我搜几篇关于 AI Agent 记忆机制的论文\n"
        "- 帮我精读论文 `2312.10793`\n"
        "- 刚才第 3 步我没听懂，能举个生活例子吗？\n"
        "- 用大白话解释一下什么是 RAG"
    )

# 初始化聊天记录（界面展示用）和 LangChain 记忆（给模型看）
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ==========================================
# 3. 渲染历史聊天记录
# ==========================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ==========================================
# 4. 接收用户输入并执行 Agent 逻辑
# ==========================================
if user_input := st.chat_input("输入你想问的 AI 概念、想搜的论文，或直接发 arXiv 编号..."):
    if not api_key:
        st.warning("👈 请先在左侧边栏填入你的 DeepSeek API Key 再开始聊天哦！")
        st.stop()

    # 界面显示用户消息
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 初始化 DeepSeek 大脑
    llm = ChatDeepSeek(model=model_name, api_key=api_key)
    chat_history = st.session_state.chat_history

    # 导师回复气泡
    with st.chat_message("assistant"):
        # 可折叠的“思考与工具执行”过程框
        with st.status("导师正在思考并调度工具...", expanded=True) as status:
            # --- 路由分诊台 ---
            router_prompt = ChatPromptTemplate.from_messages([
                ("system",
                 """分析用户的最新请求，判断它属于以下哪一类，只输出对应的英文单词，不要输出其他任何字：
- 如果用户输入中包含新的 arXiv 链接、论文编号（如 2312.10793），且要求精读/下载/拆解，输出：deep_read
- 如果是泛泛地搜论文、查论文、找文献推荐，输出：paper
- 如果是问AI原理、名词解释、概念不懂，或者是针对刚才已经讲过的论文/概念继续追问，输出：theory
- 如果是问最新动态、行业新闻、技术趋势，输出：news"""),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "用户请求：{request}")
            ])
            intent = (router_prompt | llm | StrOutputParser()).invoke({
                "request": user_input,
                "chat_history": chat_history
            }).strip().lower()
            st.write(f"🧭 **意图分流**：已进入 `{intent}` 模式")

            # 准备最终要流式输出的链条和参数
            final_chain = None
            invoke_args = None
            direct_reply = None

            # --- 路线 1：全文精读 PDF ---
            if "deep_read" in intent:
                match = re.search(r'\d{4}\.\d{4,5}', user_input)
                if not match:
                    direct_reply = "导师提醒：请把你想精读的 arXiv 论文链接（或像 `2312.10793` 这样的编号）发给我，我才能去下载全文哦！"
                else:
                    paper_id = match.group(0)
                    pdf_path = f"paper_{paper_id}.pdf"
                    try:
                        if not os.path.exists(pdf_path):
                            st.write(f"📥 正在直连下载论文 `{paper_id}` 的完整 PDF...")
                            pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"
                            req = urllib.request.Request(pdf_url, headers={"User-Agent": "Mozilla/5.0"})
                            with urllib.request.urlopen(req, context=ssl._create_unverified_context()) as response, open(pdf_path, "wb") as out_file:
                                out_file.write(response.read())
                        else:
                            st.write(f"📂 检测到本地已有缓存 `{pdf_path}`，直接读取...")

                        st.write("📖 正在提取全文并拆解干货...")
                        reader = PdfReader(pdf_path)
                        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
                        paper_content = full_text[:35000]

                        deep_prompt = ChatPromptTemplate.from_messages([
                            ("system",
                             "你是一位顶级的AI学术导师。你刚刚通读了这篇论文的完整正文，请不要只复述摘要，"
                             "而是针对用户的要求，把论文的干货彻底讲透。\n\n"
                             "请按以下结构拆解：\n"
                             "1. **核心痛点**：以前的方法到底卡在哪里？\n"
                             "2. **总体架构**：这篇论文设计了一套什么系统/框架来解决它？\n"
                             "3. **具体落地步骤（重点）**：一步一步讲清楚它是怎么实现的（包括核心模块、数据怎么流转、关键算法逻辑）。\n"
                             "4. **启发与局限**：学完这篇论文，最值得借鉴的思路是什么？它还有什么缺点？"),
                            MessagesPlaceholder(variable_name="chat_history"),
                            ("human", "用户要求：{request}\n\n论文正文内容：\n{content}")
                        ])
                        final_chain = deep_prompt | llm | StrOutputParser()
                        invoke_args = {"request": user_input, "content": paper_content, "chat_history": chat_history}
                    except Exception as e:
                        direct_reply = f"下载或读取 PDF 时出错了：{e}"

            # --- 路线 2：arXiv 海选搜论文 ---
            elif "paper" in intent:
                keyword_prompt = ChatPromptTemplate.from_messages([
                    ("system",
                     "请结合对话上下文，把用户的AI论文查询需求提炼成 2 到 4 个最精准的英文学术搜索关键词（用于 arXiv 搜索）。"
                     "只输出英文关键词，用空格隔开，不要输出任何其他废话。"),
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "用户需求：{request}")
                ])
                keywords = (keyword_prompt | llm | StrOutputParser()).invoke({
                    "request": user_input,
                    "chat_history": chat_history
                }).strip()
                st.write(f"🔍 正在去 arXiv 检索英文关键词：`{keywords}` ...")

                client = arxiv.Client()
                search = arxiv.Search(query=keywords, max_results=3, sort_by=arxiv.SortCriterion.Relevance)
                papers_info = ""
                for i, result in enumerate(client.results(search), 1):
                    papers_info += (
                        f"论文{i}：\n- 标题：{result.title}\n"
                        f"- 发布日期：{result.published.strftime('%Y-%m-%d')}\n"
                        f"- 链接：{result.entry_id}\n- 英文摘要：{result.summary}\n\n"
                    )

                if not papers_info:
                    direct_reply = "抱歉，我在 arXiv 上暂时没搜到相关论文，你可以换个关键词试试。"
                else:
                    st.write("✅ 已抓取到 3 篇真实论文，正在整理中文导读...")
                    explain_prompt = ChatPromptTemplate.from_messages([
                        ("system",
                         "你是一位顶级的AI学术导师。请根据下面从 arXiv 实时查到的真实论文资料，简要介绍这几篇论文，"
                         "列出中文标题、原英文标题、日期和链接，并提醒用户：如果对哪篇感兴趣，可以直接把链接或编号发给你进行【全文精读】。"),
                        MessagesPlaceholder(variable_name="chat_history"),
                        ("human", "用户需求：{request}\n\n论文资料：\n{papers}")
                    ])
                    final_chain = explain_prompt | llm | StrOutputParser()
                    invoke_args = {"request": user_input, "papers": papers_info, "chat_history": chat_history}

            # --- 路线 3：前沿新闻 ---
            elif "news" in intent:
                news_prompt = ChatPromptTemplate.from_messages([
                    ("system", "你是一位紧跟AI行业前沿的科技观察员。请结合上下文，客观梳理用户关心的最新技术趋势或行业动态。"),
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "{request}")
                ])
                final_chain = news_prompt | llm | StrOutputParser()
                invoke_args = {"request": user_input, "chat_history": chat_history}

            # --- 路线 4：概念答疑 / 论文追问（默认） ---
            else:
                theory_prompt = ChatPromptTemplate.from_messages([
                    ("system",
                     "你是一位极其耐心、擅长把复杂AI概念讲成大白话的导师。请结合之前的对话历史，"
                     "用生活中的类比来解答用户的问题（如果用户在追问刚才讲过的论文细节，请直接接着刚才的内容展开讲透），"
                     "并在回答最后提出1个启发性的小问题。"),
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "{request}")
                ])
                final_chain = theory_prompt | llm | StrOutputParser()
                invoke_args = {"request": user_input, "chat_history": chat_history}

            status.update(label=f"处理完成（{intent} 模式）", state="complete", expanded=False)

        # 流式打字机输出最终回答
        if direct_reply:
            st.markdown(direct_reply)
            answer = direct_reply
        else:
            answer = st.write_stream(final_chain.stream(invoke_args))

    # 保存对话到界面记录和 LangChain 记忆（保留最近 10 条 / 5 轮）
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    st.session_state.chat_history.append(AIMessage(content=answer))
    if len(st.session_state.chat_history) > 10:
        st.session_state.chat_history = st.session_state.chat_history[-10:]