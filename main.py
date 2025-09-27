from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import streamlit as st


load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)


st.title("📝 Paragraph to Notes Generator")
st.markdown("Convert long paragraphs into **concise notes** using Hugging Face models.")


st.write("Input Paragaph")

para = st.text_area("📄 Enter your paragraph:", height=200, placeholder="Paste your paragraph here...")
compression_rate = st.slider("📉 Set Compression Percentage", min_value=10, max_value=90, value=40, step=5)


model=ChatHuggingFace(llm=llm)

template=PromptTemplate(
    template='''You are a note-taking assistant. Your task is to read the following paragraph and generate concise notes.
Paragraph:
{paragraph}

Instructions:
- Compress the paragraph by approximately {compression_rate}%.
- Keep the meaning intact.
- Use short sentences or bullet points if helpful.
- Make the notes easy to understand for quick revision.
- Avoid unnecessary words.',
    input_variables=['paragraph','compression_rate']'''

)

parser=StrOutputParser()

chain=template|model|parser

if st.button("✨Generate Notes"):
    if para.strip():
        with st.spinner("Generating notes... ⏳"):
            result = chain.invoke({"paragraph": para, "compression_rate": compression_rate})
        with st.expander("📌 Generated Notes", expanded=True):
            st.markdown(result)
        st.success("✅ Notes Generated Successfully")
    else:
        st.warning("⚠️ Please enter a paragraph first.")