import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- SETTINGS ----------------

CHUNK_SIZE = 500        # Size of text chunks
CHUNK_OVERLAP = 50      # Overlap between chunks

TOP_K = 5               # Top K retrieved documents before re-ranking
TOP_N = 2              # Top N documents to use after re-ranking

# ---------------- TITLE ----------------

st.title("Simple RAG Chatbot")

# ---------------- LOAD SYSTEM ----------------

@st.cache_resource
def load_system():
    """
    Load documents, split them, create FAISS vectorstore,
    and load the reranker and LLM.
    """
    # Load text file
    loader = TextLoader("sample.txt")
    documents = loader.load()

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create vector database
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    # Load re-ranker model
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Load LLM model (T5)
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

    return retriever, reranker, tokenizer, model

# Load system components
retriever, reranker, tokenizer, model = load_system()

# ---------------- USER INPUT ----------------

question = st.text_input("Ask a question:")

# ---------------- ANSWER ----------------

if question:
    # Step 1: Retrieve top-K documents
    docs = retriever.invoke(question)

    if not docs:
        st.write("No documents retrieved!")
    else:
        # Step 2: Re-rank retrieved documents
        pairs = [(question, d.page_content) for d in docs]
        scores = reranker.predict(pairs)

        # Sort documents by score (descending) and select top-N
        scored_docs = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)[:TOP_N]

        # Step 3: Combine top-N documents into context
        context = "\n\n".join(d.page_content for _, d in scored_docs)

        # Step 4: Prepare prompt for LLM
        prompt = f"""
Answer the question in complete detail using only the context below.
Do not add information that is not present in the context.

Use the context.

Context:
{context}

Question:
{question}

Answer:
"""

        # Step 5: Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

        # Step 6: Generate answer
        outputs = model.generate(**inputs,max_new_tokens=250, do_sample=True,temperature=0.3)
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)


        # Step 7: Display answer and context
        st.write("Answer:")
        st.write(answer)

        st.write("Context used:")
        for _, doc in scored_docs:
         st.write(doc.page_content)
         st.write("---")