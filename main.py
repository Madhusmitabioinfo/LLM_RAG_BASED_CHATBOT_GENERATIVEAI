# =============================
# SIMPLE RAG + EVALUATION with Re-Ranking
# =============================

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from transformers import pipeline
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# =============================
# LOAD API KEY                                #Load api key->load doc->split test->Vector Database->Retrievre->Re ranking->Prompt->Load llm->LLM generate answer->Evalutauon
# =============================

load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")

# =============================
# LOAD DOCUMENT
# =============================

print("Loading document...")
loader = TextLoader("sample.txt")
documents = loader.load()

# =============================
# SPLIT TEXT
# =============================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)

# =============================
# CREATE embedding and VECTOR DATABASE
# =============================

print("Creating database...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 8}  # top-k retrieval
)
#Re ranking 
# =============================
# LOAD HF GENERATION MODEL
# =============================

print("Loading generator model...")
# Load tokenizer and model directly
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")


# =============================
# LOAD CROSS-ENCODER RE-RANKER
# =============================

print("Loading re-ranker model...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# =============================
# EVALUATION FUNCTIONS
# =============================

def clean_text(text):
    text = text.lower()
    text = text.replace("-", " ")
    text = text.replace(".", "")
    text = text.replace(",", "")
    text = text.strip()
    return text

def calculate_accuracy(correct, generated):
    correct_words = clean_text(correct).split()
    generated_words = clean_text(generated).split()
    if len(correct_words) == 0:
        return 0
    match = sum(1 for word in correct_words if word in generated_words)
    return match / len(correct_words)

def calculate_bleu(reference, candidate):
    reference_tokens = clean_text(reference).split()
    candidate_tokens = clean_text(candidate).split()
    if len(candidate_tokens) == 0:
        return 0
    smoothie = SmoothingFunction().method1
    score = sentence_bleu(
        [reference_tokens],
        candidate_tokens,
        weights=(1, 0, 0, 0),
        smoothing_function=smoothie
    )
    return score

# =============================
# TEST QUESTIONS
# =============================

test_set = [
    {"question": "Where is Sikkim located?", "answer": "Indo-Himalayan Mountain"},
    {"question": "What does Sikkim contain?", "answer": "bio-diversity of ancient ancestry"}
]

# =============================
# RUN EVALUATION
# =============================

print("\nStarting Evaluation\n")

for item in test_set:
    question = item["question"]
    correct_answer = item["answer"]

    # Step 1: Retrieve top-k documents
    docs = retriever.invoke(question)

    # Step 2: Re-rank using cross-encoder
    if docs:
        scores = reranker.predict([(question, d.page_content) for d in docs])
        docs = [d for _, d in sorted(zip(scores, docs), reverse=True)]

    # Step 3: Use only top document for context
    context = docs[0].page_content

    # Step 4: Prepare prompt
    prompt = f"""
    Answer the question in complete detail using only the context below.
Do not add information that is not present in the context.
Context:
{context}

Question:
{question}

Answer:
"""

    # Step 5: Tokenize and generate answer
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        do_sample=True,
        temperature=0.3
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Step 6: Evaluate
    acc = calculate_accuracy(correct_answer, answer)
    bleu = calculate_bleu(correct_answer, answer)

    # Step 7: Print EACH question result
    print("Question:", question)
    print("Correct Answer:", correct_answer)
    print("Generated Answer:", answer)
    print("Accuracy:", round(acc, 2))
    print("BLEU Score:", round(bleu, 2))
    print()