import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA

# Secure API key
os.environ["OPENAI_API_KEY"] = "sk-...2HEA"

# 1️⃣ Load PDF
loader = PyPDFLoader("./Anything.pdf")
documents = loader.load()

# 2️⃣ Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
docs = text_splitter.split_documents(documents)

# 3️⃣ Create embeddings
embeddings = OpenAIEmbeddings()

# 4️⃣ Store in FAISS
vectorstore = FAISS.from_documents(docs, embeddings)

# 5️⃣ Create retriever
retriever = vectorstore.as_retriever()

# 6️⃣ Create LLM
llm = ChatOpenAI(model="gpt-3.5-turbo")

# 7️⃣ Create RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

# 8️⃣ Ask question
query = "What is the main topic of the document?"
response = qa_chain.run(query)

print(response)