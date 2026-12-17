import os, time
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

start = time.time()

# STEP 1: Read every page of every insurance PDF in the workspace
base_dir = os.path.dirname(os.path.abspath(__file__))
pdf_files = sorted(file for file in os.listdir(base_dir) if file.lower().endswith(".pdf"))
print("PDFs found:", len(pdf_files))

docs = []
for file in pdf_files:
    reader = PdfReader(os.path.join(base_dir, file))
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            docs.append(Document(page_content=text,
                                 metadata={"source": file, "page": i + 1}))
print("Pages loaded:", len(docs))

# STEP 2: Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print("Chunks:", len(chunks))

# STEP 3: Embed in small batches
embeddings = OllamaEmbeddings(model="nomic-embed-text")
batch_size = 50

# The first batch creates the FAISS index
db = FAISS.from_documents(chunks[:batch_size], embeddings)
print(f"Saved {min(batch_size, len(chunks))} / {len(chunks)} chunks")

# The other batches are added to it
for i in range(batch_size, len(chunks), batch_size):
    db.add_documents(chunks[i:i + batch_size])
    print(f"Saved {min(i + batch_size, len(chunks))} / {len(chunks)} chunks")

# STEP 4: Save to disk (FAISS keeps everything in memory until you save)
db.save_local(os.path.join(base_dir, "faiss_db"))
print(f"Done in {time.time() - start:.0f} seconds")


