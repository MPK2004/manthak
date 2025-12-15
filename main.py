import os
import shutil
import sqlite3
import uuid
from datetime import datetime
from typing import List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- CONFIG ---
DB_DIR = "./chroma_db_v2"
SQLITE_DB = "chat_history.db"

embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatOllama(model="llama3.2", temperature=0)

vector_db = Chroma(
    persist_directory=DB_DIR, 
    embedding_function=embedding_function
)

# --- DATABASE SETUP ---
def init_db():
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS chats 
                 (id TEXT PRIMARY KEY, title TEXT, is_pinned INTEGER DEFAULT 0, created_at TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS messages 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, sender TEXT, content TEXT, timestamp TEXT)''')
    conn.commit()
    conn.close()

init_db()

# --- MODELS ---
class ChatSession(BaseModel):
    id: str
    title: str
    is_pinned: bool
    created_at: str

class Message(BaseModel):
    sender: str
    content: str

# --- ENDPOINTS ---

@app.post("/chat/new")
async def create_chat():
    session_id = str(uuid.uuid4())
    title = "New Research"
    timestamp = datetime.now().isoformat()
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute("INSERT INTO chats (id, title, is_pinned, created_at) VALUES (?, ?, 0, ?)", 
              (session_id, title, timestamp))
    conn.commit()
    conn.close()
    return {"id": session_id, "title": title, "is_pinned": False}

@app.get("/chats")
async def get_chats():
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute("SELECT id, title, is_pinned, created_at FROM chats ORDER BY is_pinned DESC, created_at DESC")
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1], "is_pinned": bool(r[2]), "created_at": r[3]} for r in rows]

@app.post("/upload")
async def upload_document(session_id: str = Form(...), file: UploadFile = File(...)):
    file_location = f"temp_{file.filename}"
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    loader = PyPDFLoader(file_location)
    documents = loader.load()
    
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute("SELECT title FROM chats WHERE id=?", (session_id,))
    row = c.fetchone()
    if row and row[0] == "New Research":
        new_title = file.filename.replace(".pdf", "")
        c.execute("UPDATE chats SET title=? WHERE id=?", (new_title, session_id))
        conn.commit()
    conn.close()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    
    for doc in texts:
        doc.metadata["session_id"] = session_id
        doc.metadata["source"] = file.filename

    vector_db.add_documents(texts)
    os.remove(file_location)
    
    return {"status": "success", "message": f"Added {file.filename}."}

@app.get("/ask")
async def ask_question(query: str, session_id: str):
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute("INSERT INTO messages (session_id, sender, content, timestamp) VALUES (?, 'user', ?, ?)", 
              (session_id, query, datetime.now().isoformat()))
    conn.commit()

    strict_template = """You are a strict research assistant. Use ONLY the following pieces of context to answer the question at the end. 
    If the answer is NOT found in the context below, simply state: "I cannot find the answer in the provided documents."
    DO NOT use your own outside knowledge.
    
    Context:
    {context}
    
    Question: {question}
    
    Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate.from_template(strict_template)

    retriever = vector_db.as_retriever(
        search_kwargs={
            "k": 3,
            "filter": {"session_id": session_id} 
        }
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm, 
        chain_type="stuff", 
        retriever=retriever,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    
    
    response = qa_chain.invoke(query)
    answer = response['result']

    c.execute("INSERT INTO messages (session_id, sender, content, timestamp) VALUES (?, 'ai', ?, ?)", 
              (session_id, answer, datetime.now().isoformat()))
    conn.commit()
    conn.close()
    
    return {"answer": answer}

@app.get("/chat/{session_id}/history")
async def get_history(session_id: str):
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute("SELECT sender, content FROM messages WHERE session_id=? ORDER BY id ASC", (session_id,))
    rows = c.fetchall()
    conn.close()
    return [{"sender": r[0], "content": r[1]} for r in rows]

@app.delete("/chat/{session_id}")
async def delete_chat(session_id: str):
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute("DELETE FROM chats WHERE id=?", (session_id,))
    c.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
    conn.commit()
    conn.close()
    return {"status": "deleted"}

@app.put("/chat/{session_id}/pin")
async def toggle_pin(session_id: str):
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute("UPDATE chats SET is_pinned = NOT is_pinned WHERE id=?", (session_id,))
    conn.commit()
    conn.close()
    return {"status": "toggled"}

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_root():
    with open("static/index.html") as f:
        return HTMLResponse(content=f.read())
    

class RenameRequest(BaseModel):
    new_title: str

@app.put("/chat/{session_id}/rename")
async def rename_chat(session_id: str, request: RenameRequest):
    conn = sqlite3.connect(SQLITE_DB)
    c = conn.cursor()
    c.execute("UPDATE chats SET title=? WHERE id=?", (request.new_title, session_id))
    conn.commit()
    conn.close()
    return {"status": "renamed", "new_title": request.new_title}