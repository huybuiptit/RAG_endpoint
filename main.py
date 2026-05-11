from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import uuid

# Các thư viện hỗ trợ RAG
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

app = FastAPI()

# 1. Khởi tạo Embedding Model (Dùng model nhẹ để chạy local mượt mà)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Khởi tạo Vector DB trống
# Lưu ý: Trong thực tế bạn có thể lưu/tải từ disk. Ở đây ta khởi tạo trong RAM.
vector_db = None

# --- Schemas theo yêu cầu đề bài ---

class UploadRequest(BaseModel):
    doc_id: Optional[str] = None
    text: str

class UploadResponse(BaseModel):
    status: str
    doc_id: Optional[str] = None
    chunks: int

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    sources: List[str] = []

# --- Helper Functions ---

def call_custom_llm(context: str, question: str) -> str:
    """
    Giả lập gọi LLM custom API đã được cung cấp.
    Bạn hãy thay thế phần logic này bằng code gọi API thực tế của bạn.
    """
    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    # Giả lập trả về câu trả lời
    return f"Đây là câu trả lời được tổng hợp từ context cho câu hỏi: '{question}'"

# --- API Endpoints ---

@app.post("/upload", response_model=UploadResponse)
async def upload_document(request: UploadRequest):
    global vector_db
    
    # Tự động tạo doc_id nếu không có
    doc_id = request.doc_id or str(uuid.uuid4())
    
    # 1. Tự động chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_text(request.text)
    
    # Tạo danh sách các Document object kèm metadata
    documents = [
        Document(page_content=chunk, metadata={"doc_id": doc_id, "chunk_index": i}) 
        for i, chunk in enumerate(chunks)
    ]
    
    # 2. Đưa chunks vào Vector DB (FAISS)
    if vector_db is None:
        vector_db = FAISS.from_documents(documents, embeddings)
    else:
        vector_db.add_documents(documents)
    
    return UploadResponse(
        status="indexed",
        doc_id=doc_id,
        chunks=len(chunks)
    )

@app.post("/ask", response_model=AskResponse)
async def ask_rag(request: AskRequest):
    global vector_db
    
    if vector_db is None:
        return AskResponse(answer="Hệ thống chưa có dữ liệu. Vui lòng upload tài liệu trước.", sources=[])

    # 1. Tìm kiếm trên Vector DB hiện tại (Similarity Search)
    # Lấy ra 3 chunks liên quan nhất
    related_docs = vector_db.similarity_search(request.question, k=3)
    
    # 2. Tổng hợp ngữ cảnh và danh sách nguồn
    context = "\n".join([doc.page_content for doc in related_docs])
    sources = [f"{doc.metadata.get('doc_id')}_chunk_{doc.metadata.get('chunk_index')}" for doc in related_docs]
    
    # 3. Gọi LLM custom API
    answer = call_custom_llm(context, request.question)
    
    return AskResponse(
        answer=answer,
        sources=sources
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)