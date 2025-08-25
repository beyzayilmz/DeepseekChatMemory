from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import logging
import asyncio
from contextlib import asynccontextmanager

from models import (
    ChatRequest, ChatResponse, MessageCreate, MessageResponse,
    ConversationCreate, ConversationResponse, MemorySearchRequest, MemorySearchResponse
)
from chat_service import chat_service
from embedding_service import embedding_service
from memory_manager import memory_manager
from exceptions import (
    ConversationNotFoundException, DatabaseException, 
    APIException, ValidationException
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    logger.info("Starting DeepSeek Chat Memory API")
    yield
    logger.info("Shutting down DeepSeek Chat Memory API")

# Create FastAPI app
app = FastAPI(
    title="DeepSeek Chat Memory API",
    description="AI Chat API with semantic memory using DeepSeek and PostgreSQL + pgvector",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exception handlers
@app.exception_handler(ConversationNotFoundException)
async def conversation_not_found_handler(request, exc):
    return HTTPException(status_code=404, detail=str(exc))

@app.exception_handler(DatabaseException)
async def database_exception_handler(request, exc):
    logger.error(f"Database error: {exc}")
    return HTTPException(status_code=500, detail="Database error occurred")

@app.exception_handler(APIException)
async def api_exception_handler(request, exc):
    logger.error(f"API error: {exc}")
    return HTTPException(status_code=500, detail=str(exc))

@app.exception_handler(ValidationException)
async def validation_exception_handler(request, exc):
    return HTTPException(status_code=400, detail=str(exc))

# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "deepseek-chat-memory"}

# Chat endpoints
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a chat message and get AI response with memory context"""
    try:
        response = await chat_service.chat_with_memory(
            message=request.message,
            conversation_id=request.conversation_id,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            use_memory=request.use_memory
        )
        return ChatResponse(**response)
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream chat response with memory context"""
    try:
        # This is a simplified streaming implementation
        # In production, you'd want to implement proper streaming with memory context
        response = await chat_service.chat_with_memory(
            message=request.message,
            conversation_id=request.conversation_id,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            use_memory=request.use_memory
        )
        
        async def generate():
            # Simulate streaming by yielding chunks
            content = response['message']['content']
            words = content.split()
            for i, word in enumerate(words):
                yield f"data: {word} "
                if i < len(words) - 1:
                    await asyncio.sleep(0.05)  # Small delay between words
            yield f"\n\ndata: [DONE]\n\n"
        
        return StreamingResponse(generate(), media_type="text/plain")
        
    except Exception as e:
        logger.error(f"Streaming chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Conversation endpoints
@app.post("/conversations", response_model=ConversationResponse)
async def create_conversation(request: ConversationCreate):
    """Create a new conversation"""
    try:
        conversation = await chat_service.create_conversation(request.title)
        return ConversationResponse(**conversation)
    except Exception as e:
        logger.error(f"Create conversation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversations/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(conversation_id: str):
    """Get conversation details"""
    try:
        conversation = await chat_service.get_conversation(conversation_id)
        return ConversationResponse(**conversation)
    except ConversationNotFoundException as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Get conversation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: str, 
    limit: int = 50, 
    offset: int = 0
):
    """Get messages from a conversation"""
    try:
        messages = await chat_service.get_conversation_messages(
            conversation_id, limit, offset
        )
        return {"messages": messages, "count": len(messages)}
    except Exception as e:
        logger.error(f"Get messages error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversations/{conversation_id}/summary")
async def get_conversation_summary(conversation_id: str):
    """Get conversation summary with statistics"""
    try:
        summary = await chat_service.get_conversation_summary(conversation_id)
        return summary
    except ConversationNotFoundException as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Get conversation summary error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversations/search")
async def search_conversations(query: str, limit: int = 10):
    """Search conversations by content similarity"""
    try:
        results = await chat_service.search_conversations(query, limit)
        return {"results": results, "count": len(results)}
    except Exception as e:
        logger.error(f"Search conversations error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Memory endpoints
@app.post("/memory/search", response_model=MemorySearchResponse)
async def search_memory(request: MemorySearchRequest):
    """Search for similar messages in memory"""
    try:
        results = await embedding_service.search_similar_messages(
            query_text=request.query,
            conversation_id=request.conversation_id,
            limit=request.limit,
            similarity_threshold=request.similarity_threshold
        )
        
        similarities = [result.get('similarity', 0.0) for result in results]
        messages = [MessageResponse(**{k: v for k, v in result.items() if k != 'similarity'}) for result in results]
        
        return MemorySearchResponse(results=messages, similarities=similarities)
    except Exception as e:
        logger.error(f"Memory search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/memory/statistics")
async def get_memory_statistics():
    """Get memory usage statistics"""
    try:
        stats = await memory_manager.get_memory_statistics()
        return stats
    except Exception as e:
        logger.error(f"Memory statistics error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/memory/rebuild-embeddings")
async def rebuild_embeddings(background_tasks: BackgroundTasks, batch_size: int = 50):
    """Rebuild missing embeddings in background"""
    try:
        background_tasks.add_task(
            memory_manager.rebuild_missing_embeddings, 
            batch_size
        )
        return {"message": "Embedding rebuild started in background"}
    except Exception as e:
        logger.error(f"Rebuild embeddings error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Admin endpoints
@app.post("/admin/cleanup")
async def cleanup_old_memories(days: int = 365):
    """Clean up old conversations and messages"""
    try:
        deleted_count = await memory_manager.cleanup_old_memories(days)
        return {
            "message": f"Cleaned up {deleted_count} old conversations",
            "deleted_count": deleted_count
        }
    except Exception as e:
        logger.error(f"Cleanup error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/admin/optimize/{conversation_id}")
async def optimize_conversation(conversation_id: str):
    """Optimize memory usage for a specific conversation"""
    try:
        result = await memory_manager.optimize_conversation_memory(conversation_id)
        return result
    except Exception as e:
        logger.error(f"Optimize conversation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
