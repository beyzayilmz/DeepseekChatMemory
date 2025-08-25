from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid

class MessageCreate(BaseModel):
    conversation_id: Optional[str] = None
    content: str = Field(..., min_length=1)
    role: str = Field(..., regex="^(user|assistant|system)$")

class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    token_count: Optional[int] = None
    created_at: datetime

class ConversationCreate(BaseModel):
    title: Optional[str] = None

class ConversationResponse(BaseModel):
    id: str
    title: Optional[str] = None
    created_at: datetime
    updated_at: datetime

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    conversation_id: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    use_memory: bool = Field(default=True)

class ChatResponse(BaseModel):
    message: MessageResponse
    conversation_id: str
    usage: Optional[Dict[str, int]] = None
    memory_context: Optional[List[MessageResponse]] = None

class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    conversation_id: Optional[str] = None
    limit: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

class MemorySearchResponse(BaseModel):
    results: List[MessageResponse]
    similarities: List[float]
