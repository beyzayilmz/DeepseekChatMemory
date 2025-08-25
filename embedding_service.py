import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from database import db_manager
from deepseek_client import deepseek_client
from config import config
from exceptions import EmbeddingException, DatabaseException

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self):
        self.similarity_threshold = config.SIMILARITY_THRESHOLD
        self.max_results = config.MAX_MEMORY_RESULTS
    
    async def generate_and_store_embedding(
        self, 
        message_id: str, 
        content: str
    ) -> List[float]:
        """Generate embedding for message content and store in database"""
        try:
            # Generate embedding using DeepSeek API
            embedding = await deepseek_client.generate_embedding(content)
            
            # Store embedding in database
            query = """
                UPDATE messages 
                SET embedding = %s 
                WHERE id = %s
            """
            db_manager.execute_query(query, (embedding, message_id))
            
            logger.info(f"Generated and stored embedding for message {message_id}")
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating/storing embedding: {e}")
            raise EmbeddingException(f"Failed to generate embedding: {str(e)}")
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        try:
            a = np.array(vec1)
            b = np.array(vec2)
            
            # Handle zero vectors
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            
            if norm_a == 0 or norm_b == 0:
                return 0.0
            
            return np.dot(a, b) / (norm_a * norm_b)
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0
    
    async def search_similar_messages(
        self, 
        query_text: str, 
        conversation_id: Optional[str] = None,
        limit: int = None,
        similarity_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """Search for messages similar to query text using vector similarity"""
        try:
            # Use provided values or defaults
            limit = limit or self.max_results
            similarity_threshold = similarity_threshold or self.similarity_threshold
            
            # Generate embedding for query
            query_embedding = await deepseek_client.generate_embedding(query_text)
            
            # Build SQL query for vector similarity search
            base_query = """
                SELECT 
                    m.id,
                    m.conversation_id,
                    m.role,
                    m.content,
                    m.token_count,
                    m.created_at,
                    (m.embedding <=> %s::vector) as distance,
                    (1 - (m.embedding <=> %s::vector)) as similarity
                FROM messages m
                WHERE m.embedding IS NOT NULL
            """
            
            params = [query_embedding, query_embedding]
            
            # Add conversation filter if specified
            if conversation_id:
                base_query += " AND m.conversation_id = %s"
                params.append(conversation_id)
            
            # Add similarity threshold filter
            base_query += " AND (1 - (m.embedding <=> %s::vector)) >= %s"
            params.extend([query_embedding, similarity_threshold])
            
            # Order by similarity and limit results
            base_query += " ORDER BY m.embedding <=> %s::vector LIMIT %s"
            params.extend([query_embedding, limit])
            
            results = db_manager.execute_query(base_query, tuple(params), fetch=True)
            
            # Convert to list of dictionaries
            similar_messages = []
            for row in results:
                similar_messages.append({
                    'id': str(row['id']),
                    'conversation_id': str(row['conversation_id']),
                    'role': row['role'],
                    'content': row['content'],
                    'token_count': row['token_count'],
                    'created_at': row['created_at'],
                    'similarity': float(row['similarity'])
                })
            
            logger.info(f"Found {len(similar_messages)} similar messages for query")
            return similar_messages
            
        except Exception as e:
            logger.error(f"Error searching similar messages: {e}")
            raise EmbeddingException(f"Failed to search similar messages: {str(e)}")
    
    async def get_conversation_context(
        self, 
        conversation_id: str, 
        current_message: str,
        max_messages: int = None
    ) -> List[Dict[str, Any]]:
        """Get relevant context from conversation history using similarity search"""
        try:
            max_messages = max_messages or config.MAX_CONTEXT_MESSAGES
            
            # Get recent messages from conversation
            recent_query = """
                SELECT 
                    id, conversation_id, role, content, token_count, created_at
                FROM messages 
                WHERE conversation_id = %s 
                ORDER BY created_at DESC 
                LIMIT %s
            """
            recent_messages = db_manager.execute_query(
                recent_query, 
                (conversation_id, max_messages // 2), 
                fetch=True
            )
            
            # Get semantically similar messages from the same conversation
            similar_messages = await self.search_similar_messages(
                current_message,
                conversation_id=conversation_id,
                limit=max_messages // 2
            )
            
            # Combine and deduplicate messages
            all_messages = {}
            
            # Add recent messages
            for msg in recent_messages:
                all_messages[str(msg['id'])] = {
                    'id': str(msg['id']),
                    'conversation_id': str(msg['conversation_id']),
                    'role': msg['role'],
                    'content': msg['content'],
                    'token_count': msg['token_count'],
                    'created_at': msg['created_at'],
                    'similarity': 1.0,  # Recent messages get max similarity
                    'source': 'recent'
                }
            
            # Add similar messages (if not already included)
            for msg in similar_messages:
                if msg['id'] not in all_messages:
                    msg['source'] = 'similar'
                    all_messages[msg['id']] = msg
            
            # Sort by creation time and return
            context_messages = list(all_messages.values())
            context_messages.sort(key=lambda x: x['created_at'])
            
            return context_messages[:max_messages]
            
        except Exception as e:
            logger.error(f"Error getting conversation context: {e}")
            raise EmbeddingException(f"Failed to get conversation context: {str(e)}")
    
    async def batch_generate_embeddings(self, message_ids: List[str]) -> int:
        """Generate embeddings for multiple messages that don't have them"""
        try:
            # Get messages without embeddings
            query = """
                SELECT id, content 
                FROM messages 
                WHERE id = ANY(%s) AND embedding IS NULL
            """
            messages = db_manager.execute_query(query, (message_ids,), fetch=True)
            
            generated_count = 0
            for message in messages:
                try:
                    await self.generate_and_store_embedding(
                        str(message['id']), 
                        message['content']
                    )
                    generated_count += 1
                except Exception as e:
                    logger.error(f"Failed to generate embedding for message {message['id']}: {e}")
                    continue
            
            logger.info(f"Generated embeddings for {generated_count} messages")
            return generated_count
            
        except Exception as e:
            logger.error(f"Error in batch embedding generation: {e}")
            raise EmbeddingException(f"Failed to generate batch embeddings: {str(e)}")

# Global embedding service instance
embedding_service = EmbeddingService()
