import uuid
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import logging
from database import db_manager
from deepseek_client import deepseek_client
from embedding_service import embedding_service
from config import config
from exceptions import (
    ConversationNotFoundException, 
    DatabaseException, 
    APIException
)

logger = logging.getLogger(__name__)

class ChatService:
    def __init__(self):
        self.max_context_messages = config.MAX_CONTEXT_MESSAGES
        self.similarity_threshold = config.SIMILARITY_THRESHOLD
    
    async def create_conversation(self, title: Optional[str] = None) -> Dict[str, Any]:
        """Create a new conversation"""
        try:
            conversation_id = str(uuid.uuid4())
            
            # Generate title if not provided
            if not title:
                title = f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            
            query = """
                INSERT INTO conversations (id, title, created_at, updated_at)
                VALUES (%s, %s, NOW(), NOW())
                RETURNING id, title, created_at, updated_at
            """
            
            result = db_manager.execute_query(
                query, 
                (conversation_id, title), 
                fetch=True
            )
            
            if not result:
                raise DatabaseException("Failed to create conversation")
            
            conversation = result[0]
            logger.info(f"Created conversation {conversation_id}")
            
            return {
                'id': str(conversation['id']),
                'title': conversation['title'],
                'created_at': conversation['created_at'],
                'updated_at': conversation['updated_at']
            }
            
        except Exception as e:
            logger.error(f"Error creating conversation: {e}")
            raise DatabaseException(f"Failed to create conversation: {str(e)}")
    
    async def get_conversation(self, conversation_id: str) -> Dict[str, Any]:
        """Get conversation by ID"""
        try:
            query = """
                SELECT id, title, created_at, updated_at
                FROM conversations
                WHERE id = %s
            """
            
            result = db_manager.execute_query(query, (conversation_id,), fetch=True)
            
            if not result:
                raise ConversationNotFoundException(f"Conversation {conversation_id} not found")
            
            conversation = result[0]
            return {
                'id': str(conversation['id']),
                'title': conversation['title'],
                'created_at': conversation['created_at'],
                'updated_at': conversation['updated_at']
            }
            
        except ConversationNotFoundException:
            raise
        except Exception as e:
            logger.error(f"Error getting conversation: {e}")
            raise DatabaseException(f"Failed to get conversation: {str(e)}")
    
    async def save_message(
        self, 
        conversation_id: str, 
        role: str, 
        content: str,
        generate_embedding: bool = True
    ) -> Dict[str, Any]:
        """Save a message to the database"""
        try:
            message_id = str(uuid.uuid4())
            token_count = deepseek_client.count_tokens(content)
            
            query = """
                INSERT INTO messages (id, conversation_id, role, content, token_count, created_at)
                VALUES (%s, %s, %s, %s, %s, NOW())
                RETURNING id, conversation_id, role, content, token_count, created_at
            """
            
            result = db_manager.execute_query(
                query, 
                (message_id, conversation_id, role, content, token_count), 
                fetch=True
            )
            
            if not result:
                raise DatabaseException("Failed to save message")
            
            message = result[0]
            
            # Generate embedding asynchronously if requested
            if generate_embedding:
                try:
                    await embedding_service.generate_and_store_embedding(
                        message_id, content
                    )
                except Exception as e:
                    logger.warning(f"Failed to generate embedding for message {message_id}: {e}")
            
            logger.info(f"Saved message {message_id} to conversation {conversation_id}")
            
            return {
                'id': str(message['id']),
                'conversation_id': str(message['conversation_id']),
                'role': message['role'],
                'content': message['content'],
                'token_count': message['token_count'],
                'created_at': message['created_at']
            }
            
        except Exception as e:
            logger.error(f"Error saving message: {e}")
            raise DatabaseException(f"Failed to save message: {str(e)}")
    
    async def get_conversation_messages(
        self, 
        conversation_id: str, 
        limit: int = 50,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get messages from a conversation"""
        try:
            query = """
                SELECT id, conversation_id, role, content, token_count, created_at
                FROM messages
                WHERE conversation_id = %s
                ORDER BY created_at ASC
                LIMIT %s OFFSET %s
            """
            
            result = db_manager.execute_query(
                query, 
                (conversation_id, limit, offset), 
                fetch=True
            )
            
            messages = []
            for row in result:
                messages.append({
                    'id': str(row['id']),
                    'conversation_id': str(row['conversation_id']),
                    'role': row['role'],
                    'content': row['content'],
                    'token_count': row['token_count'],
                    'created_at': row['created_at']
                })
            
            return messages
            
        except Exception as e:
            logger.error(f"Error getting conversation messages: {e}")
            raise DatabaseException(f"Failed to get messages: {str(e)}")
    
    async def chat_with_memory(
        self,
        message: str,
        conversation_id: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        use_memory: bool = True
    ) -> Dict[str, Any]:
        """Generate chat response with memory context"""
        try:
            # Create conversation if not provided
            if not conversation_id:
                conversation = await self.create_conversation()
                conversation_id = conversation['id']
            else:
                # Verify conversation exists
                await self.get_conversation(conversation_id)
            
            # Save user message
            user_message = await self.save_message(
                conversation_id, 'user', message, generate_embedding=True
            )
            
            # Prepare messages for API call
            api_messages = []
            memory_context = []
            
            if use_memory:
                # Get relevant context from memory
                memory_context = await embedding_service.get_conversation_context(
                    conversation_id, message, self.max_context_messages
                )
                
                # Add memory context to API messages
                for ctx_msg in memory_context:
                    if ctx_msg['role'] in ['user', 'assistant']:
                        api_messages.append({
                            'role': ctx_msg['role'],
                            'content': ctx_msg['content']
                        })
            
            # Add current user message
            api_messages.append({
                'role': 'user',
                'content': message
            })
            
            # Generate response using DeepSeek API
            response = await deepseek_client.chat_completion(
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # Save assistant response
            assistant_message = await self.save_message(
                conversation_id, 
                'assistant', 
                response['content'],
                generate_embedding=True
            )
            
            logger.info(f"Generated chat response for conversation {conversation_id}")
            
            return {
                'message': assistant_message,
                'conversation_id': conversation_id,
                'usage': response.get('usage'),
                'memory_context': memory_context if use_memory else None
            }
            
        except Exception as e:
            logger.error(f"Error in chat with memory: {e}")
            raise APIException(f"Failed to generate chat response: {str(e)}")
    
    async def search_conversations(
        self, 
        query: str, 
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Search conversations by content similarity"""
        try:
            # Search for similar messages across all conversations
            similar_messages = await embedding_service.search_similar_messages(
                query, limit=limit * 3  # Get more messages to find diverse conversations
            )
            
            # Group by conversation and get conversation details
            conversation_ids = list(set(msg['conversation_id'] for msg in similar_messages))
            
            if not conversation_ids:
                return []
            
            query_sql = """
                SELECT id, title, created_at, updated_at
                FROM conversations
                WHERE id = ANY(%s)
                ORDER BY updated_at DESC
                LIMIT %s
            """
            
            conversations = db_manager.execute_query(
                query_sql, 
                (conversation_ids, limit), 
                fetch=True
            )
            
            result = []
            for conv in conversations:
                # Get matching messages for this conversation
                conv_messages = [
                    msg for msg in similar_messages 
                    if msg['conversation_id'] == str(conv['id'])
                ]
                
                result.append({
                    'id': str(conv['id']),
                    'title': conv['title'],
                    'created_at': conv['created_at'],
                    'updated_at': conv['updated_at'],
                    'matching_messages': conv_messages[:3]  # Top 3 matching messages
                })
            
            return result
            
        except Exception as e:
            logger.error(f"Error searching conversations: {e}")
            raise DatabaseException(f"Failed to search conversations: {str(e)}")
    
    async def get_conversation_summary(self, conversation_id: str) -> Dict[str, Any]:
        """Get conversation summary with statistics"""
        try:
            # Get conversation details
            conversation = await self.get_conversation(conversation_id)
            
            # Get message statistics
            stats_query = """
                SELECT 
                    COUNT(*) as message_count,
                    COUNT(CASE WHEN role = 'user' THEN 1 END) as user_messages,
                    COUNT(CASE WHEN role = 'assistant' THEN 1 END) as assistant_messages,
                    SUM(token_count) as total_tokens,
                    MIN(created_at) as first_message,
                    MAX(created_at) as last_message
                FROM messages
                WHERE conversation_id = %s
            """
            
            stats = db_manager.execute_query(stats_query, (conversation_id,), fetch=True)[0]
            
            return {
                **conversation,
                'statistics': {
                    'message_count': stats['message_count'],
                    'user_messages': stats['user_messages'],
                    'assistant_messages': stats['assistant_messages'],
                    'total_tokens': stats['total_tokens'] or 0,
                    'first_message': stats['first_message'],
                    'last_message': stats['last_message']
                }
            }
            
        except Exception as e:
            logger.error(f"Error getting conversation summary: {e}")
            raise DatabaseException(f"Failed to get conversation summary: {str(e)}")

# Global chat service instance
chat_service = ChatService()
