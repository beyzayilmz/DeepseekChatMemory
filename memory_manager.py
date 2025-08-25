from typing import List, Dict, Any, Optional
import logging
from datetime import datetime, timedelta
from database import db_manager
from embedding_service import embedding_service
from config import config

logger = logging.getLogger(__name__)

class MemoryManager:
    def __init__(self):
        self.retention_days = 365  # Keep memories for 1 year by default
        self.max_memories_per_conversation = 1000
    
    async def cleanup_old_memories(self, days: int = None) -> int:
        """Clean up old conversations and messages"""
        try:
            days = days or self.retention_days
            cutoff_date = datetime.now() - timedelta(days=days)
            
            # Delete old conversations and their messages (cascade delete)
            query = """
                DELETE FROM conversations 
                WHERE updated_at < %s
                RETURNING id
            """
            
            deleted = db_manager.execute_query(query, (cutoff_date,), fetch=True)
            deleted_count = len(deleted) if deleted else 0
            
            logger.info(f"Cleaned up {deleted_count} old conversations")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error cleaning up old memories: {e}")
            return 0
    
    async def optimize_conversation_memory(self, conversation_id: str) -> Dict[str, Any]:
        """Optimize memory usage for a conversation by removing redundant messages"""
        try:
            # Get all messages in conversation
            messages_query = """
                SELECT id, content, created_at, embedding
                FROM messages
                WHERE conversation_id = %s
                ORDER BY created_at ASC
            """
            
            messages = db_manager.execute_query(
                messages_query, 
                (conversation_id,), 
                fetch=True
            )
            
            if len(messages) <= self.max_memories_per_conversation:
                return {
                    'optimized': False,
                    'reason': 'Under memory limit',
                    'message_count': len(messages)
                }
            
            # Keep recent messages and most important ones
            recent_count = self.max_memories_per_conversation // 2
            important_count = self.max_memories_per_conversation - recent_count
            
            # Get recent messages
            recent_messages = messages[-recent_count:]
            older_messages = messages[:-recent_count]
            
            # Find most important older messages using embedding diversity
            if older_messages and len(older_messages) > important_count:
                # This is a simplified approach - in production, you might want
                # more sophisticated importance scoring
                important_messages = older_messages[-important_count:]
                
                # Delete less important messages
                messages_to_delete = older_messages[:-important_count]
                delete_ids = [str(msg['id']) for msg in messages_to_delete]
                
                if delete_ids:
                    delete_query = "DELETE FROM messages WHERE id = ANY(%s)"
                    deleted_count = db_manager.execute_query(delete_query, (delete_ids,))
                    
                    logger.info(f"Optimized conversation {conversation_id}: deleted {deleted_count} messages")
                    
                    return {
                        'optimized': True,
                        'deleted_count': deleted_count,
                        'remaining_count': len(recent_messages) + len(important_messages)
                    }
            
            return {
                'optimized': False,
                'reason': 'No optimization needed',
                'message_count': len(messages)
            }
            
        except Exception as e:
            logger.error(f"Error optimizing conversation memory: {e}")
            return {
                'optimized': False,
                'error': str(e)
            }
    
    async def get_memory_statistics(self) -> Dict[str, Any]:
        """Get overall memory usage statistics"""
        try:
            stats_query = """
                SELECT 
                    COUNT(DISTINCT c.id) as conversation_count,
                    COUNT(m.id) as total_messages,
                    COUNT(CASE WHEN m.embedding IS NOT NULL THEN 1 END) as messages_with_embeddings,
                    SUM(m.token_count) as total_tokens,
                    AVG(m.token_count) as avg_tokens_per_message,
                    MIN(c.created_at) as oldest_conversation,
                    MAX(c.updated_at) as newest_activity
                FROM conversations c
                LEFT JOIN messages m ON c.id = m.conversation_id
            """
            
            stats = db_manager.execute_query(stats_query, fetch=True)[0]
            
            # Get embedding coverage
            embedding_coverage = 0
            if stats['total_messages'] and stats['total_messages'] > 0:
                embedding_coverage = (stats['messages_with_embeddings'] / stats['total_messages']) * 100
            
            return {
                'conversation_count': stats['conversation_count'] or 0,
                'total_messages': stats['total_messages'] or 0,
                'messages_with_embeddings': stats['messages_with_embeddings'] or 0,
                'embedding_coverage_percent': round(embedding_coverage, 2),
                'total_tokens': stats['total_tokens'] or 0,
                'avg_tokens_per_message': round(float(stats['avg_tokens_per_message'] or 0), 2),
                'oldest_conversation': stats['oldest_conversation'],
                'newest_activity': stats['newest_activity']
            }
            
        except Exception as e:
            logger.error(f"Error getting memory statistics: {e}")
            return {}
    
    async def rebuild_missing_embeddings(self, batch_size: int = 50) -> Dict[str, Any]:
        """Rebuild embeddings for messages that don't have them"""
        try:
            # Get messages without embeddings
            query = """
                SELECT id, content
                FROM messages
                WHERE embedding IS NULL
                ORDER BY created_at DESC
                LIMIT %s
            """
            
            messages = db_manager.execute_query(query, (batch_size,), fetch=True)
            
            if not messages:
                return {
                    'processed': 0,
                    'message': 'No messages need embeddings'
                }
            
            # Generate embeddings in batches
            processed = 0
            failed = 0
            
            for message in messages:
                try:
                    await embedding_service.generate_and_store_embedding(
                        str(message['id']), 
                        message['content']
                    )
                    processed += 1
                except Exception as e:
                    logger.error(f"Failed to generate embedding for message {message['id']}: {e}")
                    failed += 1
            
            logger.info(f"Rebuilt embeddings: {processed} successful, {failed} failed")
            
            return {
                'processed': processed,
                'failed': failed,
                'total_attempted': len(messages)
            }
            
        except Exception as e:
            logger.error(f"Error rebuilding embeddings: {e}")
            return {
                'processed': 0,
                'error': str(e)
            }

# Global memory manager instance
memory_manager = MemoryManager()
