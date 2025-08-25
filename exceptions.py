class DeepSeekChatException(Exception):
    """Base exception for DeepSeek chat system"""
    pass

class DatabaseException(DeepSeekChatException):
    """Database related exceptions"""
    pass

class APIException(DeepSeekChatException):
    """API related exceptions"""
    pass

class ValidationException(DeepSeekChatException):
    """Validation related exceptions"""
    pass

class ConversationNotFoundException(DeepSeekChatException):
    """Conversation not found exception"""
    pass

class EmbeddingException(DeepSeekChatException):
    """Embedding generation exceptions"""
    pass
