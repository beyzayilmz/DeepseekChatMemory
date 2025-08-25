import httpx
import asyncio
from typing import Dict, Any, Optional, List
import json

class DeepSeekChatClient:
    """Client for interacting with the DeepSeek Chat Memory API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')
        self.client = httpx.AsyncClient(timeout=30.0)
    
    async def close(self):
        """Close the HTTP client"""
        await self.client.aclose()
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def health_check(self) -> Dict[str, Any]:
        """Check API health"""
        response = await self.client.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    async def chat(
        self,
        message: str,
        conversation_id: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        use_memory: bool = True
    ) -> Dict[str, Any]:
        """Send a chat message"""
        payload = {
            "message": message,
            "temperature": temperature,
            "use_memory": use_memory
        }
        
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if max_tokens:
            payload["max_tokens"] = max_tokens
        
        response = await self.client.post(f"{self.base_url}/chat", json=payload)
        response.raise_for_status()
        return response.json()
    
    async def create_conversation(self, title: Optional[str] = None) -> Dict[str, Any]:
        """Create a new conversation"""
        payload = {}
        if title:
            payload["title"] = title
        
        response = await self.client.post(f"{self.base_url}/conversations", json=payload)
        response.raise_for_status()
        return response.json()
    
    async def get_conversation(self, conversation_id: str) -> Dict[str, Any]:
        """Get conversation details"""
        response = await self.client.get(f"{self.base_url}/conversations/{conversation_id}")
        response.raise_for_status()
        return response.json()
    
    async def get_conversation_messages(
        self, 
        conversation_id: str, 
        limit: int = 50, 
        offset: int = 0
    ) -> Dict[str, Any]:
        """Get messages from a conversation"""
        params = {"limit": limit, "offset": offset}
        response = await self.client.get(
            f"{self.base_url}/conversations/{conversation_id}/messages",
            params=params
        )
        response.raise_for_status()
        return response.json()
    
    async def search_memory(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        limit: int = 5,
        similarity_threshold: float = 0.7
    ) -> Dict[str, Any]:
        """Search for similar messages in memory"""
        payload = {
            "query": query,
            "limit": limit,
            "similarity_threshold": similarity_threshold
        }
        
        if conversation_id:
            payload["conversation_id"] = conversation_id
        
        response = await self.client.post(f"{self.base_url}/memory/search", json=payload)
        response.raise_for_status()
        return response.json()
    
    async def search_conversations(self, query: str, limit: int = 10) -> Dict[str, Any]:
        """Search conversations by content"""
        params = {"query": query, "limit": limit}
        response = await self.client.get(f"{self.base_url}/conversations/search", params=params)
        response.raise_for_status()
        return response.json()
    
    async def get_memory_statistics(self) -> Dict[str, Any]:
        """Get memory usage statistics"""
        response = await self.client.get(f"{self.base_url}/memory/statistics")
        response.raise_for_status()
        return response.json()

# Example usage
async def example_usage():
    """Example of how to use the API client"""
    async with DeepSeekChatClient() as client:
        # Check health
        health = await client.health_check()
        print("Health:", health)
        
        # Create conversation
        conversation = await client.create_conversation("Test Chat")
        conv_id = conversation["id"]
        print("Created conversation:", conv_id)
        
        # Send messages
        response1 = await client.chat("Hello, how are you?", conv_id)
        print("Response 1:", response1["message"]["content"])
        
        response2 = await client.chat("Tell me about Python programming", conv_id)
        print("Response 2:", response2["message"]["content"])
        
        # Search memory
        search_results = await client.search_memory("Python programming")
        print("Search results:", len(search_results["results"]))
        
        # Get statistics
        stats = await client.get_memory_statistics()
        print("Memory stats:", stats)

if __name__ == "__main__":
    asyncio.run(example_usage())
