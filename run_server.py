#!/usr/bin/env python3
"""
Production server runner for DeepSeek Chat Memory API
"""
import uvicorn
import os
import logging
from config import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def main():
    """Run the server"""
    # Validate required environment variables
    required_vars = ['DATABASE_URL', 'DEEPSEEK_API_KEY']
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        print(f"Error: Missing required environment variables: {', '.join(missing_vars)}")
        print("Please check your .env file or environment configuration.")
        return 1
    
    # Server configuration
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', '8000'))
    workers = int(os.getenv('WORKERS', '1'))
    reload = os.getenv('RELOAD', 'false').lower() == 'true'
    
    print(f"Starting DeepSeek Chat Memory API on {host}:{port}")
    print(f"Workers: {workers}, Reload: {reload}")
    
    # Run server
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        workers=workers if not reload else 1,
        reload=reload,
        log_level="info",
        access_log=True
    )

if __name__ == "__main__":
    exit(main())
