import sys
from loguru import logger
from app.core.config import settings


def setup_logging():
    """Configure loguru logger with appropriate settings."""
    
    # Remove default handler
    logger.remove()
    
    # Configure log format based on settings
    if settings.log_format == "json":
        log_format = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}"
    else:
        log_format = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    
    # Add console handler
    logger.add(
        sys.stderr,
        format=log_format,
        level=settings.log_level,
        colorize=True if settings.log_format != "json" else False,
        serialize=True if settings.log_format == "json" else False
    )
    
    # Add file handler for production
    logger.add(
        "logs/rag_system.log",
        format=log_format,
        level=settings.log_level,
        rotation="10 MB",
        retention="30 days",
        compression="gz",
        serialize=True if settings.log_format == "json" else False
    )
    
    logger.info("Logging configured successfully")


def get_logger(name: str):
    """Get a logger instance for a specific module."""
    return logger.bind(name=name)