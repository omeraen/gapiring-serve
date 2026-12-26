import uvicorn

from app.config import get_settings

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
        timeout_graceful_shutdown=5,
        log_level=settings.log_level,
        access_log=settings.log_requests,
    )
