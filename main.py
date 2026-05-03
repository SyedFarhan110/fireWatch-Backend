from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(title="🔥 Fire Detection Streaming API")

app.include_router(router)


@app.get("/")
def root():
    return {"message": "Fire Detection Streaming API is running"}
