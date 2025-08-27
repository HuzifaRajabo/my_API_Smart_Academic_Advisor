# app/main.py
from fastapi import FastAPI
from app.routers import file

app = FastAPI(title="Thesis Evaluator API")

app.include_router(file.router, prefix="/api")

@app.get("/")
async def root():
    return {"message": "مرحبا بك في API تقييم أطروحات التخرج"}
