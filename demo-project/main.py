import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

class User(BaseModel):
    name: str
    age: int
    salary: float

app = FastAPI(
    title="MAAB Academy",
    description="FastAPI-1",
    version="0.1.0",
)

@app.get("/")
async def root():
    return {
        "message" : "Welcome MAAB Academy"
    }

@app.get("/health")
async def read_health():
    return {
        "status" : "ok"
    }

@app.post("/echo")
async def post_echo(data: User):

    data.name = 'Aziz'

    return {
        "message" : "User data",
        "status" : "ok",
        "data" : data.name
    }

if __name__ == "__main__":
    uvicorn.run("main:app", reload=True, port=8001)