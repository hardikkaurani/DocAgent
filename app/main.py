from fastapi import FastAPI

from app.api import routes_agent, routes_health, routes_ingest, routes_query

app = FastAPI(title="DocAgent", description="RAG + Agent system over your documents")

app.include_router(routes_health.router)
app.include_router(routes_ingest.router)
app.include_router(routes_query.router)
app.include_router(routes_agent.router)
