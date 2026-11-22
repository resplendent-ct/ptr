import asyncio
import json
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from rsi.storage import digest
from .store import Conflict,identifier,one,require
from .service import Service
from .importer import import_run


def create_app(service=None,worker_key=None,background=True):
    s=service or Service(os.environ.get("RSI_TEAM_DB","team/team.sqlite"),os.environ.get("RSI_TEAM_ARTIFACTS","runs"),os.environ["RSI_SEAL_KEY"])
    worker_key=worker_key or os.environ["RSI_WORKER_TOKEN"]
    @asynccontextmanager
    async def lifespan(app):
        async def maintain():
            while True:
                try:
                    await asyncio.to_thread(s.maintain)
                except Exception:
                    import logging
                    logging.getLogger(__name__).error("Team maintenance failed")
                await asyncio.sleep(2)
        task=asyncio.create_task(maintain()) if background and hasattr(s,"maintain") else None
        try:
            yield
        finally:
            if task:
                task.cancel()
                await asyncio.gather(task,return_exceptions=True)
    app=FastAPI(title="RSI team",lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    app.state.service=s
    def token(req):
        return req.headers.get("authorization","").removeprefix("Bearer ")
    def user(db,req):
        row=db.execute("SELECT name FROM users WHERE token_hash=?",(digest(token(req).encode()),)).fetchone()
        if not row:
            raise HTTPException(401,"Sign in")
        return row[0]
    def machine(req):
        if not secrets.compare_digest(token(req).encode(),worker_key.encode()):
            raise HTTPException(401,"Worker credential required")
    @app.exception_handler(Conflict)
    async def conflict(req,exc):
        return JSONResponse({"detail":str(exc)},409)
    async def invalid(req,exc):
        return JSONResponse({"detail":"Invalid request or conflicting record"},400)
    for t in (KeyError,TypeError,ValueError,sqlite3.IntegrityError):
        app.add_exception_handler(t,invalid)
    from fastapi.exceptions import RequestValidationError
    app.add_exception_handler(RequestValidationError,invalid)
    @app.post("/api/experiments/{e}")
    def register(e:str,req:Request,body:dict):
        with s.tx() as db:
            actor=user(db,req)
            if body.get("import"):
                import_run(s,db,e,actor)
            else:
                s.register(db,e,actor,body.get("settings",{}))
        return {"id":e}
    @app.post("/api/worker/claim")
    def claim(req:Request,body:dict):
        machine(req)
        with s.tx() as db:
            return {"job":s.claim(db,body["worker"])}
    @app.post("/api/worker/heartbeat")
    def heartbeat(req:Request,body:dict):
        machine(req)
        with s.tx() as db:
            s.heartbeat(db,body["job"],body["lease"])
        return {"ok":True}
    @app.post("/api/worker/report")
    def report(req:Request,body:dict):
        machine(req)
        with s.tx() as db:
            s.report(db,**body)
        return {"ok":True}
    @app.get("/api/experiments/{e}/events.jsonl")
    def events(e:str,req:Request):
        from fastapi.responses import PlainTextResponse
        with s.tx() as db:
            user(db,req)
            return PlainTextResponse("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in s.events(db,e)))
    @app.get("/api/audit/verify")
    def audit(req:Request):
        with s.tx() as db:
            user(db,req)
            return {"head":s.verify(db)}
    from .views import experiment, round_view, home
    from pathlib import Path
    from fastapi.responses import FileResponse, StreamingResponse

    assets=Path(__file__).parent

    @app.get("/")
    def index():
        return FileResponse(assets/"index.html")

    @app.get("/assets/{name}")
    def asset(name:str):
        if name not in ("team.css","team.js"):
            raise HTTPException(404)
        return FileResponse(assets/name)

    @app.get("/api/stream")
    async def stream(req:Request):
        with s.tx() as db:
            user(db,req)
        def revision():
            with s.tx() as db:
                return db.execute("SELECT coalesce(max(id),0) FROM audit_log").fetchone()[0]
        async def frames():
            previous=None
            while not await req.is_disconnected():
                current=await asyncio.to_thread(revision)
                yield f"data: {current}\n\n" if current!=previous else ": heartbeat\n\n"
                previous=current
                await asyncio.sleep(2)
        return StreamingResponse(frames(),media_type="text/event-stream",headers={"X-Accel-Buffering":"no"})

    @app.middleware("http")
    async def privacy(req, call_next):
        response = await call_next(req)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/home")
    def dashboard(req:Request):
        with s.tx() as db:
            return home(db,user(db,req))

    @app.get("/api/experiments/{e}")
    def tree(e:str,req:Request):
        with s.tx() as db:
            user(db,req)
            return experiment(s,db,e)

    @app.get("/api/experiments/{e}/rounds/{k}")
    def view(e:str,k:int,req:Request):
        with s.tx() as db:
            return round_view(s,db,e,k,user(db,req))

    @app.post("/api/experiments/{e}/rounds/{k}/{action}")
    def act(e:str,k:int,action:str,req:Request,body:dict):
        operations={"decision":s.submit,"peek":s.peek,"reveal":s.reveal,"reopen":s.reopen,"vote":s.vote}
        require(action in operations,"Unknown action")
        with s.tx() as db:
            actor=user(db,req)
            s.tick(db)
            return operations[action](db,e,k,actor,**body) or {"ok":True}
    return app
