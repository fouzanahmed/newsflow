import logging
import re
import time
import uuid
from urllib.parse import quote

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator

from agent.bulletin_agent import _retriever, generate_bulletin

logger = logging.getLogger(__name__)

app = FastAPI(title="NewsFlow Bulletin Agent")

TOPIC_MAX_LENGTH = 200

REQUEST_ID_HEADER = "X-Request-ID"
# Incoming ids are echoed and logged, so only allow characters that can't
# forge log lines or fields, and cap the length.
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")


@app.middleware("http")
async def log_request(request: Request, call_next):
    request_id = request.headers.get(REQUEST_ID_HEADER, "")
    if not REQUEST_ID_PATTERN.fullmatch(request_id):
        request_id = str(uuid.uuid4())

    # Stays 500 if the endpoint raises: Starlette builds that response outside
    # this middleware.
    status_code = 500
    start = time.perf_counter()
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    finally:
        # The body and query string are left out so the topic is never logged.
        # The path arrives percent-decoded, so quote it again. request.url is
        # re-parsed and drops characters such as newlines, so use the scope.
        logger.info(
            "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
            request_id,
            request.method,
            quote(request.scope["path"]),
            status_code,
            (time.perf_counter() - start) * 1000,
        )


class BulletinRequest(BaseModel):
    topic: str = Field(..., max_length=TOPIC_MAX_LENGTH)

    @field_validator("topic")
    @classmethod
    def topic_not_blank(cls, v: str) -> str:
        # Reject empty/whitespace-only topics before they reach the retriever.
        v = v.strip()
        if not v:
            raise ValueError("topic must not be empty")
        return v


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/articles")
def articles():
    # Lists the corpus the fallback path retrieves from (the same
    # NewsRetriever instance), so callers can see which topics it covers.
    return {
        "articles": [
            {"id": doc["id"], "title": doc["title"]} for doc in _retriever.documents
        ]
    }


@app.post("/bulletin")
def bulletin(req: BulletinRequest):
    return generate_bulletin(req.topic)
