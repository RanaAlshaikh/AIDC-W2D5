"""serving-stack: the FastAPI service (week 2, CPU, tiny model).

This is the starter. GET /health is done for you and works as soon as the model
loads: treat it as the worked example. Your job is the two routes marked TODO.
Correctness before speed. The model runs on CPU this week; do not add a GPU.

Run it:
    uvicorn main:app --host 0.0.0.0 --port 8000

Model: Qwen/Qwen2.5-0.5B-Instruct (about 0.5B params; loads on CPU in seconds
once cached). The first ever load downloads weights; the prep-week verify-env
pass pre-seeded the Hugging Face cache, so a cached load is fast.
"""
from __future__ import annotations

import os
import time
import uuid

import torch
from fastapi import Depends, FastAPI, Header, HTTPException, status
from transformers import AutoModelForCausalLM, AutoTokenizer

from schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthResponse,
    ModelList,
    ModelCard,
    Choice,
    ResponseMessage,
    Usage,
)

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
API_KEY = os.environ.get("API_KEY", "")

# Step 4 ceiling: parse MAX_TOKENS if provided
raw_max_tokens = os.environ.get("MAX_TOKENS", "")
MAX_TOKENS_CEILING = int(raw_max_tokens) if raw_max_tokens.isdigit() else None

app = FastAPI(title="serving-stack", version="wk2")

# Loud startup warning if API_KEY is unset
if not API_KEY:
    print("WARNING: API_KEY is unset. Running /v1/* open without authentication.")

# Load once at import time. CPU only this week.
print(f"loading {MODEL_ID} on cpu ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
model.to("cpu")
model.eval()
print("model ready")


def verify_api_key(authorization: str | None = Header(None)) -> None:
    """Validate Bearer token on /v1/* endpoints."""
    if API_KEY:
        expected = f"Bearer {API_KEY}"
        if not authorization or authorization != expected:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized: invalid or missing Bearer token",
            )


# ---------------------------------------------------------------------------
# GET /health  -- Liveness & readiness probe (NEVER authenticated)
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model=MODEL_ID)


# ---------------------------------------------------------------------------
# GET /v1/models
# ---------------------------------------------------------------------------
@app.get("/v1/models", response_model=ModelList, dependencies=[Depends(verify_api_key)])
def list_models() -> ModelList:
    return ModelList(
        object="list",
        data=[
            ModelCard(
                id=MODEL_ID,
                object="model",
                created=int(time.time()),
                owned_by="serving-stack",
            )
        ],
    )


# ---------------------------------------------------------------------------
# POST /v1/chat/completions
# ---------------------------------------------------------------------------
@app.post("/v1/chat/completions", response_model=ChatCompletionResponse, dependencies=[Depends(verify_api_key)])
def chat_completions(req: ChatCompletionRequest) -> ChatCompletionResponse:
    # Step 4 token ceiling: clamp requested tokens if MAX_TOKENS is set
    max_gen_tokens = req.max_tokens or 256
    if MAX_TOKENS_CEILING is not None:
        max_gen_tokens = min(max_gen_tokens, MAX_TOKENS_CEILING)

    # 1. Build the prompt with the chat template
    messages_payload = [m.model_dump() for m in req.messages]
    input_ids = tokenizer.apply_chat_template(
        messages_payload,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    # 2. Count prompt tokens
    prompt_tokens = input_ids.shape[1]

    # 3. Generate (no_grad, handle temperature)
    with torch.no_grad():
        if req.temperature is not None and req.temperature > 0.0:
            out = model.generate(
                input_ids,
                max_new_tokens=max_gen_tokens,
                do_sample=True,
                temperature=req.temperature,
            )
        else:
            out = model.generate(
                input_ids,
                max_new_tokens=max_gen_tokens,
                do_sample=False,
            )

    # 4. Decode only the newly generated tokens
    new_tokens = out[0][prompt_tokens:]
    completion_tokens = len(new_tokens)

    # 5. Decode to string
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # 6. Determine finish reason
    finish_reason = "length" if completion_tokens >= max_gen_tokens else "stop"

    # 7. Assemble and return the ChatCompletionResponse
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        object="chat.completion",
        created=int(time.time()),
        model=req.model,
        choices=[
            Choice(
                index=0,
                message=ResponseMessage(role="assistant", content=text),
                finish_reason=finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )

# ---------------------------------------------------------------------------
# Streaming is a DELTA STEP, not required for the green check. See the README.
# When you add it: same route, if req.stream is True return a
# StreamingResponse of Server-Sent Events. Each event is
#   data: {chat.completion.chunk with choices[0].delta.content}\n\n
# and the stream ends with the literal line
#   data: [DONE]\n\n
# ---------------------------------------------------------------------------
