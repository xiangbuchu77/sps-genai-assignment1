"""Question-answer generation with the Module 9 or post-trained GPT-2 policy."""

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field, StringConstraints

from assignment5.model import answer, load_policy

router = APIRouter()
Stage = Literal["sft", "rl"]
CHECKPOINTS = Path(__file__).resolve().parents[1] / "assignment5" / "checkpoints"
inference_lock = Lock()


class QuestionRequest(BaseModel):
    # Keep the request keys from the Module 9 activity.
    start_word: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
    length: int = Field(default=40, ge=1, le=96, strict=True)
    stage: Stage = "rl"


class QuestionResponse(BaseModel):
    generated_text: str
    stage: Stage


@lru_cache(maxsize=2)
def get_policy(stage: Stage):
    base_dir = Path(os.environ.get("GPT2_BASE_DIR", Path.home() / ".cache/assignment5/gpt2"))
    return load_policy(base_dir, CHECKPOINTS / f"{stage}.safetensors", device="cpu")


@router.post("/generate_with_llm", response_model=QuestionResponse)
def generate_with_llm(request: QuestionRequest):
    """Generate up to length new tokens using the selected checkpoint and greedy decoding."""
    with inference_lock:
        model, tokenizer = get_policy(request.stage)
        response = answer(model, tokenizer, request.start_word, max_new_tokens=request.length)
    return QuestionResponse(generated_text=response, stage=request.stage)
