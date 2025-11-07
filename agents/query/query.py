"""
Query Agent ekosistem adaptörü:
- src/* (Chroma + E5 + Qwen) kodlarını AYNI şekilde kullanır.
- settings.yaml'dan SADECE Qwen model adını okuyan akışla uyumlu.
- A2AMessage ile JSON içerik döner.
"""
import json
from typing import Optional

from a2a.message import A2AMessage
from utils.config_loader import get_model_name

from src.config import Settings
from src.qa_agent import QueryAgent
from src.schemas import OutputSchema

DEFAULT_SETTINGS = "config/settings.yaml"
DEFAULT_PROMPTS  = "prompts/query_prompt.yaml"

def query_agent_process(
    question: str,
    k: Optional[int] = None,
    settings_path: str = DEFAULT_SETTINGS,
    prompts_path: str = DEFAULT_PROMPTS,
    sender: str = "query-agent",
    receiver: str = "coordinator",
) -> A2AMessage:
    """
    - Var olan indeksten retrieval yapar, extractive cevap üretir.
    - Tüm mantık src/* içindedir; burada sadece A2A sarımı yapılır.
    """
    # Settings: YAML sadece Qwen'i getirir; embed kod içindedir (src/config.py).
    cfg = Settings.from_yaml(settings_path)

    agent = QueryAgent(cfg, prompts_path)  # parametrelerini BOZMADAN
    out = agent.ask(question, k=k)

    if isinstance(out, OutputSchema):
        try:
            payload = out.model_dump()
        except Exception:
            payload = out.dict()
        content = {"qa_result": payload}
    else:
        content = {
            "qa_result": {
                "query": question,
                "answer": str(out),
                "reference": {"doc_id": "", "page": 0}
            }
        }

    meta_model = get_model_name("query") or cfg.qwen_model

    return A2AMessage(
        sender=sender,
        receiver=receiver,
        message_type="response",
        content=json.dumps(content, ensure_ascii=False),
        metadata={
            "model": meta_model,
            "task": "query_answer",
            "content_type": "application/json"
        }
    )
