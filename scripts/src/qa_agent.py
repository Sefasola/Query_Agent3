from __future__ import annotations
from typing import List
from langchain_core.documents import Document
import json

from .config import Settings
from .prompts_loader import get_prompt, has_root_prompt
from .embeddings import build_embeddings
from .ingest_multi import read_pdf_pages, chunk_pages, iter_pdfs
from .vectorstore import build_chroma, load_chroma, to_documents, format_context
from .qwen_llm import QwenChat
from .utils import normalize_for_compare
from .schemas import InputSchema, OutputSchema, Reference  # <<< eklendi
from utils.json_parser import parse_json  # robust JSON parse (GitHub ekosistemle aynı)

class QueryAgent:
    def __init__(self, settings: Settings, prompt_yaml: str = "prompts/query_prompt.yaml"):
        self.cfg = settings
        self.prompt_yaml = prompt_yaml
        self.emb = build_embeddings(self.cfg.embed_model)
        self.llm = QwenChat(self.cfg.qwen_model)

    # ---------- Build index for a folder of PDFs ----------
    def build_index(self, pdf_dir: str):
        all_chunks = []
        for pdf in iter_pdfs(pdf_dir):
            pages = read_pdf_pages(pdf)
            chunks = chunk_pages(pages, self.cfg.chunk_size, self.cfg.chunk_overlap)
            all_chunks.extend(chunks)
        docs = to_documents(all_chunks)
        build_chroma(docs, self.emb, self.cfg.chroma_dir)

    def _get_vs(self):
        return load_chroma(self.emb, self.cfg.chroma_dir)

    # ---------- Public structured entry ----------
    def answer(self, inp: InputSchema, k: int | None = None) -> OutputSchema:
        return self.ask(inp.query, k=k)

    # ---------- Ask (now supports single-prompt YAML) ----------
    def ask(self, question: str, k: int | None = None) -> OutputSchema:
        k = k or self.cfg.top_k
        vs = self._get_vs()

        retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": k})
        docs: List[Document] = retriever.invoke(question)
        if not docs:
            return OutputSchema(
                query=question,
                answer="BELİRTİLMEMİŞ",
                reference=Reference(doc_id="", page=0),
            )

        context = format_context(docs, max_chars=6000)
        # print("\n--- DEBUG CONTEXT PREVIEW ---\n", context[:1200], "\n-----------------------------\n")

        # --- Yol A: Yeni tek-prompt JSON (root 'prompt') ---
        if has_root_prompt(self.prompt_yaml):
            raw_prompt = get_prompt(self.prompt_yaml, "__root__", "prompt")
            user = raw_prompt.format(question=question, context=context)

            # Tek alanlı: system boş gönderilebilir
            resp = self.llm.chat("", user).strip()

            # ```json fence temizliği
            clean = resp.replace("```json", "").replace("```", "").strip()

            # Beklenen yapı
            expected = {"extractive_answer": "str", "verdict": "str"}
            try:
                obj = parse_json(clean, expected)  # ekosistemdeki robust parser
            except Exception:
                # JSON parse edilemezse BELİRTİLMEMİŞ’e düş
                return OutputSchema(
                    query=question,
                    answer="BELİRTİLMEMİŞ",
                    reference=Reference(doc_id="", page=0),
                )

            ans = (obj.get("extractive_answer") or "").strip()
            verdict = (obj.get("verdict") or "").strip().upper()

            # Boş / BELİRTİLMEMİŞ
            if (not ans) or ans.upper().startswith("BEL"):
                return OutputSchema(
                    query=question,
                    answer="BELİRTİLMEMİŞ",
                    reference=Reference(doc_id="", page=0),
                )

            # Programatik güvenlik: alt-dize kontrolü
            n_ans = normalize_for_compare(ans)
            n_ctx = normalize_for_compare(context)
            if verdict != "YES" or (n_ans not in n_ctx):
                return OutputSchema(
                    query=question,
                    answer="BELİRTİLMEMİŞ",
                    reference=Reference(doc_id="", page=0),
                )

            # Referans seçimi
            ref_idx = -1
            for i, d in enumerate(docs):
                if n_ans in normalize_for_compare(d.page_content):
                    ref_idx = i
                    break

            ref_doc = docs[ref_idx] if ref_idx != -1 else docs[0]
            doc_id = str(ref_doc.metadata.get("source") or "")
            page = int(ref_doc.metadata.get("page") or 0)

            return OutputSchema(
                query=question,
                answer=" ".join(ans.split()),
                reference=Reference(doc_id=doc_id, page=page),
            )

        # --- Yol B: Eski 2-aşamalı (geri uyumlu) ---
        sys = get_prompt(self.prompt_yaml, "extractive_no_wrap", "system")
        usr_tpl = get_prompt(self.prompt_yaml, "extractive_no_wrap", "user_template")
        user = usr_tpl.format(question=question, context=context)
        raw = self.llm.chat(sys, user).strip()

        if not raw or raw.upper().startswith("BEL") or raw == "BELİRTİLMEMİŞ":
            return OutputSchema(
                query=question,
                answer="BELİRTİLMEMİŞ",
                reference=Reference(doc_id="", page=0),
            )

        ver_sys = get_prompt(self.prompt_yaml, "verify_supported", "system")
        ver_usr = get_prompt(self.prompt_yaml, "verify_supported", "user_template").format(
            question=question, answer=raw, context=context
        )
        verdict = self.llm.chat(ver_sys, ver_usr).strip().upper()

        if verdict != "YES":
            if normalize_for_compare(raw) not in normalize_for_compare(context):
                return OutputSchema(
                    query=question,
                    answer="BELİRTİLMEMİŞ",
                    reference=Reference(doc_id="", page=0),
                )

        norm_ans = normalize_for_compare(raw)
        ref_idx = -1
        for i, d in enumerate(docs):
            if norm_ans in normalize_for_compare(d.page_content):
                ref_idx = i
                break

        ref_doc = docs[ref_idx] if ref_idx != -1 else docs[0]
        doc_id = str(ref_doc.metadata.get("source") or "")
        page = int(ref_doc.metadata.get("page") or 0)

        return OutputSchema(
            query=question,
            answer=" ".join(raw.split()),
            reference=Reference(doc_id=doc_id, page=page),
        )
