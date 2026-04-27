"""
Chroma + Ollama (Qwen) RAG-style runtime prediction with online updates.

Main experiment (paper-like) behavior:
- Split train/test = 9:1 (no validation) ONLY for this RAG path.
- Build vector DB from training data.
- For each test sample:
    1) retrieve Top-K from SAME user_id history
    2) if similarity >= threshold -> ask LLM to output runtime seconds (single number)
    3) else fallback to regression prediction
    4) online update: after "job finishes" (we know y_true in offline eval), insert into DB

Notes:
- This module is optional and will only be used when explicitly enabled.
- It requires `chromadb` installed and an Ollama server running (default http://localhost:11434).
- Embeddings are produced via Ollama /api/embeddings (so no extra embedding model deps are required).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import json
import math
import time
import urllib.request

import numpy as np
import pandas as pd


@dataclass
class OraRagConfig:
    # retrieval
    top_k: int = 7
    sim_threshold: float = 0.85  # cosine similarity
    user_col: str = "user_id"
    # textification (static-only by default for sacct-like)
    text_fields: Optional[List[str]] = None
    # chroma
    persist_dir: str = "./chroma_ora"
    collection_name: str = "jobs"
    # ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "bge-m3"  # must exist in ollama
    ollama_llm_model: str = "qwen2.5:14b"  # must exist in ollama
    request_timeout_sec: float = 60.0
    # prompt
    max_context_items: int = 7
# 这是一个数据类，用于存储RAG系统的配置参数。

def _safe_str(x) -> str:
    if x is None:
        return "unknown"
    if isinstance(x, float) and np.isnan(x):
        return "unknown"
    s = str(x)
    return s if s.strip() else "unknown"
# 将任意值转换为安全的字符串表示


def textify_name_value(row: pd.Series, *, fields: List[str]) -> str:
    """
    Paper-like "name: value" format string. Deterministic.
    """
    parts = []
    for f in fields:
        parts.append(f"{f}: {_safe_str(row.get(f, 'unknown'))}")
    return "\n".join(parts)
# 将一行数据按照给定的字段列表转换为”字段：值“的文本格式

def _ollama_post_json(url: str, payload: Dict, timeout_sec: float, max_retries: int = 3) -> Dict:
    """向 Ollama 发 POST 请求；连接被对端关闭或超时时自动重试（指数退避）。"""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    last_err = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
            return json.loads(raw)
        except (OSError, ConnectionError, urllib.error.URLError) as e:
            last_err = e
            if attempt < max_retries - 1:
                wait = min(30, (2 ** attempt) * 5)
                time.sleep(wait)
            continue
    raise last_err
# 内部函数，用于向Ollama服务器发送POST请求（JSON格式）并返回响应。

def ollama_embed(text: str, *, base_url: str, model: str, timeout_sec: float) -> List[float]:
    out = _ollama_post_json(
        f"{base_url.rstrip('/')}/api/embeddings",
        {"model": model, "prompt": text},
        timeout_sec,
    )
    emb = out.get("embedding", None)
    if not isinstance(emb, list) or not emb:
        raise ValueError(f"Ollama embeddings returned invalid embedding: {out}")
    return [float(x) for x in emb]
# 调用Ollama的嵌入API，将文本转换为向量。返回浮点数列表（嵌入向量）。



def ollama_generate_number(prompt: str, *, base_url: str, model: str, timeout_sec: float) -> float:
    """
    Ask Ollama to output a single number (seconds). We parse first float-like token.
    Uses non-streaming /api/generate.
    """
    out = _ollama_post_json(
        f"{base_url.rstrip('/')}/api/generate",
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0},
        },
        timeout_sec,
    )
    text = (out.get("response") or "").strip()
    # parse first number
    import re

    m = re.search(r"(-?\d+(?:\.\d+)?)", text)
    if not m:
        raise ValueError(f"Ollama output has no number: {text!r}")
    return float(m.group(1))
# 调用Ollama的生成API，要求模型输出一个数字（浮点数）。使用正则表达式从响应中提取第一个数字。

def build_prompt(query_text: str, retrieved: List[Tuple[str, float]]) -> str:
    lines = []
    lines.append("You predict SLURM job runtime in seconds.")
    lines.append("Return ONLY one number (seconds). No other text.")
    lines.append("")
    lines.append("Query job (name: value):")
    lines.append(query_text)
    lines.append("")
    lines.append("Similar historical jobs (name: value + true_runtime_seconds):")
    for doc, rt in retrieved:
        lines.append("---")
        lines.append(doc)
        lines.append(f"true_runtime_seconds: {float(rt)}")
    lines.append("")
    lines.append("Output predicted runtime seconds as a single number.")
    return "\n".join(lines)
# 构建给LLM的提示。包括指令、查询作业和检索到的历史作业（包含真实运行时间）。要求LLM只输出一个数字。

class OraRagChroma:
    def __init__(self, cfg: OraRagConfig):
        self.cfg = cfg
        self._collection = None
        self._fields: Optional[List[str]] = None

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        try:
            import chromadb
        except Exception as e:
            raise ImportError("Missing dependency: chromadb. Install with `pip install chromadb`.") from e

        client = chromadb.PersistentClient(path=self.cfg.persist_dir)
        # cosine distance in chroma: smaller is better; similarity ~= 1 - distance
        self._collection = client.get_or_create_collection(
            name=self.cfg.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return self._collection
    # 获取ChromaDB集合（表）。如果尚未创建，则创建一个持久化的集合，使用余弦距离（相似度=1-距离）。


    def _pick_fields(self, X: pd.DataFrame) -> List[str]:
        if self.cfg.text_fields:
            fields = [f for f in self.cfg.text_fields if f in X.columns]
        else:
            fields = list(X.columns)
        # ensure user_col included for filtering, but it doesn't need to be in text
        return fields
    # 选择用于文本化的字段。如果配置中指定了text_fields，则使用这些字段（确保存在于DataFrame中），否则使用所有列。注意：用户ID列（user_col）会被用于过滤，但默认情况下不会包含在文本中（在textify_name_value中会排除）。
    
    def reset(self):
        col = self._get_collection()
        # delete all docs so each run starts from a clean state (avoids "Error finding id" from stale index)
        try:
            # chroma: get() 返回的 dict 始终含 "ids"；include 仅控制 documents/embeddings/metadatas 等
            data = col.get(include=["metadatas"])
            ids = list(data.get("ids") or [])
            if ids:
                col.delete(ids=ids)
        except Exception as e1:
            try:
                col.delete(where={"$ne": []})  # some versions use where
            except Exception:
                raise RuntimeError(
                    "Chroma collection reset failed; delete persist_dir manually and re-run. Error: %s" % e1
                ) from e1
    # 重置ChromaDB集合。删除所有文档，确保每次运行都从干净状态开始（避免“找不到id”的错误）。
    
    def build_from_training(self, X_train: pd.DataFrame, y_train: np.ndarray):
        col = self._get_collection()
        self._fields = self._pick_fields(X_train)

        total = len(X_train)
        print(f"[RAG-Chroma] 开始构建向量库（训练集 {total} 条）...")
        t_start = time.time()
        progress_interval = max(1, total // 20)  # 每 5% 打印一次

        ids = []
        docs = []
        metas = []
        embs = []
        batch_size = 100  # 批量写入 Chroma（减少 I/O）
        
        for i in range(total):
            row = X_train.iloc[i]
            user = _safe_str(row.get(self.cfg.user_col, "unknown"))
            # text excludes user_id by default if you don't want it; but keep in metadata
            text_fields = [f for f in self._fields if f != self.cfg.user_col]
            doc = textify_name_value(row, fields=text_fields)

            emb = ollama_embed(
                doc,
                base_url=self.cfg.ollama_base_url,
                model=self.cfg.ollama_embed_model,
                timeout_sec=self.cfg.request_timeout_sec,
            )
            ids.append(f"train_{i}")
            docs.append(doc)
            metas.append(
                {
                    "user_id": user,
                    "runtime": float(y_train[i]),
                    "split": "train",
                }
            )
            embs.append(emb)

            # 批量写入（每 batch_size 条或最后一批）
            if len(ids) >= batch_size or i == total - 1:
                col.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
                ids, docs, metas, embs = [], [], [], []

            # 进度打印
            if (i + 1) % progress_interval == 0 or i == total - 1:
                elapsed = time.time() - t_start
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                pct = (i + 1) / total * 100
                print(f"[RAG-Chroma] 建库进度: {i+1}/{total} ({pct:.1f}%) | 耗时: {elapsed:.1f}s | 速度: {rate:.1f} 条/s")
        
        elapsed_total = time.time() - t_start
        print(f"[RAG-Chroma] 向量库构建完成（共 {total} 条，总耗时 {elapsed_total:.1f}s，平均 {total/elapsed_total:.1f} 条/s）")
    # 使用训练数据构建向量库。对于每一行训练数据：
    # 获取用户ID。
    # 选择文本字段（排除用户ID列，因为用户ID用于过滤，不放入文本）。
    # 将行文本化。
    # 生成嵌入向量。
    # 收集到批量列表中，每100条或最后一批时写入ChromaDB。
    # 打印进度。

    def query_user_topk(self, query_row: pd.Series) -> Tuple[List[Tuple[str, float]], float]:
        """
        Returns ([(doc, runtime), ...], max_similarity)
        """
        col = self._get_collection()
        if self._fields is None:
            raise ValueError("RAG index not built; call build_from_training() first.")

        user = _safe_str(query_row.get(self.cfg.user_col, "unknown"))
        # 1.获取用户id
        text_fields = [f for f in self._fields if f != self.cfg.user_col]
        q_doc = textify_name_value(query_row, fields=text_fields)
        q_emb = ollama_embed(
            q_doc,
            base_url=self.cfg.ollama_base_url,
            model=self.cfg.ollama_embed_model,
            timeout_sec=self.cfg.request_timeout_sec,
        )
        # 2.生成查询向量
        res = col.query(
            query_embeddings=[q_emb],
            n_results=int(self.cfg.top_k),
            where={"user_id": user},
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        # 3.查询ChromaDB，获取Top-K的作业
        retrieved: List[Tuple[str, float]] = []
        sims: List[float] = []
        for doc, meta, dist in zip(docs, metas, dists):
            rt = float(meta.get("runtime", 0.0))
            retrieved.append((doc, rt))
            # cosine similarity approx
            sim = 1.0 - float(dist)
            sims.append(sim)
        # 4.将距离转换为相似度（1-距离）。
        max_sim = max(sims) if sims else 0.0
        # 5.返回Top-K的作业列表和最大相似度。
        return retrieved[: self.cfg.max_context_items], float(max_sim), q_doc
    # 查询用户的历史作业（Top-K）。返回最相似的作业列表和最大相似度。
    
    def predict_one(
        self,
        query_row: pd.Series,
        *,
        fallback_pred: float,
    ) -> Tuple[float, Dict]:
        # 1.检索相似历史作业。
        retrieved, max_sim, q_doc = self.query_user_topk(query_row)
        if not retrieved or max_sim < float(self.cfg.sim_threshold):
            return float(fallback_pred), {"used_rag": False, "max_sim": float(max_sim), "k": len(retrieved)}
        # 2.构建提示，调用Ollama的生成API，要求模型输出一个数字（浮点数）。使用正则表达式从响应中提取第一个数字。
        prompt = build_prompt(q_doc, retrieved)
        pred = ollama_generate_number(
            prompt,
            base_url=self.cfg.ollama_base_url,
            model=self.cfg.ollama_llm_model,
            timeout_sec=self.cfg.request_timeout_sec,
        )
        # 3.解析LLM的输出，如果输出不是数字，则回退到回归预测。否则，返回预测值。
        # sanitize
        if not math.isfinite(pred) or pred <= 0:
            return float(fallback_pred), {"used_rag": False, "max_sim": float(max_sim), "k": len(retrieved), "bad_llm": True}
        return float(pred), {"used_rag": True, "max_sim": float(max_sim), "k": len(retrieved)}
    # 预测一个作业的运行时间。如果相似度低于阈值，则回退到回归预测。否则，使用LLM推理。
    
    def online_update(
        self,
        row: pd.Series,
        *,
        runtime: float,
        doc_id: str,
        split: str = "test",
    ):
        col = self._get_collection()
        if self._fields is None:
            raise ValueError("RAG index not built; call build_from_training() first.")
        user = _safe_str(row.get(self.cfg.user_col, "unknown"))
        text_fields = [f for f in self._fields if f != self.cfg.user_col]
        doc = textify_name_value(row, fields=text_fields)
        # 1.文本化
        emb = ollama_embed(
            doc,
            base_url=self.cfg.ollama_base_url,
            model=self.cfg.ollama_embed_model,
            timeout_sec=self.cfg.request_timeout_sec,
        )
        # 2.生成嵌入向量
        col.add(
            ids=[doc_id],
            documents=[doc],
            metadatas=[{"user_id": user, "runtime": float(runtime), "split": split}],
            embeddings=[emb],
        )
        # 3.写入ChromaDB
    # 在线更新：将新的作业添加到ChromaDB。
