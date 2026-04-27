#!/usr/bin/env python3
"""
查看 Chroma 向量库内容的工具脚本
"""

import argparse
import sys

try:
    import chromadb
except ImportError:
    print("错误：需要安装 chromadb。运行: pip install chromadb")
    sys.exit(1)


def view_collection(persist_dir: str, collection_name: str, limit: int = 10):
    """查看向量库集合的内容"""
    client = chromadb.PersistentClient(path=persist_dir)
    
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as e:
        print(f"错误：无法获取集合 '{collection_name}'：{e}")
        print(f"提示：向量库目录: {persist_dir}")
        print("可能原因：")
        print("  1. 集合不存在（还没运行过 RAG 建库）")
        print("  2. 集合名不匹配")
        return
    
    # 获取总数
    count = collection.count()
    print(f"\n集合 '{collection_name}' 统计：")
    print(f"  总文档数: {count}")
    
    if count == 0:
        print("  集合为空")
        return
    
    # 获取前 N 条
    results = collection.get(limit=limit)
    
    print(f"\n前 {min(limit, count)} 条文档预览：")
    print("=" * 80)
    
    ids = results.get("ids", [])
    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])
    
    for i, (doc_id, doc, meta) in enumerate(zip(ids, documents, metadatas), 1):
        print(f"\n[{i}] ID: {doc_id}")
        print(f"    Metadata: {meta}")
        print(f"    Document (前200字符):")
        doc_preview = doc[:200] + "..." if len(doc) > 200 else doc
        for line in doc_preview.split("\n")[:5]:  # 只显示前5行
            print(f"      {line}")
        if len(doc_preview.split("\n")) > 5:
            print(f"      ... (共 {len(doc.split(chr(10)))} 行)")
        print("-" * 80)
    
    # 按 user_id 统计
    if metadatas:
        user_counts = {}
        for meta in metadatas:
            user = meta.get("user_id", "unknown")
            user_counts[user] = user_counts.get(user, 0) + 1
        
        print(f"\n按 user_id 统计（前10个用户）：")
        sorted_users = sorted(user_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        for user, cnt in sorted_users:
            print(f"  {user}: {cnt} 条")


def list_collections(persist_dir: str):
    """列出所有集合"""
    client = chromadb.PersistentClient(path=persist_dir)
    collections = client.list_collections()
    
    print(f"\n向量库目录: {persist_dir}")
    print(f"集合列表（共 {len(collections)} 个）：")
    for col in collections:
        count = col.count()
        print(f"  - {col.name}: {count} 条文档")


def main():
    parser = argparse.ArgumentParser(description="查看 Chroma 向量库内容")
    parser.add_argument("--chroma-dir", type=str, default="./chroma_ora",
                       help="Chroma 持久化目录（默认 ./chroma_ora）")
    parser.add_argument("--collection", type=str, default="jobs_rag",
                       help="集合名（默认 jobs_rag）")
    parser.add_argument("--limit", type=int, default=10,
                       help="预览文档数量（默认 10）")
    parser.add_argument("--list", action="store_true",
                       help="只列出所有集合，不查看内容")
    
    args = parser.parse_args()
    
    if args.list:
        list_collections(args.chroma_dir)
    else:
        view_collection(args.chroma_dir, args.collection, args.limit)


if __name__ == "__main__":
    main()
