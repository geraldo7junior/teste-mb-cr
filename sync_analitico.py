import os
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne
from pymongo.collection import Collection


load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")

TRANSACIONAL_DB = os.getenv("TRANSACIONAL_DB", "produtosdb")
TRANSACIONAL_COLLECTION = os.getenv("TRANSACIONAL_COLLECTION", "produtos")

ANALITICO_DB = os.getenv("ANALITICO_DB", "produtos_analytics")
ANALITICO_COLLECTION = os.getenv("ANALITICO_COLLECTION", "produtos_copia")
ANALITICO_RESULT_COLLECTION = os.getenv("ANALITICO_RESULT_COLLECTION", "analises_produtos")
ANALITICO_CONTROL_COLLECTION = os.getenv("ANALITICO_CONTROL_COLLECTION", "controle_sync")

SYNC_PROCESS_NAME = "sync_produtos_transacional_para_analitico"


def get_client() -> MongoClient:
    if not MONGODB_URI:
        raise ValueError("A variável MONGODB_URI não foi definida")
    return MongoClient(MONGODB_URI)


def get_last_sync(control_collection: Collection) -> Optional[datetime]:
    doc = control_collection.find_one({"process_name": SYNC_PROCESS_NAME})
    if doc:
        return doc.get("last_synced_reference_at")
    return None


def update_sync_metadata(
    control_collection: Collection,
    last_synced_reference_at: Optional[datetime],
    copied_count: int,
    analysis_generated: bool,
    source_total_count: int,
    changed_docs_count: int
) -> None:
    control_collection.update_one(
        {"process_name": SYNC_PROCESS_NAME},
        {
            "$set": {
                "process_name": SYNC_PROCESS_NAME,
                "last_synced_reference_at": last_synced_reference_at,
                "last_run_at": datetime.now(timezone.utc),
                "last_copied_count": copied_count,
                "last_analysis_generated": analysis_generated,
                "source_total_count": source_total_count,
                "changed_docs_count": changed_docs_count
            }
        },
        upsert=True
    )


def normalize_reference_date(doc: Dict[str, Any]) -> Optional[datetime]:
    updated_at = doc.get("updatedAt")
    created_at = doc.get("createdAt")
    if updated_at is not None:
        return updated_at
    if created_at is not None:
        return created_at
    return None


def fetch_new_or_updated_documents(
    trans_collection: Collection,
    last_sync: Optional[datetime]
) -> List[Dict[str, Any]]:
    if last_sync is None:
        return list(trans_collection.find({}))

    query = {
        "$or": [
            {"updatedAt": {"$gt": last_sync}},
            {"createdAt": {"$gt": last_sync}}
        ]
    }
    return list(trans_collection.find(query))


def copy_to_analytic(
    docs: List[Dict[str, Any]],
    analytic_collection: Collection
) -> int:
    if not docs:
        return 0

    operations = []

    for doc in docs:
        source_id = str(doc["_id"])
        analytic_doc = dict(doc)
        analytic_doc["source_id"] = source_id
        analytic_doc["copied_at"] = datetime.now(timezone.utc)

        operations.append(
            UpdateOne(
                {"source_id": source_id},
                {"$set": analytic_doc},
                upsert=True
            )
        )

    result = analytic_collection.bulk_write(operations)
    return result.upserted_count + result.modified_count + result.matched_count


def load_analytic_dataframe(analytic_collection: Collection) -> pd.DataFrame:
    docs = list(analytic_collection.find({}))
    if not docs:
        return pd.DataFrame()

    df = pd.DataFrame(docs)

    if "preco" in df.columns:
        df["preco"] = pd.to_numeric(df["preco"], errors="coerce").fillna(0)

    if "quantidade" in df.columns:
        df["quantidade"] = pd.to_numeric(df["quantidade"], errors="coerce").fillna(0)

    if "createdAt" in df.columns:
        df["createdAt"] = pd.to_datetime(df["createdAt"], errors="coerce")

    if "updatedAt" in df.columns:
        df["updatedAt"] = pd.to_datetime(df["updatedAt"], errors="coerce")

    if "copied_at" in df.columns:
        df["copied_at"] = pd.to_datetime(df["copied_at"], errors="coerce")

    return df


def build_analysis_documents(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df.empty:
        return []

    df = df.copy()

    if "categoria" not in df.columns:
        df["categoria"] = "Sem categoria"

    if "nome" not in df.columns:
        df["nome"] = "Sem nome"

    df["valor_estoque"] = df["preco"] * df["quantidade"]

    generated_at = datetime.now(timezone.utc)
    docs: List[Dict[str, Any]] = []

    docs.append({
        "analysis_type": "resumo_geral",
        "generated_at": generated_at,
        "total_produtos": int(len(df)),
        "total_categorias": int(df["categoria"].nunique(dropna=True)),
        "preco_medio": float(df["preco"].mean()),
        "preco_maximo": float(df["preco"].max()),
        "preco_minimo": float(df["preco"].min()),
        "quantidade_total": int(df["quantidade"].sum()),
        "valor_total_estoque": float(df["valor_estoque"].sum())
    })

    resumo_categoria_df = (
        df.groupby("categoria", dropna=False)
        .agg(
            total_produtos=("nome", "count"),
            preco_medio=("preco", "mean"),
            quantidade_total=("quantidade", "sum"),
            valor_total_estoque=("valor_estoque", "sum")
        )
        .reset_index()
        .sort_values("valor_total_estoque", ascending=False)
    )

    for _, row in resumo_categoria_df.iterrows():
        docs.append({
            "analysis_type": "resumo_por_categoria",
            "generated_at": generated_at,
            "categoria": None if pd.isna(row["categoria"]) else str(row["categoria"]),
            "total_produtos": int(row["total_produtos"]),
            "preco_medio": float(row["preco_medio"]),
            "quantidade_total": int(row["quantidade_total"]),
            "valor_total_estoque": float(row["valor_total_estoque"])
        })

    top_df = (
        df[["nome", "categoria", "preco", "quantidade", "valor_estoque"]]
        .sort_values("valor_estoque", ascending=False)
        .head(5)
    )

    for pos, (_, row) in enumerate(top_df.iterrows(), start=1):
        docs.append({
            "analysis_type": "top_produtos_valor_estoque",
            "generated_at": generated_at,
            "ranking": pos,
            "nome": str(row["nome"]),
            "categoria": str(row["categoria"]),
            "preco": float(row["preco"]),
            "quantidade": int(row["quantidade"]),
            "valor_estoque": float(row["valor_estoque"])
        })

    estoque_baixo_df = df[df["quantidade"] <= 5].copy()

    for _, row in estoque_baixo_df.iterrows():
        docs.append({
            "analysis_type": "estoque_baixo",
            "generated_at": generated_at,
            "produto_id": str(row["_id"]) if "_id" in row else None,
            "nome": str(row["nome"]),
            "categoria": str(row["categoria"]),
            "quantidade": int(row["quantidade"]),
            "preco": float(row["preco"])
        })

    return docs


def persist_analysis_results(
    result_collection: Collection,
    analysis_docs: List[Dict[str, Any]]
) -> int:
    if not analysis_docs:
        return 0

    result_collection.delete_many({})
    result = result_collection.insert_many(analysis_docs)
    return len(result.inserted_ids)


def main() -> None:
    client = get_client()

    trans_db = client[TRANSACIONAL_DB]
    analytic_db = client[ANALITICO_DB]

    trans_collection = trans_db[TRANSACIONAL_COLLECTION]
    analytic_collection = analytic_db[ANALITICO_COLLECTION]
    result_collection = analytic_db[ANALITICO_RESULT_COLLECTION]
    control_collection = analytic_db[ANALITICO_CONTROL_COLLECTION]

    source_total_count = trans_collection.count_documents({})
    print(f"Total de docs no transacional: {source_total_count}")

    last_sync = get_last_sync(control_collection)
    print(f"Último sync: {last_sync}")

    changed_docs = fetch_new_or_updated_documents(trans_collection, last_sync)
    print(f"Docs novos/alterados: {len(changed_docs)}")

    if not changed_docs:
        print("Nenhuma novidade encontrada. Encerrando sem recalcular análises.")
        update_sync_metadata(
            control_collection=control_collection,
            last_synced_reference_at=last_sync,
            copied_count=0,
            analysis_generated=False,
            source_total_count=source_total_count,
            changed_docs_count=0
        )
        return

    copied_count = copy_to_analytic(changed_docs, analytic_collection)
    print(f"Docs copiados/atualizados no analítico: {copied_count}")

    df = load_analytic_dataframe(analytic_collection)
    print(f"Registros para análise: {len(df)}")

    if df.empty:
        update_sync_metadata(
            control_collection=control_collection,
            last_synced_reference_at=last_sync,
            copied_count=copied_count,
            analysis_generated=False,
            source_total_count=source_total_count,
            changed_docs_count=len(changed_docs)
        )
        print("Base analítica vazia após sync.")
        return

    analysis_docs = build_analysis_documents(df)
    inserted_analysis_count = persist_analysis_results(result_collection, analysis_docs)

    reference_dates = []
    for doc in changed_docs:
        ref_date = normalize_reference_date(doc)
        if ref_date is not None:
            reference_dates.append(ref_date)

    new_sync_reference = max(reference_dates) if reference_dates else last_sync

    update_sync_metadata(
        control_collection=control_collection,
        last_synced_reference_at=new_sync_reference,
        copied_count=copied_count,
        analysis_generated=True,
        source_total_count=source_total_count,
        changed_docs_count=len(changed_docs)
    )

    print(f"Análises gravadas: {inserted_analysis_count}")
    print(f"Novo marco de sync: {new_sync_reference}")


if __name__ == "__main__":
    main()