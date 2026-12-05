"""MongoDB connection helper. Loads MONGODB_URI from .env."""
import os

import certifi
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(".env")

DB_NAME = "proxypilot"
_client = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        uri = os.environ.get("MONGODB_URI")
        if not uri:
            raise RuntimeError("MONGODB_URI is not set (expected in .env)")
        kwargs = {"serverSelectionTimeoutMS": 5000}
        if uri.startswith("mongodb+srv") or "mongodb.net" in uri:
            kwargs["tlsCAFile"] = certifi.where()
        _client = MongoClient(uri, **kwargs)
    return _client


def get_db():
    return get_client()[DB_NAME]


def ping() -> bool:
    get_client().admin.command("ping")
    return True


if __name__ == "__main__":
    print("MongoDB ping:", ping())
    print("Collections:", get_db().list_collection_names())
