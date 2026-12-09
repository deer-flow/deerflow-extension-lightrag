"""Exercise real HTTPX/SSL construction with only the network response replaced."""

import asyncio
import ssl

import httpx
import pytest


@pytest.mark.asyncio
async def test_lightrag_relation_ssl_setup_is_off_loop(monkeypatch):
    from deerflow_extension_lightrag import LightRAGProvider

    from deerflow.knowledge import KnowledgeRequestContext

    monkeypatch.setenv("LR_BLOCKING_KEY", "synthetic")
    provider = LightRAGProvider({"base_url": "https://lightrag.invalid", "api_key_env": "LR_BLOCKING_KEY", "user_ids": ["alice"]})

    async def send(self, request, **kwargs):
        return httpx.Response(200, request=request, json={"status": "success", "data": {"entities": [], "relationships": [], "chunks": []}})

    original = ssl.create_default_context

    def ssl_context(*args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return original(*args, **kwargs)
        raise AssertionError("SSL trust loading must run off the event loop")

    monkeypatch.setattr(ssl, "create_default_context", ssl_context)
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    assert not (await provider.relations_search("q", context=KnowledgeRequestContext("alice"))).hits
