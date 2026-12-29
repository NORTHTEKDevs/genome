# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Facts, history, decisions and repair through AsyncMemory."""

from __future__ import annotations

import asyncio
import inspect
import time

import pytest

from genome.memory.async_facade import AsyncMemory
from genome.memory.decisions import RetryAuthorityError
from genome.memory.facade import Memory
from tests.memory._fake_embed import FakeEmbeddingProvider

METHODS = [
    "find_or_create_entity", "list_entities", "record_fact", "invalidate_fact",
    "entity_timeline", "current_facts", "facts_valid_at", "facts_known_at",
    "merge_entity_facts", "repair_timelines", "record_decision", "get_decision",
    "list_decisions", "explain_decision", "may_retry_decision", "retry_decision",
    "revoke_retry", "decision_audit", "admin_delete_decision",
]


@pytest.mark.parametrize("name", METHODS)
def test_the_async_method_matches_the_sync_one(name):
    method = getattr(AsyncMemory, name)
    assert inspect.iscoroutinefunction(method)
    assert inspect.signature(method) == inspect.signature(getattr(Memory, name))
    assert method.__doc__


def test_a_decision_and_its_history_end_to_end():
    async def run():
        async with AsyncMemory(embedding_provider=FakeEmbeddingProvider(dim=16)) as m:
            entity = await m.find_or_create_entity("order 1", user_id="u1")
            assert [e.id for e in await m.list_entities(user_id="u1")] == [entity.id]
            fact = await m.record_fact(entity.id, "status", "damaged", user_id="u1")
            assert await m.current_facts(entity.id) == await m.facts_valid_at(
                entity.id, time.time()
            ) == await m.entity_timeline(entity.id)
            decision = await m.record_decision(
                "approve", entity_id=entity.id, retry_authority="boss", issue_retry_token=True
            )
            with pytest.raises(RetryAuthorityError):
                await m.retry_decision(decision.id, "deny", actor="boss")
            token = decision.retry_token
            assert await m.may_retry_decision(decision.id, actor="boss", retry_token=token)
            retried = await m.retry_decision(
                decision.id, "deny", actor="boss", retry_token=token
            )
            assert (await m.get_decision(retried.id)).revises == decision.id
            assert len(await m.list_decisions(user_id="u1")) == 2
            assert len((await m.explain_decision(decision.id)).facts) == 1
            assert len((await m.decision_audit(decision.id))["revision_chain"]) == 2

            await asyncio.sleep(0.03)
            before = time.time()
            await asyncio.sleep(0.03)
            assert await m.delete(fact.id)
            assert await m.current_facts(entity.id) == []
            assert len(await m.facts_known_at(entity.id, known_at=before)) == 1
            assert await m.delete(fact.id, erase=True)
            assert await m.facts_known_at(entity.id, known_at=before) == []
            assert (await m.repair_timelines()).changes == ()
            await m.admin_delete_decision(retried.id, reason="test")
            assert await m.get_decision(retried.id) is None

    asyncio.run(run())
