# Copyright (c) 2026 OceanBase.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Durable background continuation of a registered Source page."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from powercontext.builtin.inference import InvalidInferenceOutputError
from powercontext.builtin.persistence.processing_intents import ArtifactProcessingIntentRepository
from powercontext.builtin.runtime import open_builtin_contexts, open_builtin_runtime
from powercontext.builtin.runtime.family_processing import FAMILY_BINDINGS, process_family_invocation
from powercontext.builtin.runtime.processing_contracts import ArtifactProcessingWorkAssignment
from powercontext.builtin.runtime.processing_discovery import SourceProcessingPendingProvider
from tests.e2e.dream_support import atomic_memory_pipeline
from tests.e2e.test_atomic_memory_origin_cursor import _config, _deliver, _RecordingExtractor
from tests.e2e.test_source_sharing_processing import _Experience, _Profile, _scopes
from tests.processing_claims import claim_intent


async def _take(ctx, scope, family, *, overlap=False):
    binding = FAMILY_BINDINGS[family]
    intents = ArtifactProcessingIntentRepository()
    async with ctx.database.transaction() as conn:
        (row,) = await intents.scan_schedule(conn, binding)
        assert row.scope_id == scope and row.claim_token is None
        token = f"worker-{row.requested_generation}"
        await claim_intent(conn, scope, binding, token)
        if overlap:
            await intents.request(conn, scope, binding)
        return ArtifactProcessingWorkAssignment(binding, scope, family, row.requested_generation, token)


@pytest.mark.parametrize("family", ["memory", "experience", "profile"])
def test_one_request_drains_registered_origins_across_restart(tmp_path, family):
    async def run():
        config = _config(tmp_path / "continue.db")
        binding = FAMILY_BINDINGS[family]
        intents = ArtifactProcessingIntentRepository()
        async with open_builtin_runtime(config) as runtime:
            _, _, user = await _deliver(runtime)
            if family == "profile":
                assert runtime.profiles is not None
                await runtime.profiles.put_policy(
                    user, generation_enabled=True, expected_version=0, activation_mode="automatic"
                )
            async with runtime.primary_database.transaction() as conn:
                await intents.request(conn, user, binding)
        for generation, expected in enumerate((1, 2, 5), 1):
            async with open_builtin_contexts(
                config,
                candidate_pipeline=atomic_memory_pipeline(_RecordingExtractor()),
                experience_pipeline=_Experience(),
            ) as ctx:
                ctx.profiles.generator = _Profile()
                # A request arriving during the second invocation already covers the third origin.
                work = await _take(ctx, user, family, overlap=generation == 2)
                assert work.claimed_request_generation == generation
                await process_family_invocation(ctx, work, config=config)
                await process_family_invocation(ctx, work, config=config)
                async with ctx.database.transaction() as conn:
                    stored = await ctx.repositories.cursors.load(conn, user, binding)
                    assert stored is not None and stored.cursor.sequence == expected
                    if expected == 5:
                        assert not await intents.scan_schedule(conn, binding)

    asyncio.run(run())


def test_profile_respects_retry_deadline_and_stops_for_review(tmp_path, monkeypatch):
    class Flaky(_Profile):
        async def generate(self, value):
            if not self.inputs:
                self.inputs.append([])
                raise InvalidInferenceOutputError("profile.generate", "invalid")
            return await super().generate(value)

    async def run():
        clock = AsyncMock(return_value=datetime.fromtimestamp(100, UTC))
        monkeypatch.setattr("powercontext.builtin.runtime.processing_schedule.database_utc_now", clock)
        config = _config(tmp_path / "review.db")
        binding = FAMILY_BINDINGS["profile"]
        intents = ArtifactProcessingIntentRepository()
        async with open_builtin_contexts(config) as ctx:
            group, user = await _scopes(ctx)
            await ctx.profiles.put_policy(
                user, generation_enabled=True, expected_version=0, activation_mode="review_required"
            )
            msg = await ctx.records.create_source(group, "content", "First")
            await ctx.source_sharing.subscribe(group, [{"scope_id": user}], source_id=msg.source_id)
            ctx.profiles.generator = Flaky()
            provider = SourceProcessingPendingProvider(ctx.database, binding, "profile")
            async with ctx.database.transaction() as conn:
                await intents.request(conn, user, binding)
            work = await _take(ctx, user, "profile")
            with pytest.raises(InvalidInferenceOutputError):
                await process_family_invocation(ctx, work, config=config)
            async with ctx.database.transaction() as conn:
                assert not await provider.ready_requests(conn, frozenset({user}))
                clock.return_value = datetime.fromtimestamp(200, UTC)
                assert await provider.ready_requests(conn, frozenset({user})) == {user}
            retry = await _take(ctx, user, "profile")
            await process_family_invocation(ctx, retry, config=config)
            async with ctx.database.transaction() as conn:
                assert not await intents.scan_schedule(conn, binding)
                policy = await ctx.profiles.policies.get(conn, user)
                assert policy is not None and policy.pending_candidate_id is not None

    asyncio.run(run())


@pytest.mark.parametrize("decision", ["approve", "reject", "purge", "overlap", "manual", "disabled"])
def test_profile_review_resumes_only_the_registered_background_page(tmp_path, decision):
    from tests.e2e.test_profile_origin_cursor import _deliver as deliver_for_review
    from tests.e2e.test_profile_origin_cursor import _Profile as RecordingProfile

    async def run():
        config = _config(tmp_path / "profile-review.db")
        binding = FAMILY_BINDINGS["profile"]
        intents = ArtifactProcessingIntentRepository()
        async with open_builtin_runtime(config, dispatch_processing=False) as runtime:
            origin, user, _ = await deliver_for_review(runtime, review=True)

        async with open_builtin_contexts(config) as ctx:
            generator = RecordingProfile()
            ctx.profiles.generator = generator
            review = ctx.review(user)

            async def pending():
                async with ctx.database.transaction() as conn:
                    assert not await intents.scan_schedule(conn, binding)
                policy = await ctx.profiles.get_policy(user)
                assert policy.pending_candidate_id is not None
                return policy.pending_candidate_id

            if decision == "manual":
                await ctx.profiles.flush(user)
            else:
                async with ctx.database.transaction() as conn:
                    await intents.request(conn, user, binding)
                await process_family_invocation(ctx, await _take(ctx, user, "profile"), config=config)
            candidate = await pending()
            assert generator.batches == [["Friday", "Morning"]]
            # Input beyond the registered page must wait for the next scheduled scan.
            await ctx.records.create_source(user, "content", "Next page")
            if decision == "purge":
                await ctx.source_sharing.purge(origin, "content", "weekday")
            elif decision == "overlap":
                async with ctx.database.transaction() as conn:
                    await intents.request(conn, user, binding)
            elif decision == "disabled":
                policy = await ctx.profiles.get_policy(user)
                await ctx.profiles.put_policy(user, generation_enabled=False, expected_version=policy.version)
            if decision == "reject":
                await review.reject(candidate, 1, "Temporary")
            else:
                result = await review.approve(candidate, 1)
                if decision == "purge":
                    assert result.decision_reason == "source_input_unavailable"
                    await process_family_invocation(ctx, await _take(ctx, user, "profile"), config=config)
                    assert generator.batches[-1] == ["Morning"]
                    await review.reject(await pending(), 1, "Temporary")
            if decision not in {"manual", "disabled"}:
                work = await _take(ctx, user, "profile")
                assert work.claimed_request_generation == (3 if decision == "purge" else 2)
                await process_family_invocation(ctx, work, config=config)
                assert generator.batches[-1] == ["Tea"]
                await review.reject(await pending(), 1, "Temporary")
            async with ctx.database.transaction() as conn:
                assert not await intents.scan_schedule(conn, binding)
                stored = await ctx.repositories.cursors.load(conn, user, binding)
                assert stored is not None and stored.cursor.sequence == (1 if decision in {"manual", "disabled"} else 3)

    asyncio.run(run())
