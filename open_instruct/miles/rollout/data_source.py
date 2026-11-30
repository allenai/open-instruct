#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Adapt the MILES buffered data source for prompt selection and recoverable runs.
The wrapper skips prompts named in a frozen exclusion table and tracks outstanding
prompt groups alongside the dataset cursor, so retries and resumes regenerate
unconsumed work rather than losing it or reusing partial responses. It also waits
for dashboard telemetry to drain before the rollout actor shuts down.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import ray
import torch
from miles.dashboard import backend, hooks
from miles.utils.types import Sample

from open_instruct import logger_utils
from open_instruct.miles.datasets import record_selection, recording, replay_evidence
from open_instruct.miles.rollout import pool_provider, prompt_provider, provider_source

logger = logger_utils.setup_logger(__name__)


class DashboardDrainingRolloutDataSource:
    """Delegate to MILES' buffered data source and drain telemetry on close.

    MILES calls ``data_source.close()`` in the rollout-manager actor before the
    driver shuts down the dashboard collector. That is the only lifecycle seam
    needed to turn the trajectory sink's fire-and-forget flush into a durable
    actor barrier, without patching MILES itself.

    Args:
        args: Parsed MILES runtime arguments.

    """

    def __init__(self, args: Any, *, provider: prompt_provider.PromptProvider | None = None) -> None:
        """Initialize the MILES buffered-data-source delegate."""

        core = getattr(args, "olmo_core", None)
        if (
            getattr(core, "prompt_provider", "shuffle") == "mixture"
            and getattr(core, "selection_table", None) is not None
        ):
            raise ValueError(
                "Mixtures cannot yet be combined with a frozen prompt-exclusion table; "
                "remove [selection]. Exclusions must be applied within each source to preserve its allocation."
            )
        self._delegate = provider_source.ProviderRolloutDataSource(args, provider=provider)
        self._cursor_lock = threading.RLock()
        self._pending_groups: dict[int, Any] = {}
        self._recovery_groups: list[Any] | None = None
        self._fully_async = bool(getattr(args, "fully_async", False))
        self._collect_dashboard = bool(getattr(args, "use_miles_dashboard", False))
        self._selection = record_selection.Selection(args) if getattr(core, "selection_table", None) else None
        self._feedback_core = None
        # Pool exposure staged per update, awaiting its optimizer commit. Prepared-batch
        # overlap stages update N + 1 while update N trains, so two may be outstanding.
        self._exposure_batches: dict[int, list[int]] = {}
        if self._delegate.provider.requires_feedback and (
            not self._fully_async or not getattr(core, "records_root", None) or self._selection is not None
        ):
            raise ValueError("Feedback providers require fully async inference records and no frozen exclusion table")
        if self._delegate.provider.requires_feedback or (
            getattr(core, "prompt_provider", "shuffle") == "mixture" and getattr(core, "records_root", None)
        ):
            recording.bind_feedback(core, self)
            self._feedback_core = core

    def __getattr__(self, name: str) -> Any:
        """Delegate attributes not implemented by this lifecycle adapter."""
        return getattr(self._delegate, name)

    def feedback(self, records: list[dict[str, Any]]) -> None:
        """Deliver native records with selection identity from the pristine ledger."""
        with self._cursor_lock:
            for record in records:
                identity = record.get("group_index")
                group = self._pending_groups.get(identity) if isinstance(identity, int) else None
                if group:
                    metadata = group[0].metadata or {}
                    # Also persist these fields in the recorder's audit row.
                    record.update(
                        {
                            key: metadata[key]
                            for key in (
                                prompt_provider.SELECTION_ID,
                                prompt_provider.REVIEW,
                                replay_evidence.SELECTION_ID,
                                replay_evidence.REPLAY,
                                replay_evidence.KEY,
                                "pool_selection_id",
                                "pool_id",
                                "sampling_pool",
                                "sampling_stage",
                                "mixture_source",
                                "mixture_source_epoch",
                                "origin_id",
                                "source_dataset",
                                "source_row",
                                "release_id",
                                "record_id",
                                "labeling_version",
                                "prepared_sample_id",
                                "sample_id",
                            )
                            if key in metadata
                        }
                    )
                    record["expected_group_size"] = len(group)
            self._delegate.provider.feedback(records)

    def provider_metrics(self):
        """Read feedback-provider metrics under the same lock as selection/checkpoints."""
        with self._cursor_lock:
            metrics = getattr(self._delegate.provider, "metrics", None)
            return metrics() if metrics else {}

    def pool_exhausted(self):
        with self._cursor_lock:
            return (
                getattr(getattr(self._delegate.args, "olmo_core", None), "prompt_provider", "") == "pools"
                and not self._delegate.buffer
                and not self._delegate.provider.available()
            )

    def stage_training_batch(self, rollout_id, samples):
        if getattr(getattr(self._delegate.args, "olmo_core", None), "prompt_provider", "") != "pools":
            return
        with self._cursor_lock:
            counts = {}
            for sample in samples:
                identity = sample.metadata["pool_selection_id"]
                counts[identity] = counts.get(identity, 0) + 1
            if len(counts) != self._delegate.args.rollout_batch_size or any(
                count != self._delegate.args.n_samples_per_prompt for count in counts.values()
            ):
                raise ValueError("Exposure batch must contain complete prompt groups")
            staged = self._exposure_batches
            if staged and (len(staged) > 1 or rollout_id != max(staged) + 1):
                # Only the batch prepared for the next update may join the one in training.
                raise RuntimeError("Uncommitted exposure batch")
            if any(counts.keys() & selections for selections in staged.values()):
                raise RuntimeError("Prompt group staged for two exposure batches")
            staged[rollout_id] = sorted(counts)

    def commit_training_batch(self, rollout_id):
        with self._cursor_lock:
            staged = self._exposure_batches
            if rollout_id not in staged and self._delegate.provider.committed_update == rollout_id:
                metrics = self._delegate.provider.metrics()
                if "rollout/pool_stage/index" in metrics:
                    metrics = metrics | {
                        "rollout/pool_stage/completed_in_update": getattr(
                            self._delegate.provider, "last_commit_completed_stages", 0
                        )
                    }
                return metrics
            if rollout_id not in staged or rollout_id != min(staged):
                # Updates commit in training order, never ahead of an earlier staged batch.
                raise RuntimeError("Missing or mismatched exposure batch")
            batch = (rollout_id, staged[rollout_id])
            selections = [
                {
                    "selection_id": selection,
                    **{
                        key: value
                        for key, value in self._delegate.provider.pending[selection]["metadata"].items()
                        if key in pool_provider.RECEIPT_FIELDS
                    },
                }
                for selection in batch[1]
            ]
            self._delegate.provider.commit(rollout_id, batch[1])
            del staged[rollout_id]
            metrics = self._delegate.provider.metrics()
            if "rollout/pool_stage/index" in metrics:
                metrics = metrics | {
                    "rollout/pool_stage/completed_in_update": getattr(
                        self._delegate.provider, "last_commit_completed_stages", 0
                    )
                }
            if not hasattr(self, "_exposure_attempt"):
                self._exposure_attempt = uuid.uuid4().hex
            receipt = {
                "update": rollout_id + 1,
                "selection_ids": batch[1],
                "selections": selections,
                "population_identity": self._delegate.provider.identity["manifest"],
                "metrics": metrics,
                "attempt": self._exposure_attempt,
                "resume_from_update": self._delegate.args.start_rollout_id,
            }
            # Small, durable per-update records; no response text or token dumps.
            root = Path(self._delegate.args.olmo_core.records_root)
            root.mkdir(parents=True, exist_ok=True)
            with (root / f"pool-exposure-{self._exposure_attempt}.jsonl").open("a") as stream:
                stream.write(json.dumps(receipt, sort_keys=True) + "\n")
            return metrics

    def get_samples(self, num_samples: int) -> Any:
        """Return samples from the underlying MILES data source."""
        with self._cursor_lock:
            if self._selection is None:
                groups = self._delegate.get_samples(num_samples)
            else:
                # Skipped prompts never enter the restart ledger; the saved cursor moves past
                # them, and the frozen table skips the same prompts again after a resume.
                dataset = getattr(self._delegate, "dataset", None)
                limit = len(dataset) if dataset is not None else 1_000_000
                groups = record_selection.take(self._delegate.get_samples, num_samples, self._selection.keep, limit)
            if self._recovery_groups is not None:
                self._recovery_groups.extend(copy.deepcopy(groups))
            for group in groups:
                identity = group[0].group_index
                if identity not in self._pending_groups:
                    self._pending_groups[identity] = copy.deepcopy(group)
            return groups

    def add_samples(self, samples: Any) -> None:
        """Return aborted samples to the underlying MILES buffer."""
        with self._cursor_lock:
            self._delegate.add_samples(samples)
            if not self._fully_async:
                # Sync generation returns its unused groups after joining all work.
                # Everything else was consumed or intentionally discarded.
                self._pending_groups = self._sync_buffered_groups()

    def _sync_buffered_groups(self) -> dict[int, Any]:
        """Keep pristine prompts in buffer order, never the partial responses."""
        groups = {}
        for group in self._delegate.buffer:
            identity = group[0].group_index
            if identity not in self._pending_groups:
                raise RuntimeError(f"sync buffered prompt group {identity} has no pristine prompt record")
            if identity in groups:
                raise RuntimeError(f"duplicate sync buffered prompt group {identity}")
            groups[identity] = self._pending_groups[identity]
        return groups

    def begin_recovery_batch(self) -> None:
        """Retain pristine prompts until this synchronous batch completes."""
        with self._cursor_lock:
            if self._fully_async or self._recovery_groups is not None:
                raise RuntimeError("recovery batch requires an idle synchronous data source")
            self._recovery_groups = []

    def recovery_group_indices(self) -> list[int]:
        """Expose acquired prompt identities for recovery evidence."""
        with self._cursor_lock:
            if self._recovery_groups is None:
                raise RuntimeError("no recovery batch is active")
            return [group[0].group_index for group in self._recovery_groups]

    def finish_recovery_batch(self, *, retry: bool) -> int:
        """Requeue all acquired groups after the generation thread has joined.

        The dataset cursor stays advanced: these exact identities now live in
        the buffer. Generated responses and partially completed groups are never
        reused, and no acquired prompt is silently skipped by a recovery retry.
        """
        with self._cursor_lock:
            if self._recovery_groups is None:
                raise RuntimeError("no recovery batch is active")
            groups = self._recovery_groups
            if retry:
                identities = [group[0].group_index for group in groups]
                if len(set(identities)) != len(identities):
                    raise RuntimeError("duplicate prompt identity in recovery batch")
                self._delegate.buffer = groups + self._delegate.buffer
            self._recovery_groups = None
            return len(groups)

    def discard_groups(self, groups: Any) -> None:
        """Release selections explicitly dropped by the asynchronous producer."""
        with self._cursor_lock:
            self.feedback(
                [
                    {"kind": "disposition", "disposition": "discarded", "group_index": group[0].group_index}
                    for group in groups
                ]
            )
            self.acknowledge_groups(groups)

    def acknowledge_groups(self, groups: Any) -> None:
        """Retire consumed or intentionally dropped prompts from the restart ledger."""
        if self._fully_async:
            with self._cursor_lock:
                for group in groups:
                    identity = group[0].group_index
                    if identity not in self._pending_groups:
                        raise RuntimeError(f"async prompt group {identity} was not outstanding")
                    if self._delegate.provider.requires_feedback:
                        self.feedback(
                            [{"kind": "disposition", "disposition": "acknowledged", "group_index": identity}]
                        )
                    del self._pending_groups[identity]

    def requeue_pending_groups(self, identities: list[int]) -> int:
        """Requeue joined, unconsumed work and release its staged exposure atomically."""
        with self._cursor_lock:
            identities = list(dict.fromkeys(identities))
            if not self._fully_async or any(i not in self._pending_groups for i in identities):
                raise RuntimeError("cannot requeue an untracked async prompt group")
            selected = set(identities)
            groups = [copy.deepcopy(self._pending_groups[i]) for i in identities]
            selections = {(group[0].metadata or {}).get("pool_selection_id") for group in groups}
            released = []
            for update, batch in self._exposure_batches.items():
                if selections.intersection(batch):
                    if not selections.issuperset(batch):
                        raise RuntimeError("cannot requeue part of a staged exposure batch")
                    released.append(update)
            self._delegate.buffer = groups + [g for g in self._delegate.buffer if g[0].group_index not in selected]
            # PreparedBatch.close() joins preparation before requeueing on either
            # cancellation path. Its staged batch must be released too, so the
            # same update can be prepared again. Consumed groups fail the ledger
            # check above; unrelated staged updates retain their commit ordering.
            for update in released:
                del self._exposure_batches[update]
            return len(groups)

    def save(self, rollout_id: int) -> None:
        """Atomically save the cursor and pristine outstanding prompts together.

        Generation runs on another event-loop thread. Keep one lock across the
        cursor snapshot and prompt ledger; no generated response is checkpointed.
        Resume regenerates pending groups under the restored actor policy.
        Sync saves run between collections and retain only buffered groups;
        async saves also retain in-flight and completed-but-unconsumed groups.
        """

        delegate = self._delegate
        if not delegate.args.rollout_global_dataset:
            return
        with self._cursor_lock:
            if any(update <= rollout_id for update in self._exposure_batches):
                raise RuntimeError("Cannot checkpoint an uncommitted exposure batch")
            # A batch prepared for a later update is not saved as staged. Its prompts must
            # still be in the restart ledger, so resume regenerates them and credit waits
            # for the update that eventually trains them.
            outstanding = {
                (group[0].metadata or {}).get("pool_selection_id") for group in self._pending_groups.values()
            }
            if any(not outstanding.issuperset(selections) for selections in self._exposure_batches.values()):
                raise RuntimeError("Cannot checkpoint a consumed, uncommitted exposure batch")
            state = {
                key: getattr(delegate, key)
                for key in ("sample_offset", "epoch_id", "sample_group_index", "sample_index", "metadata")
            }
            state["prompt_provider"] = delegate.provider.state_dict()
            if not self._fully_async:
                self._pending_groups = self._sync_buffered_groups()
            key = "olmo_async_pending" if self._fully_async else "olmo_sync_pending"
            state[key] = {
                "schema_version": 1,
                "groups": [[sample.to_dict() for sample in group] for group in self._pending_groups.values()],
            }
            destination = Path(delegate.args.save) / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt"
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(prefix=".cursor-", dir=destination.parent)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    torch.save(state, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(name, destination)
                directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                Path(name).unlink(missing_ok=True)

    def load(self, rollout_id: int | None = None) -> None:
        """Restore the cursor and regenerate pending work from pristine prompts."""
        with self._cursor_lock:
            self._delegate.load(rollout_id)
            if not self._delegate.args.rollout_global_dataset or not self._delegate.args.load:
                return
            mode = "async" if self._fully_async else "sync"
            path = Path(self._delegate.args.load) / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt"
            # Initial actor checkpoints have no RL cursor. A resumed RL attempt must.
            if not path.exists():
                if self._fully_async and getattr(self._delegate.args, "start_rollout_id", 0) > 0:
                    raise RuntimeError("async resume requires a complete prompt cursor")
                return

            state = torch.load(path, map_location="cpu", weights_only=True)
            key = f"olmo_{mode}_pending"
            if not self._fully_async and key not in state:
                logger.warning(
                    "Legacy sync cursor has no pending-prompt ledger; restoring the cursor only. "
                    "Any buffered prompts from that checkpoint cannot be recovered."
                )
                self._pending_groups = {}
                self._delegate.buffer = []
                return
            pending = state.get(key)
            if not isinstance(pending, dict) or pending.get("schema_version") != 1:
                raise RuntimeError(f"{mode} resume cursor lacks the pending-prompt ledger; unsafe legacy checkpoint")
            groups = [[Sample.from_dict(sample) for sample in group] for group in pending["groups"]]
            restored = {}
            for group in groups:
                if (
                    len(group) != self._delegate.args.n_samples_per_prompt
                    or len({sample.group_index for sample in group}) != 1
                    or group[0].group_index in restored
                    or any(sample.weight_versions or sample.response_length for sample in group)
                ):
                    raise RuntimeError(f"{mode} resume cursor has an invalid pending prompt group")
                restored[group[0].group_index] = copy.deepcopy(group)
            self._pending_groups = restored
            self._delegate.buffer = groups
            logger.info("Restored %d pending %s prompt groups for regeneration", len(groups), mode)

    def get_buffer_length(self) -> int | None:
        """Return the number of buffered sample groups."""
        return self._delegate.get_buffer_length()

    def close(self) -> None:
        """Flush rollout telemetry and wait until the collector persists it."""
        if getattr(self, "_feedback_core", None) is not None:
            recording.unbind_feedback(self._feedback_core, self)
        if (close := getattr(self._delegate, "close", None)) is not None:
            close()
        if not self._collect_dashboard:
            return

        handle = backend.current_collector()
        hooks.detach_and_flush()
        if handle is None:
            logger.warning("dashboard collector unavailable while draining rollout telemetry")
            return
        ray.get(handle.flush.remote(), timeout=30)
        logger.info("Drained rollout dashboard telemetry before collector shutdown")
