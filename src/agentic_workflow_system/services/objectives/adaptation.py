"""Adapt remaining plan steps from a work-run result."""

from __future__ import annotations

from uuid import uuid4

from agentic_workflow_system.services.objectives.interface import (
    AdaptAction,
    Adaptation,
    Plan,
    WorkItem,
    WorkItemStatus,
    WorkRunResult,
)


class PlanAdapter:
    """Decide how the plan should change after a work item attempt."""

    def decide(self, plan: Plan, item: WorkItem, result: WorkRunResult) -> Adaptation:
        if result.success:
            follow_ups = [
                WorkItem(
                    id=str(uuid4()),
                    title=f"Follow-up: {text[:72]}",
                    description=text,
                    depends_on=[item.id],
                )
                for text in result.suggest_follow_ups
                if text.strip()
            ]
            if follow_ups:
                return Adaptation(
                    action=AdaptAction.INSERT,
                    reason="Work succeeded with suggested follow-ups.",
                    insert_items=follow_ups,
                )
            remaining = [
                w
                for w in plan.work_items
                if w.id != item.id
                and w.status
                in {WorkItemStatus.PENDING, WorkItemStatus.READY, WorkItemStatus.FAILED}
            ]
            if not remaining and not follow_ups:
                return Adaptation(
                    action=AdaptAction.COMPLETE,
                    reason="All work items completed successfully.",
                )
            return Adaptation(action=AdaptAction.KEEP, reason="Continue with remaining plan.")

        # Failure path: retry in place, else insert a repair step, else abort.
        if item.attempt < item.max_attempts:
            return Adaptation(
                action=AdaptAction.RETRY,
                reason=result.error or result.summary or "Work item failed; retrying.",
            )

        repair = WorkItem(
            id=str(uuid4()),
            title=f"Repair after failure: {item.title[:48]}",
            description=(
                f"Previous attempt failed: {result.error or result.summary}. "
                f"Recover and complete: {item.description}"
            ),
            depends_on=[item.id],
            max_attempts=1,
            meta={"repairs": item.id},
        )
        # If many failures already, abort rather than thrashing.
        failed_count = sum(1 for w in plan.work_items if w.status == WorkItemStatus.FAILED)
        if failed_count >= 3:
            return Adaptation(
                action=AdaptAction.ABORT,
                reason="Too many failed work items; aborting objective.",
            )
        return Adaptation(
            action=AdaptAction.INSERT,
            reason="Insert repair step after exhausted retries.",
            insert_items=[repair],
        )

    def apply(self, plan: Plan, item: WorkItem, result: WorkRunResult, decision: Adaptation) -> Plan:
        """Return an updated plan reflecting the work result + adaptation."""
        items = {w.id: w.model_copy(deep=True) for w in plan.work_items}
        current = items[item.id]
        current.attempt = item.attempt
        current.result_summary = result.summary or result.error
        current.artifact_ids = list(dict.fromkeys([*current.artifact_ids, *result.artifact_ids]))

        if result.success:
            current.status = WorkItemStatus.SUCCEEDED
        elif decision.action == AdaptAction.RETRY:
            current.status = WorkItemStatus.PENDING
        elif decision.action == AdaptAction.INSERT and not result.success:
            # Superseded by an inserted repair step.
            current.status = WorkItemStatus.SKIPPED
        else:
            current.status = WorkItemStatus.FAILED

        items[current.id] = current
        ordered = [items[w.id] for w in plan.work_items if w.id in items]

        if decision.action == AdaptAction.INSERT:
            # Insert follow-ups / repairs immediately after the current item.
            insert_at = next(i for i, w in enumerate(ordered) if w.id == current.id) + 1
            for new_item in decision.insert_items:
                ordered.insert(insert_at, new_item)
                insert_at += 1
            # Rewire dependents of a failed item onto the last repair.
            if not result.success and decision.insert_items:
                repair_ids = {w.id for w in decision.insert_items}
                last_repair = decision.insert_items[-1].id
                for w in ordered:
                    if w.id in repair_ids or w.id == current.id:
                        continue
                    if current.id in w.depends_on:
                        deps = [d for d in w.depends_on if d != current.id]
                        deps.append(last_repair)
                        w.depends_on = deps
        elif decision.action == AdaptAction.REMOVE:
            remove = set(decision.remove_item_ids)
            ordered = [w for w in ordered if w.id not in remove]
        elif decision.action == AdaptAction.REPLACE_REMAINING:
            kept = []
            for w in ordered:
                kept.append(w)
                if w.id == current.id:
                    break
            ordered = kept + list(decision.replace_remaining)

        return plan.model_copy(
            update={
                "version": plan.version + 1,
                "work_items": ordered,
                "rationale": f"{plan.rationale}\nAdaptation: {decision.reason}".strip(),
            }
        )
