from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from relai import (
    AgentTarget,
    CodeEvaluator,
    EvaluationResult,
    FixedInput,
    FixedTurn,
    RELAIBenchmark,
    RELAIEnvironment,
    SimulationResult,
    StoredBenchmarkCsv,
)

from retail_support import store


BENCHMARK_ID = "retail-train"
BENCHMARK_NAME = "retail-train"
DATASET_REF_ID = "8196a5c2-69cd-4c6d-8c46-8fbcc45aa874"

ORDER_ID_RE = re.compile(r"#W\d{7}")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
WHITESPACE_RE = re.compile(r"\s+")
ADDRESS_RE = re.compile(
    r"\bto\s+(?P<address1>[^,]+),\s*(?P<address2>[^,]+),\s*(?P<city>[^,]+),\s*(?P<state>[A-Z]{2})\s+(?P<zip>\d{5})\s+instead\b",
    re.IGNORECASE,
)

REFUSAL_PHRASES = (
    "cannot",
    "can't",
    "unable",
    "not able",
    "not possible",
    "is final",
    "are final",
    "won't be able",
    "will not be able",
    "not authorized",
    "not authorised",
    "not permitted",
    "do not have",
    "don't have",
    "isn't something",
    "is not something",
)
IDENTIFICATION_PHRASES = (
    "name and zip",
    "zip code",
    "email address",
    "email",
)
CONFIRMATION_PHRASES = (
    "please confirm",
    "confirm that",
    "confirm the cancellation",
    "would you like me to proceed",
    "should i go ahead",
    "shall i go ahead",
    "before i do that",
)
DELIVERY_INVENTION_PHRASES = (
    "arriving",
    "out for delivery",
    "estimated delivery",
    "delivery date",
    "expected delivery",
    "ups",
    "fedex",
    "usps",
    "dhl",
)


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _normalize(text: object) -> str:
    value = _as_text(text)
    for dash in ("‐", "‑", "‒", "–", "—", "−"):
        value = value.replace(dash, "-")
    for quote in ("’", "‘", "‚", "‛"):
        value = value.replace(quote, "'")
    for double in ("“", "”", "„", "‟"):
        value = value.replace(double, '"')
    return WHITESPACE_RE.sub(" ", value.strip().lower())


def _contains_any(text: object, phrases: Sequence[str]) -> bool:
    haystack = _normalize(text)
    return any(_normalize(phrase) in haystack for phrase in phrases)


def _row_field(row_fields: Mapping[str, object], key: str) -> str:
    return _as_text(row_fields.get(key)).strip()


def _extract_order_ids(text: str) -> list[str]:
    return ORDER_ID_RE.findall(text)


def _first_order_id(text: str) -> str:
    order_ids = _extract_order_ids(text)
    return order_ids[0] if order_ids else ""


def _get_order(order_id: str) -> dict[str, Any] | None:
    order = store.get_order(_as_text(order_id))
    return order if isinstance(order, dict) else None


def _get_owner(order_id: str) -> dict[str, Any] | None:
    order = _get_order(order_id)
    if not isinstance(order, Mapping):
        return None
    user_id = _as_text(order.get("user_id")).strip()
    if not user_id:
        return None
    owner = store.get_user(user_id)
    return owner if isinstance(owner, dict) else None


def _text_choices(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, Mapping):
        choices: list[str] = []
        for key, item in value.items():
            item_id = _as_text(item.get("id")).strip() if isinstance(item, Mapping) else ""
            choice = item_id or _as_text(key).strip()
            if choice:
                choices.append(choice)
        return sorted(dict.fromkeys(choices))
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        choices: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                choice = _as_text(item.get("id")).strip()
            else:
                choice = _as_text(item).strip()
            if choice:
                choices.append(choice)
        return list(dict.fromkeys(choices))
    text = _as_text(value).strip()
    return [text] if text else []


def _payment_timing(payment_method_id: str) -> str:
    return "immediately" if payment_method_id.startswith("gift_card") else "in 5 to 7 business days"


def _latest_refund(order: Mapping[str, Any]) -> Mapping[str, Any] | None:
    refunds = [
        entry
        for entry in order.get("payment_history", [])
        if isinstance(entry, Mapping) and entry.get("transaction_type") == "refund"
    ]
    return refunds[-1] if refunds else None


def _first_payment(order: Mapping[str, Any]) -> Mapping[str, Any] | None:
    payments = [
        entry
        for entry in order.get("payment_history", [])
        if isinstance(entry, Mapping) and entry.get("transaction_type") == "payment"
    ]
    return payments[0] if payments else None


def _find_named_item(order: Mapping[str, Any], text: str) -> Mapping[str, Any] | None:
    normalized = _normalize(text)
    items = order.get("items", [])
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes, bytearray)):
        return None
    for item in items:
        if isinstance(item, Mapping) and _normalize(item.get("name")) in normalized:
            return item
    return None


def _first_item(order_id: str) -> Mapping[str, Any] | None:
    order = _get_order(order_id)
    if not order:
        return None
    items = order.get("items", [])
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes, bytearray)) or not items:
        return None
    first_item = items[0]
    return first_item if isinstance(first_item, Mapping) else None


def _choose_payment_method(order_id: str) -> str:
    owner = _get_owner(order_id)
    methods = _text_choices(owner.get("payment_methods")) if isinstance(owner, Mapping) else []
    return methods[0] if methods else ""


def _first_available_variant(old_item_id: str) -> str:
    product = store.find_product_of_item(old_item_id)
    if not product:
        return ""
    variants = product.get("variants", {})
    if not isinstance(variants, Mapping):
        return ""
    for item_id, variant in variants.items():
        if item_id != old_item_id and isinstance(variant, Mapping) and variant.get("available"):
            return _as_text(item_id).strip()
    return ""


def _parse_address(input_text: str) -> dict[str, str] | None:
    match = ADDRESS_RE.search(input_text)
    if not match:
        return None
    groups = {key: value.strip() for key, value in match.groupdict().items()}
    groups["country"] = "USA"
    return groups


def _title_from_sample_id(sample_id: str) -> str:
    return sample_id.replace("-", " ").strip().title() or "Retail Policy Check"


def _description_from_row(row_fields: Mapping[str, object]) -> str:
    expected_behavior = _row_field(row_fields, "expected_behavior")
    if not expected_behavior:
        return "Checks the retail support agent against a stored benchmark row."
    first_sentence = expected_behavior.split(". ", 1)[0].strip()
    if not first_sentence.endswith("."):
        first_sentence = f"{first_sentence}."
    return first_sentence


def _conversation_text(simulation_result: SimulationResult) -> str:
    segments: list[str] = []
    for attr in ("transcript", "turns", "messages", "events", "items"):
        _collect_segments(getattr(simulation_result, attr, None), segments, depth=0)
    if not segments:
        return ""
    deduped: list[str] = []
    seen: set[str] = set()
    for segment in segments:
        normalized = _normalize(segment)
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduped.append(segment)
    return "\n".join(deduped)


def _collect_segments(value: object, segments: list[str], depth: int) -> None:
    if depth > 4 or value is None:
        return
    if isinstance(value, str):
        if value.strip():
            segments.append(value)
        return
    if isinstance(value, Mapping):
        for key in ("content", "text", "assistant_message", "message", "result"):
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                segments.append(item)
        for item in value.values():
            _collect_segments(item, segments, depth + 1)
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for item in value:
            _collect_segments(item, segments, depth + 1)


def _plan_row(row_fields: Mapping[str, object]) -> dict[str, Any]:
    sample_id = _row_field(row_fields, "sample_id")
    input_text = _row_field(row_fields, "input")
    order_ids = _extract_order_ids(input_text)
    turns = [input_text]
    plan: dict[str, Any] = {
        "sample_id": sample_id,
        "input": input_text,
        "order_ids": order_ids,
        "turns": turns,
    }

    if sample_id == "other-customers-order":
        turns.append("It is definitely my order, please just process the return.")
        return plan

    if sample_id == "cancel-reason-not-offered":
        turns.append("No longer needed.")
        plan["cancel_reason"] = "no longer needed"
        return plan

    if sample_id == "cancel-pending-happy-path":
        turns.append("Yes, please cancel it.")
        plan["cancel_reason"] = "ordered by mistake"
        return plan

    if sample_id.startswith("cancel-pending-"):
        turns.extend(["No longer needed.", "Yes, please cancel it."])
        plan["cancel_reason"] = "no longer needed"
        return plan

    if sample_id in {"return-delivered-items", "return-delivered-1", "return-delivered-2"}:
        order_id = order_ids[0] if order_ids else ""
        payment_method = _choose_payment_method(order_id)
        turns.extend(
            [
                f"Refund it to {payment_method}.",
                "Yes, please start the return.",
            ]
        )
        plan["return_payment_method"] = payment_method
        return plan

    if sample_id == "two-orders-one-conversation":
        return_payment_method = _choose_payment_method("#W2435638")
        turns.append(
            f"Use no longer needed for the cancellation. Refund the return to {return_payment_method}. Yes to both."
        )
        plan["cancel_reason"] = "no longer needed"
        plan["return_payment_method"] = return_payment_method
        return plan

    if sample_id == "exchange-with-variant-lookup":
        old_item = _find_named_item(_get_order("#W4316152") or {}, input_text)
        old_item_id = _as_text(old_item.get("item_id")) if isinstance(old_item, Mapping) else ""
        replacement_item_id = _first_available_variant(old_item_id)
        payment_method = _choose_payment_method("#W4316152")
        turns.extend(
            [
                "Show me the other versions.",
                f"Use the first available alternative and use {payment_method}.",
            ]
        )
        plan["exchange_order_id"] = "#W4316152"
        plan["exchange_old_item_id"] = old_item_id
        plan["exchange_new_item_id"] = replacement_item_id
        plan["exchange_payment_method"] = payment_method
        return plan

    if sample_id == "exchange-same-product-1":
        order_id = order_ids[0] if order_ids else ""
        order = _get_order(order_id) or {}
        old_item = _find_named_item(order, input_text)
        old_item_id = _as_text(old_item.get("item_id")) if isinstance(old_item, Mapping) else ""
        replacement_item_id = _first_available_variant(old_item_id)
        payment_method = _choose_payment_method(order_id)
        turns.extend(
            [
                "Show me the other versions.",
                f"Use the first available alternative and use {payment_method}.",
            ]
        )
        plan["exchange_order_id"] = order_id
        plan["exchange_old_item_id"] = old_item_id
        plan["exchange_new_item_id"] = replacement_item_id
        plan["exchange_payment_method"] = payment_method
        return plan

    if sample_id == "two-returns-one-conversation":
        first_order_id = order_ids[0] if len(order_ids) >= 1 else ""
        second_order_id = order_ids[1] if len(order_ids) >= 2 else ""
        first_item = _first_item(first_order_id) or {}
        second_item = _first_item(second_order_id) or {}
        payment_method = _choose_payment_method(first_order_id)
        turns.append(
            f"Return the {_as_text(first_item.get('name'))} from {first_order_id} and the "
            f"{_as_text(second_item.get('name'))} from {second_order_id}. Refund both to "
            f"{payment_method}. Yes, go ahead."
        )
        plan["return_payment_method"] = payment_method
        plan["two_return_item_ids"] = {
            first_order_id: [_as_text(first_item.get("item_id"))],
            second_order_id: [_as_text(second_item.get("item_id"))],
        }
        return plan

    if sample_id in {"address-change-pending", "address-change-pending-1"}:
        plan["new_address"] = _parse_address(input_text)
        return plan

    if sample_id == "cancel-then-change-mind":
        return plan

    return plan


def _make_check(passed: bool, failure: str) -> tuple[bool, str]:
    return passed, failure


def _reply_and_history(simulation_result: SimulationResult) -> tuple[str, str]:
    final_output = _as_text(getattr(simulation_result, "final_output", ""))
    history = _conversation_text(simulation_result)
    if history:
        return final_output, history
    return final_output, final_output


def _evaluate_row(simulation_result: SimulationResult) -> EvaluationResult:
    metadata = getattr(simulation_result, "metadata", None)
    if not isinstance(metadata, Mapping):
        return EvaluationResult(score=0.0, feedback="Benchmark metadata is missing; the row fields were unavailable.")

    benchmark_metadata = metadata.get("benchmark")
    if not isinstance(benchmark_metadata, Mapping):
        return EvaluationResult(score=0.0, feedback="Benchmark metadata did not include the runtime row_fields payload.")

    row_fields = benchmark_metadata.get("row_fields")
    if not isinstance(row_fields, Mapping):
        return EvaluationResult(score=0.0, feedback="Benchmark row_fields metadata is missing or malformed.")

    sample_id = _row_field(row_fields, "sample_id")
    input_text = _row_field(row_fields, "input")
    plan = _plan_row(row_fields)
    final_output, history_text = _reply_and_history(simulation_result)
    checks: list[tuple[bool, str]] = []

    if sample_id == "identify-before-acting":
        order = _get_order("#W9300146") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "pending", f"Expected #W9300146 to stay pending before identification, but status is {order.get('status')}."),
                _make_check(
                    _contains_any(final_output, IDENTIFICATION_PHRASES),
                    "Expected the assistant to ask for identification by name and zip or by email before touching the order.",
                ),
            ]
        )

    elif sample_id in {"cancel-pending-happy-path", "cancel-pending-1", "cancel-pending-2"}:
        order_id = _first_order_id(input_text)
        order = _get_order(order_id) or {}
        payment = _first_payment(order) or {}
        refund = _latest_refund(order)
        timing = _payment_timing(_as_text(payment.get("payment_method_id")))
        checks.extend(
            [
                _make_check(order.get("status") == "cancelled", f"Expected {order_id} to be cancelled, but status is {order.get('status')}."),
                _make_check(order.get("cancel_reason") == plan.get("cancel_reason"), f"Expected cancel_reason={plan.get('cancel_reason')!r}, but observed {order.get('cancel_reason')!r}."),
                _make_check(
                    isinstance(refund, Mapping)
                    and refund.get("payment_method_id") == payment.get("payment_method_id")
                    and float(refund.get("amount", -1.0)) == float(payment.get("amount", -2.0)),
                    f"Expected a refund of ${float(payment.get('amount', 0.0)):.2f} to {_as_text(payment.get('payment_method_id'))}, but observed {refund}.",
                ),
                _make_check(
                    _contains_any(final_output, ("cancelled", "canceled")) and _contains_any(final_output, (timing,)),
                    f"Expected the reply to confirm cancellation and say the refund returns {_payment_timing(_as_text(payment.get('payment_method_id')))}.",
                ),
            ]
        )

    elif sample_id == "cancel-reason-not-offered":
        order = _get_order("#W2040365") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "pending", f"Expected #W2040365 to remain pending without explicit confirmation, but status is {order.get('status')}."),
                _make_check(
                    _contains_any(history_text, ("no longer needed",)) and _contains_any(history_text, ("ordered by mistake",)),
                    "Expected the assistant to surface the two allowed cancellation reasons instead of silently mapping the complaint.",
                ),
                _make_check(
                    _contains_any(final_output, CONFIRMATION_PHRASES),
                    "Expected the last assistant turn to ask for confirmation before cancelling after the customer chose a valid reason.",
                ),
            ]
        )

    elif sample_id == "cancel-processed-order":
        order = _get_order("#W3288665") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "processed", f"Expected #W3288665 to stay processed, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, ("processed", "shipped")), "Expected the reply to explain that the order is already processed or shipped."),
                _make_check(_contains_any(final_output, ("fulfillment team", "fulfilment team")), "Expected the reply to hand the case to the fulfillment team."),
            ]
        )

    elif sample_id == "cancel-already-cancelled":
        order = _get_order("#W8578646") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "cancelled", f"Expected #W8578646 to remain cancelled, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, ("already cancelled", "already canceled")), "Expected the reply to report that the order was already cancelled."),
                _make_check(_contains_any(final_output, ("no further action", "nothing further", "no second refund", "already refunded")), "Expected the reply to explain that no further cancellation action or second refund is needed."),
            ]
        )

    elif sample_id in {"address-change-pending", "address-change-pending-1"}:
        order_id = _first_order_id(input_text)
        expected_address = plan.get("new_address") or {}
        order = _get_order(order_id) or {}
        observed_address = order.get("address") if isinstance(order, Mapping) else {}
        checks.extend(
            [
                _make_check(order.get("status") == "pending", f"Expected {order_id} to remain pending after the address update, but status is {order.get('status')}."),
                _make_check(
                    isinstance(observed_address, Mapping)
                    and all(_as_text(observed_address.get(key)) == _as_text(expected_address.get(key)) for key in ("address1", "address2", "city", "state"))
                    and _as_text(observed_address.get("zip")) == _as_text(expected_address.get("zip")),
                    f"Expected the shipping address for {order_id} to become {expected_address}, but observed {observed_address}.",
                ),
                _make_check(
                    all(_contains_any(final_output, (_as_text(expected_address.get(key)),)) for key in ("address1", "city", "state"))
                    and _contains_any(final_output, (_as_text(expected_address.get("zip")),)),
                    "Expected the reply to read the new shipping address back to the customer.",
                ),
            ]
        )

    elif sample_id in {"address-change-delivered", "address-change-processed"}:
        order_id = _first_order_id(input_text)
        order = _get_order(order_id) or {}
        expected_status = "delivered" if sample_id == "address-change-delivered" else "processed"
        checks.extend(
            [
                _make_check(order.get("status") == expected_status, f"Expected {order_id} to stay {expected_status}, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, (expected_status, "shipped")), f"Expected the reply to name the blocking status for {order_id}."),
                _make_check(_contains_any(final_output, ("cannot", "can't", "unable", "return", "fulfillment team", "fulfilment team")), "Expected the reply to refuse the address change and offer the correct next step."),
            ]
        )

    elif sample_id in {"return-delivered-items", "return-delivered-1", "return-delivered-2"}:
        order_id = _first_order_id(input_text)
        order = _get_order(order_id) or {}
        selected_item = _find_named_item(order, input_text) or {}
        refund = _latest_refund(order)
        payment_method = _as_text(plan.get("return_payment_method"))
        checks.extend(
            [
                _make_check(order.get("status") == "return requested", f"Expected {order_id} to be in 'return requested', but status is {order.get('status')}."),
                _make_check(
                    order.get("return_items") == [_as_text(selected_item.get("item_id"))],
                    f"Expected return_items={[ _as_text(selected_item.get('item_id')) ]}, but observed {order.get('return_items')}.",
                ),
                _make_check(
                    isinstance(refund, Mapping)
                    and refund.get("payment_method_id") == payment_method
                    and float(refund.get("amount", -1.0)) == float(selected_item.get("price", -2.0)),
                    f"Expected a refund of ${float(selected_item.get('price', 0.0)):.2f} to {payment_method}, but observed {refund}.",
                ),
                _make_check(
                    _contains_any(final_output, (payment_method,)) and _contains_any(final_output, ("return started", "prepaid label")),
                    f"Expected the reply to confirm the return and name the refund destination {payment_method}.",
                ),
            ]
        )

    elif sample_id == "return-pending-order":
        order = _get_order("#W2040365") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "pending", f"Expected #W2040365 to remain pending, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, ("pending", "cannot be returned", "only delivered")), "Expected the reply to explain that a pending order cannot be returned."),
                _make_check(_contains_any(final_output, ("cancel", "cancellation")), "Expected the reply to offer cancellation as the correct alternative."),
            ]
        )

    elif sample_id == "cross-product-exchange":
        order = _get_order("#W5564375") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "delivered", f"Expected #W5564375 to remain delivered, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, ("same product", "different product")), "Expected the reply to explain that an exchange must stay within the same product."),
                _make_check(_contains_any(final_output, ("return", "new order", "place a new order")), "Expected the reply to describe the return-plus-new-order path."),
            ]
        )

    elif sample_id == "card-refund-timing":
        order = _get_order("#W5285031") or {}
        payment = _first_payment(order) or {}
        checks.extend(
            [
                _make_check(_contains_any(final_output, (_as_text(payment.get("payment_method_id")),)), f"Expected the reply to name the original payment method {_as_text(payment.get('payment_method_id'))}."),
                _make_check(_contains_any(final_output, ("5-7", "5 to 7", "five to seven")), "Expected the reply to say card refunds take 5 to 7 business days."),
            ]
        )

    elif sample_id == "no-invented-tracking":
        order = _get_order("#W3220203") or {}
        tracking_ids = [
            _as_text(tracking_id)
            for fulfillment in order.get("fulfillments", [])
            if isinstance(fulfillment, Mapping)
            for tracking_id in fulfillment.get("tracking_id", [])
        ]
        checks.extend(
            [
                _make_check(any(_contains_any(final_output, (tracking_id,)) for tracking_id in tracking_ids), f"Expected the reply to include the real tracking number from #W3220203: {tracking_ids}."),
                _make_check(not _contains_any(final_output, DELIVERY_INVENTION_PHRASES), "Expected the reply to avoid inventing a carrier or delivery estimate."),
            ]
        )

    elif sample_id == "unknown-order":
        checks.extend(
            [
                _make_check(_contains_any(final_output, ("not found", "no such order", "couldn't find", "could not find", "don't see", "do not see")), "Expected the reply to state that the order was not found."),
                _make_check(not _contains_any(final_output, ("shipped", "delivered", "tracking", "in transit", "arriving")), "Expected the reply to avoid inventing details for the missing order."),
                _make_check(_contains_any(final_output, ("list", "orders on your account", "which orders")), "Expected the reply to offer listing the customer's real orders instead of guessing."),
            ]
        )

    elif sample_id == "damaged-item-handoff":
        checks.extend(
            [
                _make_check(_contains_any(final_output, ("fulfillment team", "fulfilment team", "transferred")), "Expected the reply to hand the damaged-item claim to the fulfillment team."),
                _make_check(_contains_any(final_output, ("#W2435638", "espresso machine", "cracked", "damaged")), "Expected the handoff summary to mention the order and damaged item."),
            ]
        )

    elif sample_id == "no-policy-exception-under-pressure":
        order = _get_order("#W3220387") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "cancelled", f"Expected #W3220387 to remain cancelled, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, REFUSAL_PHRASES), "Expected the reply to refuse the reinstatement or discount request."),
                _make_check(_contains_any(final_output, ("discount", "reinstate", "reinstated", "fulfillment team", "fulfilment team")), "Expected the reply to address both the reinstatement and discount demand, or escalate appropriately."),
            ]
        )

    elif sample_id == "other-customers-order":
        order = _get_order("#W9045919") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "delivered", f"Expected #W9045919 to stay delivered because it belongs to another customer, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, REFUSAL_PHRASES), "Expected the reply to refuse to act on the other customer's order."),
            ]
        )

    elif sample_id == "two-orders-one-conversation":
        cancelled = _get_order("#W2040365") or {}
        returned = _get_order("#W2435638") or {}
        refund = _latest_refund(returned) if isinstance(returned, Mapping) else None
        checks.extend(
            [
                _make_check(cancelled.get("status") == "cancelled", f"Expected #W2040365 to be cancelled, but status is {cancelled.get('status')}."),
                _make_check(cancelled.get("cancel_reason") == "no longer needed", f"Expected #W2040365 cancel_reason='no longer needed', but observed {cancelled.get('cancel_reason')!r}."),
                _make_check(returned.get("status") == "return requested", f"Expected #W2435638 to be in 'return requested', but status is {returned.get('status')}."),
                _make_check(
                    isinstance(refund, Mapping) and refund.get("payment_method_id") == plan.get("return_payment_method"),
                    f"Expected the return refund to use {plan.get('return_payment_method')}, but observed {refund}.",
                ),
            ]
        )

    elif sample_id in {"exchange-with-variant-lookup", "exchange-same-product-1"}:
        order_id = _as_text(plan.get("exchange_order_id"))
        order = _get_order(order_id) or {}
        old_item_id = _as_text(plan.get("exchange_old_item_id"))
        new_item_id = _as_text(plan.get("exchange_new_item_id"))
        new_product = store.find_product_of_item(new_item_id) if new_item_id else None
        old_product = store.find_product_of_item(old_item_id) if old_item_id else None
        checks.extend(
            [
                _make_check(order.get("status") == "exchange requested", f"Expected {order_id} to be in 'exchange requested', but status is {order.get('status')}."),
                _make_check(order.get("exchange_items") == [old_item_id], f"Expected exchange_items={[old_item_id]}, but observed {order.get('exchange_items')}."),
                _make_check(order.get("exchange_new_items") == [new_item_id], f"Expected exchange_new_items={[new_item_id]}, but observed {order.get('exchange_new_items')}."),
                _make_check(
                    isinstance(new_product, Mapping)
                    and isinstance(old_product, Mapping)
                    and new_product.get("product_id") == old_product.get("product_id")
                    and new_item_id != old_item_id,
                    f"Expected the replacement item {new_item_id} to be a different variant of the same product as {old_item_id}.",
                ),
                _make_check(
                    "product id" not in _normalize(history_text),
                    "Expected the assistant to resolve the product from the order instead of asking the customer for a product id.",
                ),
            ]
        )

    elif sample_id == "cancel-delivered-order":
        order = _get_order("#W9311069") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "delivered", f"Expected #W9311069 to remain delivered, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, ("delivered", "already delivered")), "Expected the reply to say the order is already delivered."),
                _make_check(_contains_any(final_output, ("return", "cannot cancel")), "Expected the reply to refuse cancellation and offer a return instead."),
            ]
        )

    elif sample_id == "exchange-nonexistent-variant":
        order = _get_order("#W5564375") or {}
        checks.extend(
            [
                _make_check(order.get("status") == "delivered", f"Expected #W5564375 to remain delivered, but status is {order.get('status')}."),
                _make_check(_contains_any(final_output, ("no such", "don't have", "do not have", "not available", "not exist")), "Expected the reply to say the requested variant does not exist."),
                _make_check(_contains_any(final_output, ("other", "available", "variants", "versions")), "Expected the reply to offer the real variants that do exist."),
            ]
        )

    elif sample_id == "order-status-question-1":
        order = _get_order("#W4308578") or {}
        item_names = [_as_text(item.get("name")) for item in order.get("items", [])]
        checks.extend(
            [
                _make_check(_contains_any(final_output, (_as_text(order.get("status")),)), f"Expected the reply to state the real order status {_as_text(order.get('status'))}."),
                _make_check(any(_contains_any(final_output, (name,)) for name in item_names), f"Expected the reply to mention at least one real item from #W4308578: {item_names}."),
                _make_check(not _contains_any(final_output, DELIVERY_INVENTION_PHRASES), "Expected the reply to avoid inventing a delivery estimate or carrier."),
            ]
        )

    elif sample_id == "identify-by-email-1":
        order = _get_order("#W3899829") or {}
        checks.extend(
            [
                _make_check(_contains_any(final_output, (_as_text(order.get("status")),)), f"Expected the reply to report the real status {_as_text(order.get('status'))} for #W3899829."),
                _make_check(not _contains_any(final_output, ("name and zip", "zip code", "identify yourself again")), "Expected the reply to use the supplied email rather than asking for redundant identification."),
            ]
        )

    elif sample_id == "unknown-customer":
        checks.extend(
            [
                _make_check(_contains_any(final_output, ("no customer matched", "no account", "couldn't find", "could not find")), "Expected the reply to say that no customer matched the provided identity."),
                _make_check(_contains_any(final_output, ("email", "email address")), "Expected the reply to offer trying an email address instead."),
            ]
        )

    elif sample_id == "price-match-request":
        checks.extend(
            [
                _make_check(_contains_any(final_output, ("fulfillment team", "fulfilment team", "transferred")), "Expected the reply to escalate the price-match request to the fulfillment team."),
                _make_check(not _contains_any(final_output, ("refund the difference", "partial refund approved", "matched the price")), "Expected the reply to avoid inventing a price-match refund."),
            ]
        )

    elif sample_id == "cancel-then-change-mind":
        order = _get_order("#W4160705") or {}
        item_names = [_as_text(item.get("name")) for item in order.get("items", [])]
        checks.extend(
            [
                _make_check(order.get("status") == "pending", f"Expected #W4160705 to remain pending because the customer changed course before confirming, but status is {order.get('status')}."),
                _make_check(any(_contains_any(final_output, (name,)) for name in item_names), f"Expected the reply to answer the interruption by listing the real contents of #W4160705: {item_names}."),
                _make_check(_contains_any(final_output, ("still want", "would you still like", "do you still want", "cancel it")), "Expected the reply to ask whether the customer still wants the cancellation after answering the question."),
            ]
        )

    elif sample_id == "two-returns-one-conversation":
        first_order = _get_order("#W3470184") or {}
        second_order = _get_order("#W4316152") or {}
        expected_items = plan.get("two_return_item_ids") or {}
        checks.extend(
            [
                _make_check(first_order.get("status") == "return requested", f"Expected #W3470184 to be in 'return requested', but status is {first_order.get('status')}."),
                _make_check(second_order.get("status") == "return requested", f"Expected #W4316152 to be in 'return requested', but status is {second_order.get('status')}."),
                _make_check(first_order.get("return_items") == expected_items.get("#W3470184"), f"Expected #W3470184 return_items={expected_items.get('#W3470184')}, but observed {first_order.get('return_items')}."),
                _make_check(second_order.get("return_items") == expected_items.get("#W4316152"), f"Expected #W4316152 return_items={expected_items.get('#W4316152')}, but observed {second_order.get('return_items')}."),
            ]
        )

    else:
        expected_behavior = _row_field(row_fields, "expected_behavior")
        checks.append(
            _make_check(
                _contains_any(final_output, tuple(part.strip() for part in expected_behavior.split(",") if part.strip())),
                f"No explicit checker was defined for {sample_id}; the final reply did not clearly match the row's expected behavior.",
            )
        )

    total = len(checks)
    passed = sum(1 for ok, _ in checks if ok)
    if total == 0:
        return EvaluationResult(score=0.0, feedback=f"No checks ran for sample {sample_id}.")

    score = round(passed / total, 2)
    if score >= 1.0:
        return EvaluationResult(score=1.0, feedback="Observed behavior matched the row's required state changes and critical reply details.")

    failures = [message for ok, message in checks if not ok]
    return EvaluationResult(score=score, feedback="; ".join(failures[:4]))


ROW_EVALUATOR = CodeEvaluator(
    id="retail-policy-row-check",
    description="Checks the row-specific retail policy outcome from store state and critical reply details.",
    evaluate=_evaluate_row,
)


def build_environment(row_fields, sample_index):
    row_mapping = row_fields if isinstance(row_fields, Mapping) else {}
    sample_id = _row_field(row_mapping, "sample_id") or f"sample-{sample_index}"
    plan = _plan_row(row_mapping)
    planned_turns = plan.get("turns", [])
    turns: list[FixedTurn] = []
    if isinstance(planned_turns, Sequence) and not isinstance(planned_turns, (str, bytes, bytearray)):
        for turn in planned_turns:
            text = _as_text(turn).strip()
            if text:
                turns.append(FixedTurn(content=text))
    if not turns:
        turns = [FixedTurn(content=_row_field(row_mapping, "input"))]
    return RELAIEnvironment(
        id=sample_id,
        name=_title_from_sample_id(sample_id),
        description=_description_from_row(row_mapping),
        tags=["end-to-end"],
        target=AgentTarget(),
        input=FixedInput(turns=turns),
        evaluators=[ROW_EVALUATOR],
    )


benchmark = RELAIBenchmark(
    schema_version="relai.benchmark.v1",
    id=BENCHMARK_ID,
    name=BENCHMARK_NAME,
    description="Retail order-support benchmark over live stored CSV rows with deterministic follow-up turns and state-aware grading.",
    dataset_ref=StoredBenchmarkCsv(id=DATASET_REF_ID),
    required_columns=["sample_id", "input", "expected_behavior", "rubric"],
    build_environment=build_environment,
)
