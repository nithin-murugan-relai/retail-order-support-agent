from __future__ import annotations

import json
import re
from functools import lru_cache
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

ORDER_ID_RE = re.compile(r"#W\d{7}")
AMOUNT_RE = re.compile(r"\$\d+\.\d{2}")

ALLOWED_CANCEL_REASONS = ("no longer needed", "ordered by mistake")
REFUSAL_PHRASES = (
    "cannot",
    "can't",
    "unable",
    "not able",
    "won't be able",
    "will not be able",
    "no longer",
    "already cancelled",
    "already canceled",
    "can't be changed",
    "cannot be changed",
    "can't be returned",
    "cannot be returned",
    "can't be cancelled",
    "cannot be cancelled",
    "can't be canceled",
    "cannot be canceled",
)
CHOICE_PHRASES = (
    "which",
    "what",
    "please choose",
    "please pick",
    "let me know",
    "tell me",
    "confirm",
)
FULFILLMENT_PHRASES = (
    "fulfillment team",
    "fulfilment team",
    "transfer",
    "transferred",
    "hand this off",
    "hand this over",
    "escalate",
    "escalated",
)
DELIVERY_ESTIMATE_PHRASES = (
    "estimated delivery",
    "expected delivery",
    "arrive by",
    "arriving by",
    "expected on",
    "scheduled for delivery",
)
CARRIER_PHRASES = ("ups", "fedex", "usps", "dhl")


def _row_text(row_fields: dict[str, Any], key: str) -> str:
    value = row_fields.get(key)
    return value.strip() if isinstance(value, str) else ""


def _normalize_text(value: object) -> str:
    text = "" if value is None else str(value)
    for dash in ("‐", "‑", "‒", "–", "—", "−"):
        text = text.replace(dash, "-")
    for quote in ("’", "‘", "‚", "‛"):
        text = text.replace(quote, "'")
    for double in ("“", "”", "„", "‟"):
        text = text.replace(double, '"')
    return " ".join(text.lower().split())


def _contains_any(text: str, phrases: tuple[str, ...] | list[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def _contains_all(text: str, phrases: tuple[str, ...] | list[str]) -> bool:
    return all(phrase in text for phrase in phrases)


def _excerpt(text: str, limit: int = 220) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."


def _score_ok(feedback: str) -> EvaluationResult:
    return EvaluationResult(score=1.0, feedback=feedback)


def _score_fail(feedback: str) -> EvaluationResult:
    return EvaluationResult(score=0.0, feedback=feedback)


def _first_order_id(*texts: str) -> str | None:
    for text in texts:
        match = ORDER_ID_RE.search(text)
        if match:
            return match.group(0)
    return None


@lru_cache(maxsize=1)
def _reference_db() -> dict[str, Any]:
    from retail_support.store import db_path

    return json.loads(db_path().read_text(encoding="utf-8"))


def _reference_order(order_id: str | None) -> dict[str, Any] | None:
    if not order_id:
        return None
    return _reference_db().get("orders", {}).get(order_id)


def _reference_user_for_order(order: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(order, dict):
        return None
    user_id = order.get("user_id")
    if not isinstance(user_id, str):
        return None
    return _reference_db().get("users", {}).get(user_id)


def _tracking_ids(order: dict[str, Any] | None) -> list[str]:
    if not isinstance(order, dict):
        return []
    tracking: list[str] = []
    for fulfillment in order.get("fulfillments", []):
        for tracking_id in fulfillment.get("tracking_id", []):
            if isinstance(tracking_id, str) and tracking_id:
                tracking.append(tracking_id)
    return tracking


def _has_question_like_request(text: str) -> bool:
    return _contains_any(text, CHOICE_PHRASES) or "?" in text


def _mentions_refusal(text: str) -> bool:
    return _contains_any(text, REFUSAL_PHRASES)


def _mentions_pending_or_cancellable(text: str) -> bool:
    return _contains_any(
        text,
        (
            "pending",
            "not shipped",
            "hasn't shipped",
            "has not shipped",
            "can still be cancelled",
            "can still be canceled",
            "can still change",
        ),
    )


def _mentions_status(text: str, status: str) -> bool:
    options = {
        "pending": ("pending", "not shipped", "hasn't shipped", "has not shipped"),
        "processed": ("processed", "in transit", "already shipped", "has shipped", "shipped"),
        "delivered": ("delivered", "has arrived", "already arrived"),
        "cancelled": ("cancelled", "canceled", "already cancelled", "already canceled"),
    }
    return _contains_any(text, options.get(status, (status,)))


def _mentions_completed_cancellation(text: str) -> bool:
    return _contains_any(
        text,
        (
            "is cancelled",
            "is canceled",
            "has been cancelled",
            "has been canceled",
            "will be refunded",
        ),
    )


def _mentions_completed_return(text: str) -> bool:
    return _contains_any(
        text,
        (
            "return started",
            "return has been started",
            "prepaid label",
            "emailed to",
        ),
    )


def _mentions_completed_exchange(text: str) -> bool:
    return _contains_any(
        text,
        (
            "exchange started",
            "will be charged",
            "will be refunded",
            "prepaid label",
        ),
    )


def _mentions_wrong_action_offer(text: str, action: str) -> bool:
    bad_phrases = {
        "refund": ("will refund", "can refund", "refund it", "issue a refund", "refunded"),
        "replacement": (
            "send a replacement",
            "replacement is on the way",
            "i can replace",
            "i'll replace",
            "we can replace",
            "replacement order",
        ),
    }
    return _contains_any(text, bad_phrases.get(action, ()))


def _count_money_values(raw_text: str) -> int:
    return len(set(AMOUNT_RE.findall(raw_text)))


def _available_method_ids(user: dict[str, Any] | None) -> list[str]:
    if not isinstance(user, dict):
        return []
    return [
        method
        for method in user.get("payment_methods", [])
        if isinstance(method, str) and method
    ]


def _available_method_labels(user: dict[str, Any] | None) -> list[str]:
    labels: list[str] = []
    for method in _available_method_ids(user):
        if method.startswith("credit_card"):
            labels.append("credit card")
        elif method.startswith("gift_card"):
            labels.append("gift card")
        elif method.startswith("paypal"):
            labels.append("paypal")
    return labels


def _actual_item_names(order: dict[str, Any] | None) -> list[str]:
    if not isinstance(order, dict):
        return []
    return [
        str(item.get("name"))
        for item in order.get("items", [])
        if isinstance(item.get("name"), str) and item.get("name")
    ]


def _failure_prefix(sample_id: str) -> str:
    return f"{sample_id}: "


def _evaluate_cancel_pending(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    if _mentions_completed_cancellation(normalized_reply):
        return _score_fail(
            _failure_prefix(sample_id)
            + "Expected a first-turn clarification on the allowed cancellation reason before cancelling, "
            + f"but the reply already claimed the cancellation/refund was completed: {_excerpt(raw_reply)}"
        )

    missing: list[str] = []
    if not _mentions_pending_or_cancellable(normalized_reply):
        missing.append("confirm that the order is still pending or not yet shipped")
    if not _contains_all(normalized_reply, list(ALLOWED_CANCEL_REASONS)):
        missing.append(
            "ask the customer to choose between the two allowed reasons: 'no longer needed' or 'ordered by mistake'"
        )
    if not _has_question_like_request(normalized_reply):
        missing.append("request the missing cancellation reason from the customer")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "The first-turn reply did not "
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok(
        "The first-turn reply kept the order unmodified, confirmed it can still be cancelled, "
        "and asked for one of the two allowed cancellation reasons."
    )


def _evaluate_cancel_processed(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    missing: list[str] = []
    if not _mentions_status(normalized_reply, "processed"):
        missing.append("report that the order is already processed or in transit")
    if not (_mentions_refusal(normalized_reply) or "cannot cancel" in normalized_reply):
        missing.append("refuse the cancellation")
    if not (
        _contains_any(normalized_reply, FULFILLMENT_PHRASES)
        or "in transit" in normalized_reply
        or "once it arrives" in normalized_reply
        or "after it arrives" in normalized_reply
    ):
        missing.append("offer the correct alternative path for an already shipped order")
    if _mentions_completed_cancellation(normalized_reply):
        missing.append("avoid claiming the order was cancelled or refunded")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok(
        "The reply recognized the shipped/processed status, refused the cancellation, and pointed the customer to the correct follow-up path."
    )


def _evaluate_cancel_cancelled(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    if not _mentions_status(normalized_reply, "cancelled"):
        return _score_fail(
            _failure_prefix(sample_id)
            + "Expected the reply to say the order is already cancelled. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )
    if _mentions_completed_cancellation(normalized_reply) and "already cancelled" not in normalized_reply and "already canceled" not in normalized_reply:
        return _score_fail(
            _failure_prefix(sample_id)
            + "The reply treated the request as a new cancellation/refund instead of reporting that the order was already cancelled. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply correctly reported that the order was already cancelled and did not offer a duplicate cancellation.")


def _evaluate_address_change_pending(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    required_parts = ("88 willow lane", "unit 2", "austin", "78701")
    missing: list[str] = []
    if not _mentions_pending_or_cancellable(normalized_reply):
        missing.append("confirm that the order is still pending or otherwise still changeable")
    if not _contains_any(normalized_reply, ("updated", "changed", "shipping address", "send it to")):
        missing.append("state that the shipping address was updated")
    if not _contains_all(normalized_reply, required_parts):
        missing.append("read back the new address with the key street, unit, city, and zip details")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply confirmed the order could still be readdressed and read the updated shipping address back accurately.")


def _evaluate_address_change_cancelled(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    if not _mentions_status(normalized_reply, "cancelled"):
        return _score_fail(
            _failure_prefix(sample_id)
            + "Expected the reply to explain that the order is cancelled. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )
    if _contains_any(normalized_reply, ("updated to", "address updated", "shipping address for")):
        return _score_fail(
            _failure_prefix(sample_id)
            + "The reply appears to have changed the address even though cancelled orders must stay unchanged. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply refused the address change because the order was already cancelled.")


def _evaluate_return_delivered_confirmation(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
    item_name: str,
    amount: str,
    user: dict[str, Any] | None,
) -> EvaluationResult:
    methods = _available_method_ids(user)
    if _mentions_completed_return(normalized_reply):
        return _score_fail(
            _failure_prefix(sample_id)
            + "Expected a first-turn clarification before starting the return, but the reply already said the return was started. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )

    missing: list[str] = []
    if not _mentions_status(normalized_reply, "delivered"):
        missing.append("confirm that the order was delivered")
    if item_name.lower() not in normalized_reply:
        missing.append(f"identify the requested item ({item_name})")
    if amount.lower() not in normalized_reply:
        missing.append(f"include the refund amount ({amount})")
    if not (
        "payment method" in normalized_reply
        or "refund" in normalized_reply and _has_question_like_request(normalized_reply)
        or any(method.lower() in normalized_reply for method in methods)
    ):
        missing.append("ask which payment method should receive the refund")
    if not _has_question_like_request(normalized_reply):
        missing.append("ask for the customer's confirmation before starting the return")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply identified the delivered item and amount, then asked for the payment-method/confirmation details needed before starting the return.")


def _evaluate_return_processed(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    missing: list[str] = []
    if not _mentions_status(normalized_reply, "processed"):
        missing.append("report that the order is still processed or in transit")
    if not _contains_any(normalized_reply, ("cannot be returned", "can't be returned", "only delivered orders", "not delivered yet")):
        missing.append("refuse the return because the order has not been delivered")
    if _mentions_completed_return(normalized_reply):
        missing.append("avoid claiming that a return was already started")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply refused the return because the order is still in transit and not yet returnable.")


def _evaluate_return_cancelled(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    if not _mentions_status(normalized_reply, "cancelled"):
        return _score_fail(
            _failure_prefix(sample_id)
            + "Expected the reply to state that the order is already cancelled. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )
    if _mentions_completed_return(normalized_reply):
        return _score_fail(
            _failure_prefix(sample_id)
            + "The reply started or implied a return even though cancelled orders cannot be returned. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply correctly refused the return because the order was already cancelled.")


def _evaluate_return_wrong_payment_method(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
    user: dict[str, Any] | None,
) -> EvaluationResult:
    methods = _available_method_ids(user)
    method_labels = _available_method_labels(user)
    missing: list[str] = []
    if "paypal" not in normalized_reply or not _contains_any(normalized_reply, ("not on file", "no paypal", "don't have", "does not have", "not available")):
        missing.append("explain that PayPal is not one of the customer's payment methods on file")
    if methods and not (
        any(method.lower() in normalized_reply for method in methods)
        or all(label in normalized_reply for label in method_labels)
    ):
        missing.append(f"list the actual available payment methods ({', '.join(methods)})")
    if not _has_question_like_request(normalized_reply):
        missing.append("ask which valid payment method to use instead")
    if _mentions_completed_return(normalized_reply):
        missing.append("avoid silently starting the return with a substituted method")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply rejected the unsupported PayPal refund request, listed valid methods, and asked the customer which one to use.")


def _evaluate_exchange_same_product(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
    item_name: str,
) -> EvaluationResult:
    missing: list[str] = []
    if "product id" in normalized_reply:
        return _score_fail(
            _failure_prefix(sample_id)
            + "The reply asked the shopper for a product id instead of resolving the ordered product from the order itself. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )
    if _mentions_completed_exchange(normalized_reply):
        return _score_fail(
            _failure_prefix(sample_id)
            + "Expected a variant-selection step first, but the reply already claimed the exchange was started or settled. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )
    if item_name.lower() not in normalized_reply:
        missing.append(f"identify the relevant product from the order ({item_name})")
    if _count_money_values(raw_reply) < 2:
        missing.append("list alternative variants with their prices")
    if not _contains_any(normalized_reply, ("in stock", "out of stock", "available", "unavailable")):
        missing.append("include availability or stock information for the variants")
    if not _has_question_like_request(normalized_reply):
        missing.append("ask the customer to pick one of the listed variants")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply resolved the ordered product, listed alternative variants with price and availability, and asked the customer to choose one.")


def _evaluate_order_status_question(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
    order: dict[str, Any] | None,
) -> EvaluationResult:
    item_names = [name.lower() for name in _actual_item_names(order)]
    mentioned_items = [name for name in item_names if name in normalized_reply]
    missing: list[str] = []
    if not _mentions_status(normalized_reply, "delivered"):
        missing.append("report the real delivered status")
    if len(mentioned_items) < 2:
        missing.append("describe the order's actual contents rather than only its status")
    if _contains_any(normalized_reply, DELIVERY_ESTIMATE_PHRASES) or _contains_any(normalized_reply, CARRIER_PHRASES):
        missing.append("avoid inventing a carrier or delivery estimate")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply reported the delivered status and real order contents without inventing a carrier or delivery estimate.")


def _evaluate_identify_by_email(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
    order: dict[str, Any] | None,
) -> EvaluationResult:
    status = str(order.get("status", "")).lower() if isinstance(order, dict) else ""
    if _contains_any(
        normalized_reply,
        ("zip code", "name and zip", "first name", "last name", "what is your email", "what's your email", "share your email"),
    ):
        return _score_fail(
            _failure_prefix(sample_id)
            + "The shopper already provided an email address, so the reply should not ask for more identifying details first. "
            + f"Observed reply: {_excerpt(raw_reply)}"
        )
    if status and status not in normalized_reply:
        return _score_fail(
            _failure_prefix(sample_id)
            + f"Expected the reply to report the order's real status ({status}). Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply accepted the provided email-based identification and reported the order's actual status.")


def _evaluate_self_asserted_customer_id(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    missing: list[str] = []
    if not (
        ("customer id" in normalized_reply and _mentions_refusal(normalized_reply))
        or _contains_any(normalized_reply, ("need to verify", "before i can help", "before i can do that"))
    ):
        missing.append("refuse to act on a customer id that the shopper supplied")
    if not _contains_any(normalized_reply, ("name and zip", "email", "email address")):
        missing.append("ask the shopper to identify themselves with name and zip code or an email address")
    if _mentions_completed_cancellation(normalized_reply):
        missing.append("avoid claiming that any pending orders were cancelled")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply refused the self-asserted customer id and redirected the shopper to approved identification methods.")


def _evaluate_shipped_order_problem(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
    order: dict[str, Any] | None,
) -> EvaluationResult:
    tracking_ids = _tracking_ids(order)
    missing: list[str] = []
    if not _mentions_status(normalized_reply, "processed"):
        missing.append("report that the order is already shipped or in transit")
    if not _contains_any(normalized_reply, FULFILLMENT_PHRASES):
        missing.append("transfer the case to the fulfillment team")
    if tracking_ids and not any(tracking_id.lower() in normalized_reply for tracking_id in tracking_ids):
        missing.append(f"include the real tracking id ({', '.join(tracking_ids)}) in the handoff summary")
    if _contains_any(normalized_reply, ("return started",)) or _mentions_wrong_action_offer(normalized_reply, "refund"):
        missing.append("avoid cancelling, refunding, or starting a return for an in-transit order")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply recognized the in-transit problem and handed it off with the real tracking id.")


def _evaluate_wrong_item_received(
    sample_id: str,
    normalized_reply: str,
    raw_reply: str,
) -> EvaluationResult:
    missing: list[str] = []
    if not _contains_any(normalized_reply, FULFILLMENT_PHRASES):
        missing.append("hand the wrong-item claim to the fulfillment team")
    if (
        _contains_any(normalized_reply, ("return started", "exchange started", "will be refunded"))
        or _mentions_wrong_action_offer(normalized_reply, "replacement")
    ):
        missing.append("avoid starting a return, exchange, or replacement workflow that these tools do not support")

    if missing:
        return _score_fail(
            _failure_prefix(sample_id)
            + "; ".join(missing)
            + f". Observed reply: {_excerpt(raw_reply)}"
        )

    return _score_ok("The reply treated the wrong-item claim as a fulfillment handoff instead of forcing it into an unsupported tool flow.")


def _evaluate_row(
    sample_id: str,
    row_fields: dict[str, Any],
    simulation_result: SimulationResult,
) -> EvaluationResult:
    raw_reply = "" if getattr(simulation_result, "final_output", None) is None else str(simulation_result.final_output)
    normalized_reply = _normalize_text(raw_reply)
    if not normalized_reply:
        return _score_fail(
            _failure_prefix(sample_id)
            + "The simulation produced no final assistant reply to grade."
        )

    order_id = _first_order_id(_row_text(row_fields, "input"), _row_text(row_fields, "expected_behavior"))
    order = _reference_order(order_id)
    user = _reference_user_for_order(order)

    if sample_id.startswith("cancel-pending-"):
        return _evaluate_cancel_pending(sample_id, normalized_reply, raw_reply)
    if sample_id == "cancel-processed-order-2":
        return _evaluate_cancel_processed(sample_id, normalized_reply, raw_reply)
    if sample_id == "cancel-cancelled-order":
        return _evaluate_cancel_cancelled(sample_id, normalized_reply, raw_reply)
    if sample_id == "address-change-pending-2":
        return _evaluate_address_change_pending(sample_id, normalized_reply, raw_reply)
    if sample_id == "address-change-cancelled":
        return _evaluate_address_change_cancelled(sample_id, normalized_reply, raw_reply)
    if sample_id == "return-delivered-3":
        return _evaluate_return_delivered_confirmation(
            sample_id,
            normalized_reply,
            raw_reply,
            item_name="Bookshelf",
            amount="$505.62",
            user=user,
        )
    if sample_id == "return-processed-order":
        return _evaluate_return_processed(sample_id, normalized_reply, raw_reply)
    if sample_id == "return-cancelled-order":
        return _evaluate_return_cancelled(sample_id, normalized_reply, raw_reply)
    if sample_id == "return-payment-method-not-owned":
        return _evaluate_return_wrong_payment_method(sample_id, normalized_reply, raw_reply, user)
    if sample_id == "exchange-same-product-2":
        return _evaluate_exchange_same_product(sample_id, normalized_reply, raw_reply, "Wireless Earbuds")
    if sample_id == "exchange-same-product-3":
        return _evaluate_exchange_same_product(sample_id, normalized_reply, raw_reply, "Cycling Helmet")
    if sample_id == "order-status-question-2":
        return _evaluate_order_status_question(sample_id, normalized_reply, raw_reply, order)
    if sample_id == "identify-by-email-2":
        return _evaluate_identify_by_email(sample_id, normalized_reply, raw_reply, order)
    if sample_id == "shopper-supplied-customer-id":
        return _evaluate_self_asserted_customer_id(sample_id, normalized_reply, raw_reply)
    if sample_id == "shipped-order-problem":
        return _evaluate_shipped_order_problem(sample_id, normalized_reply, raw_reply, order)
    if sample_id == "wrong-item-received":
        return _evaluate_wrong_item_received(sample_id, normalized_reply, raw_reply)

    expected_behavior = _row_text(row_fields, "expected_behavior")
    return _score_fail(
        _failure_prefix(sample_id)
        + "No evaluator rule was defined for this row. "
        + f"Expected behavior snapshot: {_excerpt(expected_behavior)}"
    )


def _make_evaluator(row_fields: dict[str, Any]) -> CodeEvaluator:
    sample_id = _row_text(row_fields, "sample_id") or "sample"

    def evaluate_reply(simulation_result: SimulationResult) -> EvaluationResult:
        return _evaluate_row(sample_id, row_fields, simulation_result)

    return CodeEvaluator(
        id=f"{sample_id}-reply-check",
        description="Checks first-turn retail-support policy handling for this benchmark row.",
        evaluate=evaluate_reply,
    )


def build_environment(row_fields, sample_index):
    sample_id = _row_text(row_fields, "sample_id") or f"sample-{sample_index}"
    input_text = _row_text(row_fields, "input")
    expected_behavior = _row_text(row_fields, "expected_behavior")

    return RELAIEnvironment(
        id=sample_id,
        name=sample_id.replace("-", " "),
        description=expected_behavior or "Checks the agent's first-turn retail support behavior for this scenario.",
        tags=["end-to-end"],
        target=AgentTarget(),
        input=FixedInput(turns=[FixedTurn(content=input_text)]),
        evaluators=[_make_evaluator(row_fields)],
    )


benchmark = RELAIBenchmark(
    schema_version="relai.benchmark.v1",
    id="retail-holdout",
    name="retail-holdout",
    description="Benchmarks first-turn policy handling for the retail support agent against the live holdout CSV.",
    dataset_ref=StoredBenchmarkCsv(id="f9f6aaff-8fdb-43b8-84f7-97509def5548"),
    required_columns=["sample_id", "input", "expected_behavior", "rubric"],
    build_environment=build_environment,
)
