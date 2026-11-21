"""Phase 4 slice 3: stock, size advice, order status, small talk, and turn memory."""

from __future__ import annotations

import pytest

from engine_support import (
    JACKET,
    LIST_PRICE,
    TEENCODE,
    controller,
    output,
    variants,
)
from fashioncs.data.dataset import Dataset
from fashioncs.domain.sizing import SIGNAL_FIELDS, FitPref
from fashioncs.engine.controller import TurnInput, _unique
from fashioncs.engine.memory import SLOT_FIELDS as SLOT_NAMES
from fashioncs.engine.memory import Focus, Memory, Pending, Slots
from fashioncs.engine.render import BODY_FIELDS, Ask, AskKind
from fashioncs.engine.routing import Flow
from fashioncs.engine.service_claims import ORDER_STATUS_LABELS, Phrase, PhraseKind
from fashioncs.engine.understanding import EntitiesOutput, Intent, validate_output
from fashioncs.llm.port import Message
from fashioncs.tools.authz import VERIFY_FAILED, VERIFY_REQUIRED
from fashioncs.tools.base import Err, ErrorCode
from fashioncs.tools.ports import Decision
from fashioncs.tools.stock import StockStatus

FOCUS = Focus(style_code="OT007", name=JACKET)
STORE_A = "Lanh Studio Quận Ba Đình"
STORE_B = "Lanh Studio Hải Châu"


def _err(code: ErrorCode, message: str) -> Err:
    return Err(code=code, retryable=False, message=message)


# --- stock_check -----------------------------------------------------------------


async def test_stock_is_stated_by_status_and_store_never_by_quantity() -> None:
    engine, tools, _ = controller(
        output((Intent.STOCK_CHECK, 0.9), entities=EntitiesOutput(size="M"))
    )
    tools.stock = {
        "OT007-BLK-M": (
            StockStatus.OUT,
            {STORE_A: StockStatus.LOW, STORE_B: StockStatus.OUT},
        )
    }

    outcome = await engine.handle(TurnInput("áo khoác chần bông size M còn không"))

    assert outcome.reply == (
        f"Dạ {JACKET} size M tạm hết ở kho online, cửa hàng {STORE_A} vẫn còn ạ."
    )
    assert [i.sku for i in tools.inputs("check_stock")] == ["OT007-BLK-M"]


async def test_stock_without_a_size_asks_for_one() -> None:
    engine, tools, _ = controller(output((Intent.STOCK_CHECK, 0.9)))

    outcome = await engine.handle(TurnInput("áo khoác chần bông còn không"))

    assert outcome.segments == (Ask(AskKind.WHICH_SIZE, options=("S", "M", "L")),)
    assert tools.inputs("check_stock") == []
    assert outcome.memory.pending == Pending(flows=("stock_check",), ask="which_size")
    assert outcome.memory.focus == FOCUS


async def test_stock_in_stock_online_and_in_a_store() -> None:
    engine, tools, _ = controller(
        output((Intent.STOCK_CHECK, 0.9), entities=EntitiesOutput(size="M"))
    )
    tools.stock = {
        "OT007-BLK-M": (StockStatus.IN_STOCK, {STORE_B: StockStatus.IN_STOCK})
    }

    outcome = await engine.handle(TurnInput("áo khoác chần bông size M còn không"))

    assert outcome.reply == (
        f"Dạ {JACKET} size M hiện còn hàng ở kho online, cửa hàng {STORE_B} cũng còn ạ."
    )


# --- size_advice -----------------------------------------------------------------


async def test_size_advice_states_the_size_with_its_chart_values() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.SIZE_ADVICE, 0.9),
            entities=EntitiesOutput(height_cm=165, weight_kg=55),
        )
    )

    outcome = await engine.handle(
        TurnInput("áo khoác chần bông mình cao 1m65 nặng 55kg mặc size gì")
    )

    (request,) = tools.inputs("recommend_size")
    assert (request.height_cm, request.weight_kg) == (165, 55)
    assert outcome.reply == (
        f"Dạ với chiều cao 165cm và cân nặng 55kg, bạn mặc {JACKET} size M là vừa "
        f"(ngực 100cm, eo 90cm, mông 98cm, dài 70cm) ạ. Bạn cũng có thể cân nhắc "
        f"size L."
    )


async def test_a_body_measure_the_customer_never_wrote_is_not_sent() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.SIZE_ADVICE, 0.9),
            entities=EntitiesOutput(height_cm=170, weight_kg=60, fit_pref="rộng"),
        )
    )

    await engine.handle(TurnInput("áo khoác chần bông mình nặng 60kg, thích mặc rộng"))

    (request,) = tools.inputs("recommend_size")
    assert (request.height_cm, request.weight_kg) == (None, 60)
    assert request.fit_pref is FitPref.LOOSE


async def test_too_few_measures_ask_for_the_missing_ones() -> None:
    engine, tools, _ = controller(output((Intent.SIZE_ADVICE, 0.9)))
    tools.size_result = tools.size_result.model_copy(
        update={
            "status": "needs_more_info",
            "size": None,
            "needs_more_info": ("height_cm", "weight_kg"),
        }
    )

    outcome = await engine.handle(TurnInput("áo khoác chần bông mặc size gì"))

    assert outcome.reply == (
        "Dạ bạn cho mình xin thêm chiều cao hoặc cân nặng để mình tư vấn size chuẩn "
        "hơn nha."
    )
    assert outcome.memory.pending == Pending(
        flows=("size_advice",), ask="body_measures"
    )


# --- order_status ----------------------------------------------------------------


async def test_an_order_question_without_an_id_asks_for_it() -> None:
    engine, tools, _ = controller(output((Intent.ORDER_STATUS, 0.9)))

    outcome = await engine.handle(TurnInput("đơn của mình tới đâu rồi"))

    assert outcome.segments == (Ask(AskKind.ORDER_ID),)
    assert tools.inputs("get_order_status") == []


async def test_a_shipped_order_states_status_eta_and_tracking() -> None:
    engine, _, _ = controller(
        output((Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(order_id="LS-90001"))
    )

    outcome = await engine.handle(TurnInput("đơn LS-90001 tới đâu rồi"))

    assert outcome.reply == (
        "Dạ đơn LS-90001 đang được giao, dự kiến giao ngày 23/11/2026, đơn vị vận "
        "chuyển GHN, mã vận đơn GHN123456 ạ."
    )


@pytest.mark.parametrize(
    ("error", "ask"),
    [
        (_err(ErrorCode.FORBIDDEN, VERIFY_REQUIRED), AskKind.PHONE_LAST4),
        (_err(ErrorCode.FORBIDDEN, VERIFY_FAILED), AskKind.ORDER_NOT_VERIFIED),
        (
            _err(ErrorCode.INVALID_INPUT, "order id format is LS-#####"),
            AskKind.ORDER_ID,
        ),
    ],
)
async def test_verification_errors_become_asks(error: Err, ask: AskKind) -> None:
    engine, tools, _ = controller(
        output((Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(order_id="LS-90001"))
    )
    tools.order = error

    outcome = await engine.handle(TurnInput("đơn LS-90001 tới đâu rồi"))

    assert outcome.segments == (Ask(ask),)


async def test_a_rate_limited_lookup_is_left_to_staff() -> None:
    engine, tools, _ = controller(
        output((Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(order_id="LS-90001"))
    )
    tools.order = _err(ErrorCode.RATE_LIMITED, "too many order checks, try later")

    outcome = await engine.handle(TurnInput("đơn LS-90001 tới đâu rồi"))

    assert outcome.status == "unavailable"
    assert outcome.failed == (Flow.ORDER_STATUS,)


def test_every_order_status_and_event_in_the_world_has_a_label(
    dataset: Dataset,
) -> None:
    names = {o["status"] for o in dataset.tables["orders"]}
    names |= {e["event"] for e in dataset.tables["order_events"]}

    for language in ("vi", "en"):
        assert names <= set(ORDER_STATUS_LABELS[language])  # type: ignore[index]


# --- small talk --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("intent", "kind"),
    # OTHER now goes to general_fallback (slice 4); small talk keeps the phrase.
    [(Intent.SMALLTALK, PhraseKind.GREETING)],
)
async def test_small_talk_gets_a_vetted_phrase(
    intent: Intent, kind: PhraseKind
) -> None:
    engine, tools, _ = controller(output((intent, 0.9)))

    outcome = await engine.handle(TurnInput("chào shop"))

    assert outcome.segments == (Phrase(kind),)
    assert tools.calls == []


# --- memory across turns ---------------------------------------------------------


async def test_a_one_word_reply_answers_the_pending_size_question() -> None:
    engine, tools, _ = controller(
        output((Intent.STOCK_CHECK, 0.9)),
        output((Intent.OTHER, 0.3), entities=EntitiesOutput(size="M")),
    )
    first = await engine.handle(TurnInput("áo khoác chần bông còn không"))

    second = await engine.handle(
        TurnInput("M", history=(Message("user", "áo khoác chần bông còn không"),)),
        first.memory,
    )

    assert second.decision.flows == (Flow.STOCK_CHECK,)
    assert len(tools.inputs("search_products")) == 1  # turn 2 used the focus
    assert second.reply is not None
    assert f"{JACKET} size M hiện còn hàng" in second.reply
    assert second.memory.pending is None


async def test_a_message_that_names_a_new_product_searches_again() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.PRODUCT_INFO, 0.9),
            entities=EntitiesOutput(style_refs=["áo khoác bomber"]),
        )
    )

    await engine.handle(TurnInput("áo khoác bomber giá sao"), Memory(focus=FOCUS))

    assert len(tools.inputs("search_products")) == 1


async def test_the_phone_tail_is_taken_from_the_current_message_only() -> None:
    history = (Message("user", "đơn LS-90001, 4 số cuối 1234"),)
    engine, tools, _ = controller(
        output(
            (Intent.ORDER_STATUS, 0.9),
            entities=EntitiesOutput(order_id="LS-90001", phone_last4="1234"),
        )
    )

    await engine.handle(TurnInput("giờ tới đâu rồi shop", history=history))

    (request,) = tools.inputs("get_order_status")
    assert request.order_id == "LS-90001"  # grounded in an earlier customer turn
    assert request.phone_last4 is None


async def test_price_and_stock_in_one_message_read_the_product_once() -> None:
    engine, tools, _ = controller(
        output((Intent.PRODUCT_INFO, 0.9), (Intent.STOCK_CHECK, 0.8))
    )
    tools.variants = variants({"BLK": "Đen"}, ("S", "M", "L"))
    tools.prices = {"OT007-BLK-S": (LIST_PRICE, LIST_PRICE)}

    outcome = await engine.handle(TurnInput("áo khoác chần bông giá sao, còn không"))

    assert len(tools.inputs("search_products")) == 1
    assert len(tools.inputs("get_product")) == 1
    assert outcome.segments == (Ask(AskKind.WHICH_SIZE, options=("S", "M", "L")),)


# --- review follow-ups: ids and tails are grounded exactly --------------------------


@pytest.mark.parametrize(
    ("text", "tail"),
    [
        ("đơn LS-12345 giao chưa", "2345"),  # digits of the order id
        ("giá 51234 đồng", "1234"),  # digits of a longer number
    ],
)
def test_a_tail_inside_another_number_is_not_grounded(text: str, tail: str) -> None:
    out = output((Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(phone_last4=tail))

    u = validate_output(out, text, teencode=TEENCODE, image_present=False)

    assert u.entities.phone_last4 is None
    assert "phone_last4" in u.dropped


@pytest.mark.parametrize(
    ("text", "tail"),
    [("4 số cuối 1234 nha", "1234"), ("sđt mình 0100123456", "3456")],
)
def test_a_typed_tail_or_full_number_is_grounded(text: str, tail: str) -> None:
    out = output((Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(phone_last4=tail))

    u = validate_output(out, text, teencode=TEENCODE, image_present=False)

    assert u.entities.phone_last4 == tail


@pytest.mark.parametrize("text", ["đơn LS-123456 giao chưa", "đơn LS 1 2345"])
def test_an_order_id_the_customer_did_not_type_exactly_is_dropped(text: str) -> None:
    out = output(
        (Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(order_id="LS-12345")
    )

    u = validate_output(out, text, teencode=TEENCODE, image_present=False)

    assert u.entities.order_id is None


def test_an_order_id_typed_with_a_space_is_grounded() -> None:
    out = output(
        (Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(order_id="LS-12345")
    )

    u = validate_output(out, "đơn ls 12345 ạ", teencode=TEENCODE, image_present=False)

    assert u.entities.order_id == "LS-12345"


def test_contact_details_the_customer_never_wrote_are_dropped() -> None:
    out = output(
        (Intent.ORDER_CAPTURE, 0.9),
        entities=EntitiesOutput(
            name="Trần Thị B", phone="0100999888", address="12 Lê Lợi"
        ),
    )

    u = validate_output(
        out, "mình tên Lan, sđt 0100123456", teencode=TEENCODE, image_present=False
    )

    assert (u.entities.name, u.entities.phone, u.entities.address) == (
        None,
        None,
        None,
    )


# --- slice review follow-ups --------------------------------------------------------


async def test_a_low_confidence_size_is_hedged_not_stated_as_a_fit() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.SIZE_ADVICE, 0.9),
            entities=EntitiesOutput(height_cm=165, weight_kg=55),
        )
    )
    tools.size_result = tools.size_result.model_copy(
        update={"confidence": "low", "reason": "outside_chart", "alternatives": ()}
    )

    outcome = await engine.handle(
        TurnInput("áo khoác chần bông mình cao 1m65 nặng 55kg mặc size gì")
    )

    assert outcome.reply is not None
    assert "là vừa" not in outcome.reply
    assert "chưa khớp hẳn bảng size" in outcome.reply


async def test_a_one_size_product_says_so() -> None:
    engine, tools, _ = controller(output((Intent.SIZE_ADVICE, 0.9)))
    tools.size_result = tools.size_result.model_copy(
        update={"size": "F", "reason": "one_size", "alternatives": ()}
    )

    outcome = await engine.handle(TurnInput("áo khoác chần bông mặc size gì"))

    assert outcome.reply is not None
    assert "là sản phẩm một size" in outcome.reply


async def test_a_reply_answers_every_flow_that_asked_the_question() -> None:
    engine, tools, _ = controller(
        output((Intent.PRODUCT_INFO, 0.9), (Intent.STOCK_CHECK, 0.8)),
        output((Intent.OTHER, 0.3), entities=EntitiesOutput(size="M")),
    )
    tools.prices = {"OT007-BLK-S": (LIST_PRICE, LIST_PRICE)}
    first = await engine.handle(TurnInput("áo khoác chần bông giá sao, còn không"))
    assert first.memory.pending == Pending(
        flows=("product_info", "stock_check"), ask="which_size"
    )

    second = await engine.handle(TurnInput("M"), first.memory)

    assert second.decision.flows == (Flow.PRODUCT_INFO, Flow.STOCK_CHECK)
    assert [i.sku for i in tools.inputs("check_stock")] == ["OT007-BLK-M"]
    assert [i.sku for i in tools.inputs("get_price")][-1] == "OT007-BLK-M"


async def test_a_product_that_cannot_be_found_clears_the_old_focus() -> None:
    engine, tools, _ = controller(output((Intent.PRODUCT_INFO, 0.9)))
    tools.search_decision = Decision.ABSTAIN

    outcome = await engine.handle(
        TurnInput("áo khoác bomber giá sao"), Memory(focus=FOCUS)
    )

    assert outcome.segments == (Ask(AskKind.DESCRIBE_PRODUCT),)
    assert outcome.memory.focus is None


async def test_a_deictic_reference_uses_the_focus_even_if_the_model_lists_it() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.STOCK_CHECK, 0.9),
            entities=EntitiesOutput(style_refs=["áo này"], size="M"),
        )
    )

    outcome = await engine.handle(
        TurnInput("áo này còn size M không"), Memory(focus=FOCUS)
    )

    assert tools.inputs("search_products") == []
    assert outcome.understanding.names_product is False


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("áo khoác bomber giá sao", True),  # a garment noun, no style_refs given
        ("cái này giá sao", False),
        ("is it in stock in M", False),
        ("áo đỏ còn không", True),  # "đỏ" (red) is not the deictic "đó"
        ("còn size M không", False),
        ("vậy còn size L không", False),  # folded "vay" is also "váy"
        ("tui hỏi còn size M không", False),  # folded "tui" is also "túi"
        ("giao về quận 3 thì còn size M không", False),  # "quận", not "quần"
        ("áo này còn size M không", False),
        ("is this jacket in M", False),
        ("áo khoác bomber đó giá sao", True),  # a name beside the deictic
        ("áo khoác bomber giá sao đó shop", True),
        ("do you have the bomber jacket, is it in M", True),
    ],
)
def test_naming_a_product_is_decided_by_code(text: str, names: bool) -> None:
    out = output((Intent.PRODUCT_INFO, 0.9))

    u = validate_output(out, text, teencode=TEENCODE, image_present=False)

    assert u.names_product is names


@pytest.mark.parametrize(
    ("text", "searched"),
    [
        ("vậy còn size L không", False),
        ("tui hỏi còn size M không", False),
        ("áo khoác bomber đó giá sao", True),
        ("do you have the bomber jacket, is it in M", True),
    ],
)
async def test_the_focus_holds_unless_the_message_names_another_product(
    text: str, searched: bool
) -> None:
    engine, tools, _ = controller(
        output((Intent.STOCK_CHECK, 0.9), entities=EntitiesOutput(size="M"))
    )
    tools.search_decision = Decision.ABSTAIN

    outcome = await engine.handle(TurnInput(text), Memory(focus=FOCUS))

    assert bool(tools.inputs("search_products")) is searched
    assert (outcome.memory.focus is None) is searched


async def test_stock_size_options_come_from_the_colors_still_wanted() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.STOCK_CHECK, 0.9),
            entities=EntitiesOutput(negations=["màu đen"]),
        )
    )
    tools.variants = (
        *variants({"BLK": "Đen"}, ("S", "M", "L")),
        *variants({"WHT": "Trắng"}, ("M", "L")),
    )

    outcome = await engine.handle(
        TurnInput("áo khoác chần bông còn không, không lấy màu đen")
    )

    assert outcome.segments == (Ask(AskKind.WHICH_SIZE, options=("M", "L")),)


def test_two_asks_of_one_kind_merge_into_the_options_both_can_serve() -> None:
    asks = [
        Ask(AskKind.WHICH_SIZE, options=("S", "M", "L")),
        Ask(AskKind.WHICH_SIZE, options=("M", "L")),
    ]

    assert _unique(list(asks)) == (Ask(AskKind.WHICH_SIZE, options=("M", "L")),)


async def test_an_order_id_from_the_last_turn_is_verified_with_a_tail() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(order_id="LS-90001")
        ),
        output((Intent.OTHER, 0.3), entities=EntitiesOutput(phone_last4="1234")),
    )
    shipped = tools.order
    tools.order = _err(ErrorCode.FORBIDDEN, VERIFY_REQUIRED)
    first = await engine.handle(TurnInput("đơn LS-90001 tới đâu rồi"))
    tools.order = shipped

    second = await engine.handle(TurnInput("1234"), first.memory)

    assert second.decision.flows == (Flow.ORDER_STATUS,)
    request = tools.inputs("get_order_status")[-1]
    assert (request.order_id, request.phone_last4) == ("LS-90001", "1234")
    assert second.reply is not None
    assert "LS-90001 đang được giao" in second.reply
    assert "phone_last4" not in SLOT_NAMES


async def test_body_measures_given_over_two_turns_add_up() -> None:
    engine, tools, _ = controller(
        output((Intent.SIZE_ADVICE, 0.9), entities=EntitiesOutput(height_cm=165)),
        output((Intent.OTHER, 0.3), entities=EntitiesOutput(weight_kg=55)),
    )
    recommended = tools.size_result
    tools.size_result = recommended.model_copy(
        update={
            "status": "needs_more_info",
            "size": None,
            "needs_more_info": ("weight_kg", "usual_size"),
        }
    )
    first = await engine.handle(TurnInput("áo khoác chần bông mình cao 1m65"))
    tools.size_result = recommended

    second = await engine.handle(TurnInput("55kg"), first.memory)

    request = tools.inputs("recommend_size")[-1]
    assert (request.height_cm, request.weight_kg) == (165, 55)
    assert second.understanding.entities.height_cm is None  # this message's words
    assert second.reply is not None
    assert "size M là vừa" in second.reply


async def test_all_three_body_fields_missing_asks_for_two_of_them() -> None:
    engine, tools, _ = controller(output((Intent.SIZE_ADVICE, 0.9)))
    tools.size_result = tools.size_result.model_copy(
        update={
            "status": "needs_more_info",
            "size": None,
            "needs_more_info": SIGNAL_FIELDS,
        }
    )

    outcome = await engine.handle(TurnInput("áo khoác chần bông mặc size gì"))

    assert outcome.reply is not None
    assert "ít nhất 2 trong các thông tin" in outcome.reply


def test_the_body_fields_named_are_the_size_tool_signals() -> None:
    for language in ("vi", "en"):
        assert tuple(BODY_FIELDS[language]) == SIGNAL_FIELDS  # type: ignore[index]


# --- targeted security review of the order carry-over (2026-11-21) -------------------


async def test_the_order_typed_now_wins_over_one_the_model_took_from_history() -> None:
    history = (Message("user", "đơn LS-90001 sao rồi"),)
    engine, tools, _ = controller(
        output(
            (Intent.ORDER_STATUS, 0.9),
            entities=EntitiesOutput(order_id="LS-90001", phone_last4="1234"),
        )
    )

    await engine.handle(TurnInput("còn đơn LS-90002, 4 số cuối 1234", history=history))

    (request,) = tools.inputs("get_order_status")
    assert (request.order_id, request.phone_last4) == ("LS-90002", "1234")


async def test_a_message_naming_orders_never_falls_back_to_the_remembered_one() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.ORDER_STATUS, 0.9),
            entities=EntitiesOutput(order_id="LS-90009", phone_last4="1234"),
        )
    )
    memory = Memory(slots=Slots(order_id="LS-90001"))

    outcome = await engine.handle(
        TurnInput("đơn LS-90002 hay LS-90003 ấy, 4 số cuối 1234"), memory
    )

    assert tools.inputs("get_order_status") == []
    assert outcome.segments == (Ask(AskKind.ORDER_ID),)


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("1234", True),
        ("dạ 1234 nha shop", True),
        ("sđt đuôi số 1234", True),
        ("LS-90001 1234", True),
        ("size M, 1500", False),  # a price, not a phone tail
        ("mình mua hồi năm 2025", False),
    ],
)
def test_four_digits_count_as_a_tail_only_when_meant_as_one(
    text: str, kept: bool
) -> None:
    digits = next(w for w in text.replace(",", " ").split() if w.isdigit())
    out = output(
        (Intent.ORDER_STATUS, 0.9), entities=EntitiesOutput(phone_last4=digits)
    )

    u = validate_output(out, text, teencode=TEENCODE, image_present=False)

    assert (u.entities.phone_last4 is not None) is kept


async def test_a_stray_number_is_not_tried_against_the_remembered_order() -> None:
    engine, tools, _ = controller(
        output((Intent.OTHER, 0.3), entities=EntitiesOutput(phone_last4="1500"))
    )
    memory = Memory(
        pending=Pending(flows=("order_status",), ask="phone_last4"),
        slots=Slots(order_id="LS-90001"),
    )

    outcome = await engine.handle(TurnInput("size M, 1500"), memory)

    assert tools.inputs("get_order_status") == []
    assert outcome.understanding.entities.phone_last4 is None


async def test_the_order_id_is_forgotten_once_the_order_was_answered() -> None:
    engine, _, _ = controller(
        output(
            (Intent.ORDER_STATUS, 0.9),
            entities=EntitiesOutput(order_id="LS-90001"),
        )
    )

    outcome = await engine.handle(TurnInput("đơn LS-90001 tới đâu rồi"))

    assert outcome.status == "replied"
    assert outcome.memory.slots.order_id is None
