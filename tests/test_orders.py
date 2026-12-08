from app.orders import OrderStore, find_order_ids

ORDERS = [
    {"order_id": "QB-1042", "email": "maya.r@example.com", "status": "shipped", "total": 42.0},
    {"order_id": "QB-1046", "email": "priya.s@example.com", "status": "delivered", "total": 240.0},
]


def test_lookup_accepts_loose_id_formats_and_matches_email_case_insensitively():
    result = OrderStore(ORDERS).lookup("#qb1042", "MAYA.R@example.com ")
    assert result.status == "ok"
    assert result.order["status"] == "shipped"


def test_found_order_never_includes_the_customer_email():
    result = OrderStore(ORDERS).lookup("QB-1042", "maya.r@example.com")
    assert "email" not in result.order


def test_order_belonging_to_someone_else_is_not_revealed():
    result = OrderStore(ORDERS).lookup("QB-1046", "mark.t@example.com")
    assert result.status == "email_mismatch"
    assert result.order is None


def test_unknown_order_is_reported_as_not_found():
    assert OrderStore(ORDERS).lookup("QB-9999", "maya.r@example.com").status == "not_found"


def test_find_order_ids_extracts_and_normalises_every_id_once():
    text = "Order #qb1043 arrived but QB-1044 didn't. Again: QB-1043."
    assert find_order_ids(text) == ["QB-1043", "QB-1044"]
