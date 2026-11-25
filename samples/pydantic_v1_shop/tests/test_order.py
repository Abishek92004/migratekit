import json

import pytest
from pydantic import ValidationError

from app.order import Order, OrderLine
from app.product import Product
from app.user import User


def make_order():
    return Order(
        customer=User(name="Ravi", email="r@x.com"),
        lines=[
            OrderLine(product=Product(sku="A1", price=10.0, sale_price=8.0), quantity=2),
            OrderLine(product=Product(sku="B2", price=5.0), quantity=1),
        ],
    )


def test_total_uses_sale_price():
    assert make_order().total() == 21.0


def test_quantity_must_be_positive():
    with pytest.raises(ValidationError):
        OrderLine(product=Product(sku="A1", price=10.0), quantity=0)


def test_to_dict():
    d = make_order().to_dict()
    assert d["customer"]["email"] == "r@x.com"
    assert d["lines"][1]["product"]["sale_price"] is None


def test_from_json_round_trip():
    raw = json.dumps(make_order().to_dict())
    assert Order.from_json(raw).total() == 21.0
