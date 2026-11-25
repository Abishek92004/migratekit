import pytest
from pydantic import ValidationError

from app.product import Product


def test_product_valid():
    p = Product(sku="A1", price=10.0, sale_price=8.0)
    assert p.sale_price == 8.0


def test_sale_price_is_optional():
    assert Product(sku="A1", price=10.0).sale_price is None


def test_sale_price_must_be_below_price():
    with pytest.raises(ValidationError):
        Product(sku="A1", price=10.0, sale_price=12.0)


def test_product_is_immutable():
    p = Product(sku="A1", price=10.0)
    with pytest.raises(ValidationError):
        p.price = 5.0
