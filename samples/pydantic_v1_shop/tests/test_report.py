import json

from app.product import Product
from app.report import discounted, load_products, price_list


def test_load_products():
    products = load_products([{"sku": "A1", "price": 10.0}, {"sku": "B2", "price": 4.0}])
    assert [p.sku for p in products] == ["A1", "B2"]


def test_price_list_is_json():
    data = json.loads(price_list([Product(sku="A1", price=10.0)]))
    assert data[0]["sku"] == "A1"


def test_discounted_returns_new_product():
    p = Product(sku="A1", price=10.0)
    d = discounted(p, 0.25)
    assert d.sale_price == 7.5
    assert p.sale_price is None
