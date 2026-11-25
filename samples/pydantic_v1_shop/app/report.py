from typing import List

from .product import Product


def load_products(rows: List[dict]) -> List[Product]:
    return [Product.parse_obj(row) for row in rows]


def price_list(products: List[Product]) -> str:
    return "[" + ",".join(p.json() for p in products) + "]"


def discounted(product: Product, pct: float) -> Product:
    return product.copy(update={"sale_price": round(product.price * (1 - pct), 2)})
