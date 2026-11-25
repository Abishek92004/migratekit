"""Scripted Pydantic v2 migration of samples/pydantic_v1_shop (the ground truth)."""

REFERENCE_V2 = {
    "app/user.py": '''from typing import Optional

from pydantic import BaseModel, ConfigDict, field_validator


class User(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str
    email: str
    phone: Optional[str] = None

    @field_validator("email")
    @classmethod
    def email_must_have_at(cls, v):
        if "@" not in v:
            raise ValueError("invalid email")
        return v.lower()
''',
    "app/product.py": '''from typing import Optional

from pydantic import BaseModel, ConfigDict, model_validator


class Product(BaseModel):
    model_config = ConfigDict(frozen=True)

    sku: str
    price: float
    sale_price: Optional[float] = None

    @model_validator(mode="after")
    def sale_below_price(self):
        if self.sale_price is not None and self.sale_price >= self.price:
            raise ValueError("sale_price must be below price")
        return self
''',
    "app/order.py": '''from typing import List

from pydantic import BaseModel, field_validator

from .product import Product
from .user import User


class OrderLine(BaseModel):
    product: Product
    quantity: int

    @field_validator("quantity")
    @classmethod
    def quantity_positive(cls, v):
        if v <= 0:
            raise ValueError("quantity must be positive")
        return v


class Order(BaseModel):
    customer: User
    lines: List[OrderLine]

    def total(self) -> float:
        amount = sum(
            (line.product.sale_price or line.product.price) * line.quantity
            for line in self.lines
        )
        return round(amount, 2)

    def to_dict(self) -> dict:
        return self.model_dump()

    @classmethod
    def from_json(cls, raw: str) -> "Order":
        return cls.model_validate_json(raw)
''',
    "app/report.py": '''from typing import List

from .product import Product


def load_products(rows: List[dict]) -> List[Product]:
    return [Product.model_validate(row) for row in rows]


def price_list(products: List[Product]) -> str:
    return "[" + ",".join(p.model_dump_json() for p in products) + "]"


def discounted(product: Product, pct: float) -> Product:
    return product.model_copy(update={"sale_price": round(product.price * (1 - pct), 2)})
''',
}
