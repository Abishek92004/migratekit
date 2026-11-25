from typing import List

from pydantic import BaseModel, validator

from .product import Product
from .user import User


class OrderLine(BaseModel):
    product: Product
    quantity: int

    @validator("quantity")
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
        return self.dict()

    @classmethod
    def from_json(cls, raw: str) -> "Order":
        return cls.parse_raw(raw)
