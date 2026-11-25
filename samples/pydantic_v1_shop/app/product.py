from typing import Optional

from pydantic import BaseModel, root_validator


class Product(BaseModel):
    sku: str
    price: float
    sale_price: Optional[float]

    @root_validator
    def sale_below_price(cls, values):
        sale, price = values.get("sale_price"), values.get("price")
        if sale is not None and price is not None and sale >= price:
            raise ValueError("sale_price must be below price")
        return values

    class Config:
        allow_mutation = False
