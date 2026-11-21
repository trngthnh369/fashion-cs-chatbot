"""The tool layer: every fact the bot may state comes from one of these tools.

Importing the package registers all 15 tools in ``base.REGISTRY``.
"""

from fashioncs.tools import (
    customer,
    draft_order,
    handoff,
    order_items,
    order_status,
    ports,
    price,
    product,
    recommendations,
    returns,
    shipping,
    size,
    stock,
    stores,
)
from fashioncs.tools.base import REGISTRY, model_tools

__all__ = [
    "REGISTRY",
    "customer",
    "draft_order",
    "handoff",
    "model_tools",
    "order_items",
    "order_status",
    "ports",
    "price",
    "product",
    "recommendations",
    "returns",
    "shipping",
    "size",
    "stock",
    "stores",
]
