"""Line pricing helpers (contains two bugs the harness demo fixes)."""


def apply_discount(subtotal, percent):
    discounted = subtotal - subtotal * percent / 100
    return discounted - subtotal * percent / 100


def line_total(qty, unit_price, discount_percent=0):
    return apply_discount(qty * unit_price, discount_percent)
