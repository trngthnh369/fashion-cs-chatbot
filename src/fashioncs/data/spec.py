"""Static specification of the synthetic world: everything the generator does not draw
at random. All values are invented except city and ward names.

City and ward names are real post-2025 administrative units (Vietnam abolished the
district tier on 2025-07-01). Only wards with a cited source are used:

- TP. Hồ Chí Minh: Phường Sài Gòn, Phường Bến Thành, Phường Tân Định
  (https://thuviennhadat.vn/phap-ly-nha-dat/danh-sach-168-phuong-xa-tp-ho-chi-minh-moi-tu-01-7-2025-685204.html)
- Hà Nội: Phường Hoàn Kiếm, Phường Tây Hồ, Phường Yên Nghĩa
  (https://thuvienphapluat.vn/phap-luat-nha-dat/ma-so-126-don-vi-hanh-chinh-cap-xa-tai-ha-noi-sau-sap-nhap-moi-nhat-2025-9802.html,
  https://thuviennhadat.vn/bat-dong-san/ban-do-phuong-yen-nghia-moi-tu-1-7-2025-21878.html)
- Đà Nẵng: Phường Hải Châu
  (https://muaban.net/blog/don-vi-hanh-chinh-tp-da-nang-2025-595290/)

Street names are invented from word lists; phone numbers use a prefix that is not an
assigned Vietnamese mobile prefix (``FAKE_PHONE_PREFIX``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

DEFAULT_SEED = 20261120
AS_OF = date(2026, 11, 20)  # Vietnam-local "today" of the synthetic world
HISTORY_START = date(2025, 11, 21)
PRICE_EPOCH = date(2025, 1, 1)
PRICE_CHANGE_DAY = date(2026, 6, 1)

FAKE_PHONE_PREFIX = "0100"
FAKE_PHONE_PATTERN = r"^0100\d{6}$"

SKU_RANGE = (250, 350)
STYLE_RANGE = (60, 80)
CATEGORY_RANGE = (8, 10)
CUSTOMER_COUNT = 500
VIP_COUNT = 15
ORDER_COUNT = 2000  # fixture orders included
MIN_ZERO_STOCK_SHARE = 0.15


def vn_datetime(day: date, at: time = time(0, 0)) -> datetime:
    """A Vietnam-local wall-clock instant as an aware datetime."""
    return datetime.combine(day, at, tzinfo=VN_TZ)


# The simulated history stops at 18:00 Vietnam time on AS_OF: later events have not
# happened yet, and customer stats are computed as of this instant.
HISTORY_CUTOFF_TIME = time(18, 0)


def history_cutoff(day: date) -> datetime:
    """The instant the simulated history ends on ``day``."""
    return vn_datetime(day, HISTORY_CUTOFF_TIME)


# Order status implied by the last timeline event (generator and validator share it).
EVENT_STATUS = {
    "placed": "pending_confirm",
    "confirmed": "confirmed",
    "packed": "packed",
    "shipped": "shipped",
    "ready_for_pickup": "ready_for_pickup",
    "delivered": "delivered",
    "cancelled": "cancelled",
    "delivery_failed": "delivery_failed",
    "returned": "returned",
}


# --- Catalog ------------------------------------------------------------------------

LETTER_SIZES = ("XS", "S", "M", "L", "XL")
JEANS_SIZES_MEN = ("29", "30", "31", "32", "34")
JEANS_SIZES_WOMEN = ("26", "27", "28", "29", "30")
ONE_SIZE = ("F",)


@dataclass(frozen=True, slots=True)
class Category:
    code: str
    name_vi: str
    name_en: str
    line: str  # size-chart line: top, bottom, jeans, dress, accessory
    price_range: tuple[int, int]  # VND, inclusive, multiples of 10,000 minus 1,000
    material: str


CATEGORIES: tuple[Category, ...] = (
    Category("SM", "Áo sơ mi", "Shirts", "top", (349_000, 599_000), "cotton"),
    Category("PL", "Áo polo", "Polos", "top", (299_000, 449_000), "cotton"),
    Category("QT", "Quần tây", "Trousers", "bottom", (449_000, 699_000), "cotton"),
    Category("JN", "Quần jeans", "Jeans", "jeans", (499_000, 799_000), "denim"),
    Category("DR", "Đầm", "Dresses", "dress", (549_000, 899_000), "linen"),
    Category("CV", "Chân váy", "Skirts", "bottom", (349_000, 549_000), "linen"),
    Category("BZ", "Áo blazer", "Blazers", "top", (899_000, 1_399_000), "wool"),
    Category("KN", "Áo len", "Knitwear", "top", (449_000, 799_000), "wool"),
    Category("OT", "Áo khoác", "Outerwear", "top", (699_000, 1_199_000), "cotton"),
    Category(
        "AC", "Phụ kiện", "Accessories", "accessory", (149_000, 449_000), "leather"
    ),
)

# (category, gender, name) - every name is generic and authored for this project.
STYLE_NAMES: tuple[tuple[str, str, str], ...] = (
    ("SM", "men", "Áo sơ mi oxford tay dài"),
    ("SM", "men", "Áo sơ mi linen tay ngắn"),
    ("SM", "men", "Áo sơ mi cổ tàu"),
    ("SM", "women", "Áo sơ mi lụa cổ đức"),
    ("SM", "women", "Áo sơ mi linen dáng rộng"),
    ("SM", "unisex", "Áo sơ mi kẻ sọc"),
    ("SM", "unisex", "Áo sơ mi denim nhẹ"),
    ("PL", "men", "Áo polo pique cơ bản"),
    ("PL", "men", "Áo polo phối viền"),
    ("PL", "women", "Áo polo dáng ôm"),
    ("PL", "unisex", "Áo polo dệt kim"),
    ("PL", "unisex", "Áo polo cổ bẻ thể thao"),
    ("PL", "women", "Áo polo croptop"),
    ("QT", "men", "Quần tây ống đứng"),
    ("QT", "men", "Quần tây xếp ly"),
    ("QT", "women", "Quần tây ống rộng"),
    ("QT", "women", "Quần tây lưng cao"),
    ("QT", "unisex", "Quần kaki dáng suông"),
    ("QT", "men", "Quần chinos ống côn"),
    ("QT", "women", "Quần culottes"),
    ("JN", "men", "Quần jeans ống đứng"),
    ("JN", "men", "Quần jeans slim"),
    ("JN", "women", "Quần jeans ống loe"),
    ("JN", "women", "Quần jeans mom"),
    ("JN", "women", "Quần jeans ống suông"),
    ("JN", "men", "Quần jeans relaxed"),
    ("DR", "women", "Đầm suông linen"),
    ("DR", "women", "Đầm sơ mi thắt eo"),
    ("DR", "women", "Đầm midi xếp ly"),
    ("DR", "women", "Đầm hai dây"),
    ("DR", "women", "Đầm cổ vuông"),
    ("DR", "women", "Đầm dệt kim ôm"),
    ("DR", "women", "Đầm wrap"),
    ("CV", "women", "Chân váy chữ A"),
    ("CV", "women", "Chân váy midi xếp ly"),
    ("CV", "women", "Chân váy bút chì"),
    ("CV", "women", "Chân váy denim"),
    ("CV", "women", "Chân váy linen dài"),
    ("CV", "women", "Chân váy quấn"),
    ("BZ", "men", "Áo blazer hai khuy"),
    ("BZ", "men", "Áo blazer linen"),
    ("BZ", "women", "Áo blazer dáng rộng"),
    ("BZ", "women", "Áo blazer cổ sam"),
    ("BZ", "unisex", "Áo blazer oversize"),
    ("BZ", "women", "Áo blazer croptop"),
    ("KN", "men", "Áo len cổ tròn"),
    ("KN", "men", "Áo len cổ lọ"),
    ("KN", "women", "Áo cardigan mỏng"),
    ("KN", "women", "Áo len gân"),
    ("KN", "unisex", "Áo len vặn thừng"),
    ("KN", "unisex", "Áo len cổ chữ V"),
    ("KN", "women", "Áo len dáng ngắn"),
    ("OT", "men", "Áo khoác bomber"),
    ("OT", "men", "Áo khoác kaki"),
    ("OT", "women", "Áo măng tô dáng dài"),
    ("OT", "women", "Áo khoác dạ ngắn"),
    ("OT", "unisex", "Áo khoác gió"),
    ("OT", "unisex", "Áo khoác denim"),
    ("OT", "men", "Áo khoác chần bông"),
    ("AC", "unisex", "Túi tote canvas"),
    ("AC", "unisex", "Thắt lưng da"),
    ("AC", "women", "Khăn lụa vuông"),
    ("AC", "unisex", "Mũ lưỡi trai"),
    ("AC", "women", "Túi đeo chéo da"),
    ("AC", "men", "Ví da gập"),
    ("AC", "unisex", "Tất cổ cao"),
)

FITS = ("slim", "regular", "relaxed")
FIT_VI = {"slim": "ôm vừa người", "regular": "suông", "relaxed": "rộng"}
OCCASIONS = ("work", "casual", "party", "everyday")
OCCASION_VI = {
    "work": "đi làm",
    "casual": "đi chơi",
    "party": "dự tiệc",
    "everyday": "mặc hằng ngày",
}
MATERIAL_VI = {
    "cotton": "cotton",
    "linen": "linen",
    "wool": "len",
    "denim": "denim",
    "leather": "da",
    "silk": "lụa",
}
# Material -> care guide entry and its short care line (rendered from authored text).
CARE = {
    "cotton": ("CARE-1", "Giặt máy chế độ nhẹ với nước lạnh, lộn trái khi giặt."),
    "linen": ("CARE-2", "Giặt tay hoặc giặt máy nhẹ, ủi khi vải còn hơi ẩm."),
    "wool": ("CARE-3", "Giặt tay với nước lạnh, phơi phẳng, không vắt xoắn."),
    "denim": ("CARE-4", "Lộn trái và giặt nước lạnh để hạn chế phai màu."),
    "leather": ("CARE-6", "Lau bằng khăn mềm hơi ẩm, không ngâm nước."),
    "silk": ("CARE-2", "Giặt tay nhẹ với nước lạnh, không vắt mạnh."),
}

COLORS: tuple[tuple[str, str], ...] = (
    ("BLK", "đen"),
    ("WHT", "trắng"),
    ("BEI", "be"),
    ("NAV", "xanh navy"),
    ("OLV", "xanh rêu"),
    ("BRN", "nâu"),
    ("GRY", "ghi"),
    ("ROS", "hồng đất"),
    ("CRM", "kem"),
    ("DEN", "xanh denim"),
)

DISCONTINUED_STYLE_COUNT = 2

# --- Size charts (cm) and fit bands -------------------------------------------------

# (gender, line) -> size -> (chest, waist, hip, length)
SIZE_CHARTS: dict[tuple[str, str], dict[str, tuple[int, int, int, int]]] = {
    ("men", "top"): {
        "S": (92, 78, 92, 70),
        "M": (96, 82, 96, 72),
        "L": (100, 86, 100, 74),
        "XL": (106, 92, 106, 76),
    },
    ("women", "top"): {
        "XS": (80, 62, 86, 58),
        "S": (84, 66, 90, 60),
        "M": (88, 70, 94, 62),
        "L": (92, 74, 98, 64),
        "XL": (98, 80, 104, 66),
    },
    ("unisex", "top"): {
        "S": (90, 76, 92, 68),
        "M": (95, 81, 97, 70),
        "L": (100, 86, 102, 72),
        "XL": (106, 92, 108, 74),
    },
    ("men", "bottom"): {
        "S": (0, 74, 92, 100),
        "M": (0, 78, 96, 102),
        "L": (0, 82, 100, 104),
        "XL": (0, 88, 106, 106),
    },
    ("women", "bottom"): {
        "XS": (0, 62, 86, 92),
        "S": (0, 66, 90, 94),
        "M": (0, 70, 94, 96),
        "L": (0, 74, 98, 98),
        "XL": (0, 80, 104, 100),
    },
    ("unisex", "bottom"): {
        "S": (0, 72, 92, 98),
        "M": (0, 77, 97, 100),
        "L": (0, 82, 102, 102),
        "XL": (0, 88, 108, 104),
    },
    ("men", "jeans"): {
        "29": (0, 74, 92, 102),
        "30": (0, 76, 94, 102),
        "31": (0, 79, 96, 104),
        "32": (0, 81, 98, 104),
        "34": (0, 86, 103, 106),
    },
    ("women", "jeans"): {
        "26": (0, 64, 88, 96),
        "27": (0, 66, 90, 96),
        "28": (0, 69, 93, 98),
        "29": (0, 71, 95, 98),
        "30": (0, 74, 98, 100),
    },
    ("women", "dress"): {
        "XS": (80, 62, 86, 100),
        "S": (84, 66, 90, 102),
        "M": (88, 70, 94, 104),
        "L": (92, 74, 98, 106),
        "XL": (98, 80, 104, 108),
    },
}

# (gender, line) -> size -> (height_min, height_max, weight_min, weight_max), inclusive
FIT_BANDS: dict[tuple[str, str], dict[str, tuple[int, int, int, int]]] = {
    ("men", "top"): {
        "S": (155, 167, 45, 57),
        "M": (163, 173, 55, 66),
        "L": (168, 178, 64, 75),
        "XL": (172, 188, 73, 90),
    },
    ("women", "top"): {
        "XS": (145, 155, 38, 45),
        "S": (150, 158, 43, 50),
        "M": (154, 163, 48, 56),
        "L": (158, 168, 54, 63),
        "XL": (162, 175, 61, 75),
    },
    ("unisex", "top"): {
        "S": (150, 163, 42, 55),
        "M": (158, 170, 52, 64),
        "L": (165, 177, 62, 74),
        "XL": (170, 188, 72, 90),
    },
    ("men", "bottom"): {
        "S": (155, 167, 45, 57),
        "M": (163, 173, 55, 66),
        "L": (168, 178, 64, 75),
        "XL": (172, 188, 73, 90),
    },
    ("women", "bottom"): {
        "XS": (145, 155, 38, 45),
        "S": (150, 158, 43, 50),
        "M": (154, 163, 48, 56),
        "L": (158, 168, 54, 63),
        "XL": (162, 175, 61, 75),
    },
    ("unisex", "bottom"): {
        "S": (150, 163, 42, 55),
        "M": (158, 170, 52, 64),
        "L": (165, 177, 62, 74),
        "XL": (170, 188, 72, 90),
    },
    ("men", "jeans"): {
        "29": (158, 168, 50, 58),
        "30": (162, 172, 56, 63),
        "31": (165, 175, 61, 68),
        "32": (168, 178, 66, 74),
        "34": (170, 188, 72, 88),
    },
    ("women", "jeans"): {
        "26": (148, 156, 40, 46),
        "27": (150, 159, 44, 49),
        "28": (153, 162, 47, 53),
        "29": (156, 166, 51, 58),
        "30": (159, 172, 56, 66),
    },
    ("women", "dress"): {
        "XS": (145, 155, 38, 45),
        "S": (150, 158, 43, 50),
        "M": (154, 163, 48, 56),
        "L": (158, 168, 54, 63),
        "XL": (162, 175, 61, 75),
    },
}

# --- Places, stores, shipping -------------------------------------------------------

WARDS: dict[str, tuple[str, ...]] = {
    "Hà Nội": ("Phường Hoàn Kiếm", "Phường Tây Hồ", "Phường Yên Nghĩa"),
    "TP. Hồ Chí Minh": ("Phường Sài Gòn", "Phường Bến Thành", "Phường Tân Định"),
    "Đà Nẵng": ("Phường Hải Châu",),
}
STREET_HEADS = ("Đường", "Phố")
STREET_WORDS_A = ("Lá", "Mây", "Sương", "Gió", "Nắng", "Cỏ", "Hoa", "Sóng")
STREET_WORDS_B = ("Bạc", "Biếc", "Mai", "Ngàn", "Thu", "Xanh", "Ngọc", "Chiều")

# Personal names are assembled from common Vietnamese name parts (surname, middle,
# given name). Owning the lists, instead of a faker library, keeps the dataset hash
# independent of a third-party release.
SURNAMES = (
    "Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ",
    "Võ", "Đặng", "Bùi", "Đỗ", "Hồ", "Ngô", "Dương", "Lý",
)  # fmt: skip
FEMALE_MIDDLE = ("Thị", "Ngọc", "Thu", "Minh", "Thanh", "Bảo", "Khánh")
MALE_MIDDLE = ("Văn", "Minh", "Đức", "Quang", "Hữu", "Thanh", "Gia")
FEMALE_GIVEN = (
    "Anh", "Châu", "Diệp", "Giang", "Hà", "Hân", "Hạnh", "Hương",
    "Lan", "Linh", "Mai", "My", "Ngân", "Nhi", "Như", "Oanh",
    "Phương", "Quyên", "Thảo", "Trang", "Trâm", "Uyên", "Vy", "Yến",
)  # fmt: skip
MALE_GIVEN = (
    "An", "Bảo", "Cường", "Dũng", "Duy", "Hải", "Hiếu", "Hoàng",
    "Huy", "Khang", "Khoa", "Long", "Nam", "Nghĩa", "Phát", "Phong",
    "Phúc", "Quân", "Sơn", "Tài", "Thắng", "Toàn", "Trung", "Tuấn",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Location:
    code: str
    name: str
    kind: str  # store | warehouse
    city: str
    ward: str
    street: str
    phone: str
    hours: str | None


LOCATIONS: tuple[Location, ...] = (
    Location(
        "HN01",
        "Lanh Studio Hoàn Kiếm",
        "store",
        "Hà Nội",
        "Phường Hoàn Kiếm",
        "Số 12 Phố Lá Bạc",
        "0100000101",
        "09:00-21:30",
    ),
    Location(
        "HCM01",
        "Lanh Studio Bến Thành",
        "store",
        "TP. Hồ Chí Minh",
        "Phường Bến Thành",
        "Số 48 Đường Mây Biếc",
        "0100000102",
        "09:00-22:00",
    ),
    Location(
        "DN01",
        "Lanh Studio Hải Châu",
        "store",
        "Đà Nẵng",
        "Phường Hải Châu",
        "Số 7 Đường Sóng Ngọc",
        "0100000103",
        "09:00-21:00",
    ),
    Location(
        "ONLINE_WH",
        "Kho online",
        "warehouse",
        "TP. Hồ Chí Minh",
        "Phường Tân Định",
        "Số 3 Đường Cỏ Xanh",
        "0100000104",
        None,
    ),
)
ONLINE_WH = "ONLINE_WH"
# A store with zero stock for a whole category (deliberate oddity).
EMPTY_CATEGORY_AT_STORE = ("DN01", "BZ")


@dataclass(frozen=True, slots=True)
class ShippingRule:
    rule_id: str
    city: str  # "*" = any other city
    method: str  # standard | express | store_pickup
    fee_vnd: int
    lead_min_days: int
    lead_max_days: int


SHIPPING_RULES: tuple[ShippingRule, ...] = (
    ShippingRule("SHR-HN-STD", "Hà Nội", "standard", 25_000, 1, 2),
    ShippingRule("SHR-HN-EXP", "Hà Nội", "express", 45_000, 0, 1),
    ShippingRule("SHR-HN-PICK", "Hà Nội", "store_pickup", 0, 1, 2),
    ShippingRule("SHR-HCM-STD", "TP. Hồ Chí Minh", "standard", 20_000, 1, 2),
    ShippingRule("SHR-HCM-EXP", "TP. Hồ Chí Minh", "express", 40_000, 0, 1),
    ShippingRule("SHR-HCM-PICK", "TP. Hồ Chí Minh", "store_pickup", 0, 0, 1),
    ShippingRule("SHR-DN-STD", "Đà Nẵng", "standard", 25_000, 1, 3),
    ShippingRule("SHR-DN-PICK", "Đà Nẵng", "store_pickup", 0, 1, 2),
    ShippingRule("SHR-ANY-STD", "*", "standard", 35_000, 3, 5),
)
CARRIERS = ("Lanh Express", "Partner Post")
STORE_FOR_CITY = {loc.city: loc.code for loc in LOCATIONS if loc.kind == "store"}

# --- Promotions (Vietnam-local dates, half-open [from, to)) -------------------------


@dataclass(frozen=True, slots=True)
class PromotionSpec:
    promo_id: str
    label: str
    rule_type: str
    value: int
    scope_kind: str
    scope_values: tuple[str, ...]
    valid_from: date
    valid_to: date | None
    stacking: str
    priority: int = 0
    min_qty: int = 1
    customer_tier: str | None = None


PROMOTIONS: tuple[PromotionSpec, ...] = (
    PromotionSpec(
        "P-AUTUMN25",
        "Thu sang giảm 20%",
        "percent",
        20,
        "category",
        ("KN", "OT"),
        date(2025, 9, 15),
        date(2025, 11, 1),
        "exclusive",
        10,
    ),
    PromotionSpec(
        "P-TET26",
        "Tết giảm 15% toàn bộ",
        "percent",
        15,
        "all",
        (),
        date(2026, 1, 20),
        date(2026, 2, 20),
        "exclusive",
        5,
    ),
    PromotionSpec(
        "P-SUMMER26",
        "Hè rực rỡ giảm 30% đầm và chân váy",
        "percent",
        30,
        "category",
        ("DR", "CV"),
        date(2026, 6, 1),
        date(2026, 8, 1),
        "exclusive",
        10,
    ),
    PromotionSpec(
        "P-1111",
        "Ngày đôi 11.11 giảm 25% quần",
        "percent",
        25,
        "category",
        ("QT", "JN"),
        date(2026, 11, 8),
        date(2026, 11, 12),
        "exclusive",
        10,
    ),
    PromotionSpec(
        "P-WINTER26",
        "Đông ấm giảm 20% len và áo khoác",
        "percent",
        20,
        "category",
        ("KN", "OT"),
        date(2026, 11, 1),
        date(2026, 12, 15),
        "exclusive",
        10,
    ),
    PromotionSpec(
        "P-KNIT10",
        "Áo len giảm 10%",
        "percent",
        10,
        "category",
        ("KN",),
        date(2026, 11, 10),
        date(2026, 12, 1),
        "exclusive",
        5,
    ),
    PromotionSpec(
        "P-BLAZER150",
        "Giảm 150.000đ áo blazer",
        "fixed",
        150_000,
        "category",
        ("BZ",),
        date(2026, 11, 15),
        date(2026, 11, 21),
        "exclusive",
        10,
    ),
    PromotionSpec(
        "P-POLO2",
        "Mua 2 áo polo giảm 10%",
        "bundle",
        10,
        "category",
        ("PL",),
        date(2026, 10, 1),
        date(2027, 1, 1),
        "exclusive",
        1,
        min_qty=2,
    ),
    PromotionSpec(
        "P-TIER-SILVER",
        "Ưu đãi hạng Bạc",
        "tier",
        5,
        "all",
        (),
        PRICE_EPOCH,
        None,
        "stackable",
        0,
        customer_tier="silver",
    ),
    PromotionSpec(
        "P-TIER-GOLD",
        "Ưu đãi hạng Vàng",
        "tier",
        10,
        "all",
        (),
        PRICE_EPOCH,
        None,
        "stackable",
        0,
        customer_tier="gold",
    ),
)

# --- Fixture orders on the returns policy boundary (r1 -> r2 on 2026-10-01) --------


@dataclass(frozen=True, slots=True)
class FixtureOrder:
    order_id: str
    purpose: str
    placed: datetime
    delivered: datetime | None
    category: str  # first active style of this category is ordered


FIXTURE_CUSTOMER_ID = "C00007"
FIXTURE_ORDERS: tuple[FixtureOrder, ...] = (
    FixtureOrder(
        "LS-90001",
        "returns r1: placed 23:59 on the eve of r2",
        vn_datetime(date(2026, 9, 30), time(23, 59)),
        vn_datetime(date(2026, 10, 3), time(15, 0)),
        "SM",
    ),
    FixtureOrder(
        "LS-90002",
        "returns r2: placed on the first day of r2",
        vn_datetime(date(2026, 10, 1), time(0, 10)),
        vn_datetime(date(2026, 10, 4), time(11, 0)),
        "QT",
    ),
    FixtureOrder(
        "LS-90003",
        "not yet delivered",
        vn_datetime(date(2026, 11, 18), time(10, 0)),
        None,
        "PL",
    ),
    FixtureOrder(
        "LS-90004",
        "sale item under r2 (P-1111), return ineligible",
        vn_datetime(date(2026, 11, 9), time(20, 30)),
        vn_datetime(date(2026, 11, 12), time(14, 0)),
        "JN",
    ),
)
FIXTURE_EXPECTED_RETURNS_REVISION = {
    "LS-90001": 1,
    "LS-90002": 2,
    "LS-90003": 2,
    "LS-90004": 2,
}
# At AS_OF both boundary fixtures are past both windows, so the revision only shows
# with an injected clock. On this Vietnam-local date LS-90001 (r1) is still inside
# its window and LS-90002 (r2) is already outside it; Phase 3 window tests use it.
FIXTURE_REVISION_CLOCK = date(2026, 10, 20)
