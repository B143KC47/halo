"""TRACE-Factory v5 Photoreal PBR Asset, Surface Texture & 2K HDRI Catalog, Partitioner, and Fail-Closed Validator.

Implements the locked 70/15/15 physical-object `family_id` zero-overlap asset firewall (#141):
  - 60 curated CC0-1.0 / CC-BY-4.0 textured PBR glTF/GLB hero assets (42 train / 9 val / 9 sealed_test)
    spanning >= 15 distinct everyday tabletop categories with truthful descriptive natural referents and
    intrinsic-front metadata.
  - 40 split-disjoint PBR clutter props (28 train / 6 val / 6 sealed_test) whose `category_noun` set is
    strictly disjoint from all hero `category_noun`s.
  - 20 split-disjoint Poly Haven CC0-1.0 2K PBR surface texture sets (14 train / 3 val / 3 sealed_test).
  - 40 Poly Haven CC0-1.0 2K HDRIs (28 train / 6 val / 6 sealed_test; ~80% indoor / ~20% outdoor).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

PartitionName = Literal["train", "val", "sealed_test"]
AssetRole = Literal["hero", "clutter"]
AssetSource = Literal["polyhaven", "gso_hf"]
EnvironmentKind = Literal["indoor", "outdoor"]
SurfaceTextureRole = Literal["desk_wood", "wall_plaster", "floor", "cardboard", "fabric"]

PERMISSIVE_V5_LICENSES: frozenset[str] = frozenset({"CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0"})

PARTITIONS: tuple[PartitionName, ...] = ("train", "val", "sealed_test")
# Dec 3 P0 Asset Pack (#141): 60 Heroes (42/9/9), 40 Clutter (28/6/6), 20 Poly Haven 2K Surfaces (14/3/3), 40 HDRIs.
HERO_PARTITION_QUOTAS: dict[PartitionName, int] = {"train": 42, "val": 9, "sealed_test": 9}
CLUTTER_PARTITION_QUOTAS: dict[PartitionName, int] = {"train": 28, "val": 6, "sealed_test": 6}
SURFACE_TEXTURE_PARTITION_QUOTAS: dict[PartitionName, int] = {"train": 14, "val": 3, "sealed_test": 3}
HDRI_PARTITION_QUOTAS: dict[PartitionName, int] = {"train": 28, "val": 6, "sealed_test": 6}
HDRI_INDOOR_QUOTAS: dict[PartitionName, int] = {"train": 22, "val": 5, "sealed_test": 5}
HDRI_OUTDOOR_QUOTAS: dict[PartitionName, int] = {"train": 6, "val": 1, "sealed_test": 1}

MIN_HERO_DISTINCT_CATEGORIES = 15
# Canonical asset split seed (#156): NEVER tie asset partitioning to render/shard seeds!
ASSET_PARTITION_SEED = 42
# Dec 4 Pilot aligned budget (#141/#151): <= 24,999 scene tris -> Hero <= 3,000 / Landmark <= 1,400 / Clutter <= 1,000,
# and raw ingest cap <= 25,000 source tris so moderate-poly engine/ scans never need destructive >6x decimation!
MAX_HERO_TRI_COUNT = 3_000
MAX_INGEST_SOURCE_TRIS = 25_000
MAX_TABLETOP_HERO_EXTENT_M = 0.42
MAX_TABLETOP_CLUTTER_EXTENT_M = 0.40
MIN_TABLETOP_EXTENT_M = 0.025
DEFAULT_V5_ASSET_ROOT = "/mnt/halo/assets/v5"
ALLOWLISTED_SHARED_PLANES: tuple[str, ...] = ("support_desk_plane", "table_plane")

# Strictly split-disjoint Poly Haven CC0 2K PBR surface texture sets: 20 independent families (14 train / 3 val / 3 sealed_test).
# Physical capture dimensions honored from Poly Haven metadata (`walnut_veneer=1.8m`, `beige_wall_001=3.0m`, `interior_tiles=1.9m`).
SURFACE_TEXTURE_SLUGS_BY_PARTITION: dict[
    PartitionName, dict[SurfaceTextureRole, tuple[tuple[str, str, tuple[float, float]], ...]]
] = {
    "train": {
        "desk_wood": (
            ("oak_veneer_01", "oak_veneer", (1.80, 1.80)),
            ("wood_table_001", "wood_table_001", (1.80, 1.80)),
            ("fine_grained_wood", "fine_grained_wood", (1.50, 1.50)),
            ("wood_planks", "wood_planks", (2.00, 2.00)),
            ("kitchen_wood", "kitchen_wood", (1.80, 1.80)),
        ),
        "wall_plaster": (
            ("white_plaster_02", "white_plaster", (2.50, 2.50)),
            ("plastered_wall", "plastered_wall", (2.50, 2.50)),
            ("painted_plaster_wall", "painted_plaster_wall", (2.50, 2.50)),
            ("beige_wall_002", "beige_wall_002", (3.00, 3.00)),
            ("concrete_wall_008", "concrete_wall_008", (2.50, 2.50)),
        ),
        "floor": (
            ("laminate_floor_02", "laminate_floor_02", (1.80, 1.80)),
            ("wood_floor_deck", "wood_floor_deck", (2.00, 2.00)),
            ("herringbone_parquet", "herringbone_parquet", (1.80, 1.80)),
            ("floor_tiles_06", "floor_tiles_06", (1.80, 1.80)),
        ),
    },
    "val": {
        "desk_wood": (("walnut_veneer", "walnut_veneer", (1.80, 1.80)),),
        "wall_plaster": (("beige_wall_001", "beige_wall_001", (3.00, 3.00)),),
        "floor": (("interior_tiles", "interior_tiles", (1.90, 1.90)),),
    },
    "sealed_test": {
        "desk_wood": (("dark_wood", "dark_wood", (1.80, 1.80)),),
        "wall_plaster": (("rough_plaster_03", "rough_plaster", (2.50, 2.50)),),
        "floor": (("laminate_floor_03", "laminate_floor_03", (1.80, 1.80)),),
    },
}

# Partition-locked backup Poly Haven 2K surface texture slugs (zero cross-split family overlap with primaries!).
SURFACE_TEXTURE_BACKUPS_BY_PARTITION: dict[
    PartitionName, dict[SurfaceTextureRole, tuple[tuple[str, str, tuple[float, float]], ...]]
] = {
    "train": {
        "desk_wood": (("rosewood_veneer1", "rosewood_veneer", (1.80, 1.80)),),
        "wall_plaster": (("yellow_plaster", "yellow_plaster", (2.50, 2.50)),),
        "floor": (("old_wood_floor", "old_wood_floor", (1.80, 1.80)),),
    },
    "val": {
        "desk_wood": (("plywood", "plywood", (1.80, 1.80)),),
        "wall_plaster": (("plaster_grey_04", "plaster_grey", (2.50, 2.50)),),
        "floor": (("wood_floor", "wood_floor", (1.80, 1.80)),),
    },
    "sealed_test": {
        "desk_wood": (("wood_cabinet_worn_long", "wood_cabinet_worn", (2.00, 2.00)),),
        "wall_plaster": (("plastered_wall_02", "plastered_wall_02", (2.50, 2.50)),),
        "floor": (("tiled_floor_001", "tiled_floor_001", (1.80, 1.80)),),
    },
}

# Public benchmark SKU/item denylist (YCB-V / T-LESS exact retail overlap hygiene).
BENCHMARK_DENYLIST_TOKENS: frozenset[str] = frozenset(
    {
        "cheez_it",
        "cheezit",
        "master_chef",
        "cracker_box",
        "sugar_box",
        "domino_sugar",
        "tomato_soup_can",
        "campbell",
        "mustard_bottle",
        "frenchs_mustard",
        "tuna_fish_can",
        "starkist",
        "jell_o",
        "jello",
        "pudding_box",
        "gelatin_box",
        "potted_meat",
        "spam_can",
        "bleach_cleanser",
        "soft_scrub",
        "windex",
        "pringles",
        "rubiks_cube",
        "tless_obj",
    }
)

# P0 quarantined scale-outlier assets banned across heroes, clutter, AND backups!
BANNED_TABLETOP_TOKENS: frozenset[str] = frozenset(
    {
        "payphone",
        "pay_phone",
        "phone_booth",
        "telephone_booth",
        "boombox",
        "boom_box",
        "jerrycan",
        "jerry_can",
        "fuel_can",
        "gas_can",
        "petrol",
        "oilcan",
        "oil_can",
        "oilkanister",
        "milk_churn",
        "milk_can",
        "metal_jug",
        "churn",
        "candlestick",
        "candelabra",
        "candle_holder",
        "tall_candle",
        # Empirical quarantine (#150/#151): 47.6k-tri 17,910-UV-seam-boundary scan tears under Pilot decimation budget
        "black_decker_stainless_steel_toaster",
        "toaster_4_slice",
        # P0.5 study-desk realism (#192/#201): ban footwear (boots/shoes/sneakers/sandals/flip-flops) from tabletops!
        "boot",
        "bootie",
        "shoe",
        "sneaker",
        "trainer",
        "sandal",
        "slipper",
        "heel",
        "loafer",
        "clog",
        "footwear",
        "cleat",
        "chukka",
        "hikerfish",
        "moccasin",
        "oxford",
        "pump",
        "wedge",
        "sperry",
        "reebok",
        "timberland",
        "nike",
        "adidas",
        "ugg",
        "teva",
        "crocs",
        "birkenstock",
        "flipflop",
        "flip_flop",
        "flipflops",
        "reef_braided_cushion",
        # P1 study-desk label & realism hygiene (#224): ban retail boxes, pet bowls, dollhouse/toys, waste baskets, misfits!
        "diaper",
        "pail",
        "refill",
        "headset",
        "razer",
        "hyperx",
        "dollhouse",
        "dog_bowl",
        "cat_bowl",
        "pet_bowl",
        "double_dish",
        "waste_basket",
        "ammo_box",
        "milk_carton",
        "juice_carton",
        "egg_carton",
        "carton",
        "retail_box",
        "packaging",
        "gift_box",
        "shipping_box",
        "cereal_box",
        "shoebox",
        "shoe_box",
        "carrot_cake",
        "dish_towel",
        "dishtowel",
        "curl_cream",
        "snack_catcher",
        "treat_dispenser",
        "foobler",
        "bubblemint",
        "balancing_cactus",
        "blender_jar",
        "travel_mate",
        "pliers",
        # P1.5 strict non-desk / footwear / toy / retail-cartridge / media / pill bans (#224b):
        "fg",
        "trx",
        "soccer",
        "football",
        "tory_burch",
        "dragon_w",
        "cartridge",
        "cartridges",
        "ink",
        "toner",
        "office_depot",
        "spiderman",
        "nickelodeon",
        "turtles",
        "mattel",
        "melissa",
        "doug",
        "crayola",
        "lego",
        "dvd",
        "blu_ray",
        "ultraviolet",
        "glucosamine",
        "vitamin",
        "same_200",
        "rattle",
        "lacing_sheep",
        "action_figure",
        "card_game",
        "board_game",
        "playset",
        "doll",
        "remanufactured",
        "just_for_men",
        "shampoo",
        "haircolor",
        "hasbro",
        "monopoly",
        "kotex",
        "mascara",
        "perricone",
        "supplement",
        "supplements",
        "lotion",
        "xylitol",
        "glucan",
        "dophilus",
        "omega",
        "bedroom",
        "dining_room",
        "grandmother",
        "steak_set",
        "venetian",
        "sequin",
        "bahama",
        "santa_cruz",
        "thomas_friends",
        "pokemon",
        "pokmon",
        "mario",
        "wii",
        "nintendo",
        "cookie",
        "candy",
        "chocolate",
        "nesquik",
        "nestl",
        "nestle",
        "girl_scouts",
        "crunch",
        "nescafe",
        "nattomax",
        "baseball",
        "triceratops",
        "dinosaur",
        "spectacles",
        "eyeglasses",
        "gtx",
        "ghost_6",
        "cascadia",
        "glycerin",
        "adrenaline",
        "ravenna",
        "purecadence",
        "pureconnect",
        "pureflow",
        "asics",
        "tieks",
        "ballet",
        "wingtip",
        "size_50",
        "size_70",
        "size_80",
    }
)

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SLUG_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]+")

# Architectural, landscape, full-size vehicle, or giant furniture keywords excluded from tabletop object pools.
_EXCLUDED_TABLETOP_TOKENS: frozenset[str] = frozenset(
    {
        "architecture",
        "building",
        "house",
        "ruin",
        "wall",
        "fence",
        "gate",
        "door",
        "window",
        "roof",
        "stair",
        "pillar",
        "column",
        "bridge",
        "road",
        "sidewalk",
        "terrain",
        "cliff",
        "boulder",
        "rock",
        "tree",
        "bush",
        "shrub",
        "grass",
        "moss",
        "log",
        "stump",
        "trunk",
        "lamppost",
        "street_lamp",
        "streetlight",
        "hanging",
        "ceiling",
        "chandelier",
        "socket",
        "bench",
        "table",
        "desk",
        "bed",
        "sofa",
        "couch",
        "wardrobe",
        "cabinet",
        "bookshelf",
        "shelf",
        "dresser",
        "cupboard",
        "sideboard",
        "barrel",
        "pallet",
        "dumpster",
        "fridge",
        "refrigerator",
        "bathtub",
        "toilet",
        "sink",
        "fireplace",
        "tent",
        "forklift",
        "car",
        "van",
        "bus",
        "tractor",
        "bicycle",
        "motorcycle",
        "boat",
        "signpost",
        "gravestone",
        "tombstone",
        "shed",
        "gazebo",
        "well",
        "fountain",
    }
)

_GENERIC_GSO_STEMS: frozenset[str] = frozenset({"model", "mesh", "scene", "object", "textured", "asset"})
_GENERIC_GSO_DIRS: frozenset[str] = frozenset(
    {"meshes", "models", "glb", "glbs", "assets", "data", "engine", "objects", "."}
)

# Unverified material/geometry adjectives that MUST NOT be guessed onto a mesh without asset-specific metadata proof.
UNVERIFIED_MATERIAL_ADJECTIVES: frozenset[str] = frozenset(
    {
        "glass",
        "crystal",
        "chrome",
        "silver",
        "brass",
        "copper",
        "gold",
        "ceramic",
        "porcelain",
        "stoneware",
        "terracotta",
        "wooden",
        "wood",
        "steel",
        "metal",
        "iron",
        "canvas",
        "leather",
        "wax",
        "wicker",
        "glazed",
        "insulated",
        "tall",
    }
)

# 26 everyday tabletop hero categories (>= 15 distinct required) spanning Poly Haven CC0 + GSO CC-BY-4.0.
# Referents use verified/neutral category phrases without unverified material or geometry adjectives.
HERO_CATEGORY_SPECS: tuple[dict[str, Any], ...] = (
    {
        "category_noun": "mug",
        "keywords": ("mug", "coffee_cup", "teacup", "cup_ceramic", "goblet", "goblets"),
        "extents_m": (0.10, 0.10, 0.11),
        "has_intrinsic_front": False,
        "referents": ("coffee mug", "drinking mug", "tabletop mug"),
    },
    {
        "category_noun": "bottle",
        "keywords": ("bottle", "flask", "thermos", "canteen"),
        "extents_m": (0.09, 0.09, 0.22),
        "has_intrinsic_front": False,
        "referents": ("tabletop bottle", "water bottle", "drinking bottle"),
    },
    {
        "category_noun": "kettle",
        "keywords": ("kettle", "electric_kettle", "tea_kettle"),
        "extents_m": (0.20, 0.16, 0.21),
        "has_intrinsic_front": True,
        "referents": ("kitchen kettle", "pouring kettle", "tabletop kettle"),
    },
    {
        "category_noun": "teapot",
        "keywords": ("teapot", "tea_pot", "tea_set"),
        "extents_m": (0.20, 0.15, 0.16),
        "has_intrinsic_front": True,
        "referents": ("tabletop teapot", "pouring teapot", "lidded teapot"),
    },
    {
        "category_noun": "lantern",
        "keywords": ("lantern", "oil_lamp", "brass_lantern"),
        "extents_m": (0.14, 0.14, 0.26),
        "has_intrinsic_front": False,
        "referents": ("carrying lantern", "camping lantern", "tabletop lantern"),
    },
    {
        "category_noun": "lamp",
        "keywords": ("desk_lamp", "table_lamp", "bankers_lamp", "lamp"),
        "extents_m": (0.18, 0.18, 0.34),
        "has_intrinsic_front": True,
        "referents": ("desk lamp", "table lamp", "study lamp"),
    },
    {
        "category_noun": "camera",
        "keywords": ("camera", "dslr", "polaroid", "webcam"),
        "extents_m": (0.14, 0.11, 0.10),
        "has_intrinsic_front": True,
        "referents": ("tabletop camera", "compact camera", "still camera"),
    },
    {
        "category_noun": "clock",
        "keywords": ("alarm_clock", "desk_clock", "clock", "timer", "pocket_watch", "wrist_watch"),
        "extents_m": (0.12, 0.07, 0.14),
        "has_intrinsic_front": True,
        "referents": ("alarm clock", "desk clock", "tabletop clock"),
    },
    {
        "category_noun": "radio",
        "keywords": ("radio", "table_radio", "gramophone", "transistor_radio", "television_02"),
        "extents_m": (0.24, 0.12, 0.16),
        "has_intrinsic_front": True,
        "referents": ("tabletop radio", "desk radio", "portable radio"),
    },
    {
        "category_noun": "telephone",
        "keywords": ("telephone", "rotary_phone", "phone"),
        "extents_m": (0.20, 0.18, 0.14),
        "has_intrinsic_front": True,
        "referents": ("desk telephone", "tabletop telephone", "desk phone"),
    },
    {
        "category_noun": "speaker",
        "keywords": ("speaker", "bluetooth_speaker", "wireless_speaker", "soundbar", "megaphone"),
        "extents_m": (0.12, 0.12, 0.22),
        "has_intrinsic_front": True,
        "referents": ("portable speaker", "wireless speaker", "desk speaker"),
    },
    {
        "category_noun": "backpack",
        "keywords": ("backpack", "rucksack", "schoolbag", "satchel"),
        "extents_m": (0.28, 0.19, 0.36),
        "has_intrinsic_front": True,
        "referents": ("everyday backpack", "travel backpack", "compact backpack"),
    },
    {
        "category_noun": "stapler",
        "keywords": ("stapler", "hole_punch"),
        "extents_m": (0.15, 0.06, 0.08),
        "has_intrinsic_front": True,
        "referents": ("desk stapler", "office stapler", "desktop stapler"),
    },
    {
        "category_noun": "toaster",
        "keywords": ("toaster", "bread_toaster"),
        "extents_m": (0.26, 0.17, 0.19),
        "has_intrinsic_front": True,
        "referents": ("countertop toaster", "kitchen toaster", "tabletop toaster"),
    },
    {
        "category_noun": "pitcher",
        "keywords": ("pitcher", "jug", "carafe", "watering_can"),
        "extents_m": (0.16, 0.14, 0.22),
        "has_intrinsic_front": True,
        "referents": ("pouring pitcher", "serving jug", "tabletop pitcher"),
    },
    {
        "category_noun": "bowl",
        "keywords": (
            "bowl",
            "salad_bowl",
            "mixing_bowl",
            "ceramic_bowl",
            "ramekin",
            "flower_pot",
            "orchid_pot",
            "garden_pot",
            "electric_pot",
            "ecoforms_pot",
        ),
        "extents_m": (0.18, 0.18, 0.09),
        "has_intrinsic_front": False,
        "referents": ("tabletop bowl", "serving bowl", "mixing bowl"),
    },
    {
        "category_noun": "headphones",
        "keywords": ("headphone", "earphone"),
        "extents_m": (0.18, 0.16, 0.20),
        "has_intrinsic_front": True,
        "referents": ("headphones", "tabletop headphones", "over-ear headphones"),
    },
    {
        "category_noun": "plant",
        "keywords": (
            "houseplant",
            "potted_plant",
            "potted_tree",
            "succulent",
            "fern",
            "bonsai",
            "foliage",
            "potted_cactus",
            "potted_fern",
            "potted_succulent",
        ),
        "exclude_tokens": (
            "saucer",
            "container",
            "plant_pot",
            "planter",
            "dish",
            "tray",
            "stand",
            "base",
            "seed",
            "packet",
            "box",
            "balancing",
            "food",
            "fertilizer",
        ),
        "extents_m": (0.18, 0.18, 0.28),
        "has_intrinsic_front": False,
        "referents": ("potted plant",),
    },
    {
        "category_noun": "toolbox",
        "keywords": ("toolbox", "tool_box", "lunchbox", "lunch_bag", "lunch_cooler", "first_aid"),
        "extents_m": (0.30, 0.18, 0.18),
        "has_intrinsic_front": True,
        "referents": ("carry toolbox", "utility toolbox", "storage toolbox"),
    },
    {
        "category_noun": "spray_bottle",
        "keywords": ("spray", "detergent", "dispenser", "soap_pump"),
        "extents_m": (0.10, 0.09, 0.23),
        "has_intrinsic_front": True,
        "referents": ("spray bottle", "cleaning dispenser", "pump bottle"),
    },
    {
        "category_noun": "coffee_grinder",
        "keywords": (
            "grinder",
            "coffee_maker",
            "coffeemaker",
            "espresso",
            "milk_frother",
            "frother",
            "blender",
            "mixer",
            "pressure_cooker",
        ),
        "extents_m": (0.14, 0.14, 0.24),
        "has_intrinsic_front": True,
        "referents": ("coffee grinder", "countertop grinder", "coffee mill"),
    },
    {
        "category_noun": "toy_vehicle",
        "keywords": ("toy_truck", "toy_car", "toy_bus", "toy_train", "toy_tractor"),
        "extents_m": (0.14, 0.24, 0.13),
        "has_intrinsic_front": True,
        "referents": ("toy truck", "toy vehicle", "wheeled toy"),
    },
    {
        "category_noun": "globe",
        "keywords": ("globe", "orrery", "armillary"),
        "extents_m": (0.20, 0.20, 0.28),
        "has_intrinsic_front": False,
        "referents": ("desk globe", "world globe", "tabletop globe"),
    },
    {
        "category_noun": "helmet",
        "keywords": ("helmet", "hardhat", "hard_hat", "fishermans_hat", "handmade_hat", "trends_hat"),
        "extents_m": (0.22, 0.26, 0.18),
        "has_intrinsic_front": True,
        "referents": ("safety helmet", "protective helmet", "tabletop helmet"),
    },
    {
        "category_noun": "pan",
        "keywords": (
            "frying_pan",
            "fry_pan",
            "frypan",
            "cake_pan",
            "skillet",
            "saucepan",
            "cooking_pot",
            "dutch_oven",
            "pot_enamel",
            "brass_pot",
            "ceramic_pot",
        ),
        "extents_m": (0.24, 0.34, 0.10),
        "has_intrinsic_front": True,
        "referents": ("cooking skillet", "cooking pan", "countertop saucepan"),
    },
    {
        "category_noun": "trophy",
        "keywords": (
            "trophy",
            "bust",
            "statuette",
            "statue",
            "figurine",
            "android_figure",
            "wooden_elephant",
            "chess",
            "school_bell",
            "lambis_shell",
        ),
        "exclude_tokens": ("gothic",),
        "extents_m": (0.14, 0.14, 0.26),
        "has_intrinsic_front": True,
        "referents": ("desk figurine", "tabletop trophy", "tabletop statuette"),
    },
    {
        "category_noun": "flashlight",
        "keywords": (
            "flashlight",
            "signal_flashlight",
            "small_plastic_torch",
            "pastic_torch_6v",
            "portable_searchlight",
            "vintage_lighter",
        ),
        "extents_m": (0.08, 0.22, 0.08),
        "has_intrinsic_front": True,
        "referents": ("flashlight", "handheld flashlight", "utility flashlight"),
    },
    {
        "category_noun": "desk_organizer",
        "keywords": ("file_sorter", "bookend", "utensil_holder", "drawer_store", "storage_bin", "fabric_cube"),
        "extents_m": (0.22, 0.18, 0.18),
        "has_intrinsic_front": True,
        "referents": ("desk organizer", "storage organizer", "tabletop organizer"),
    },
    {
        "category_noun": "optical_instrument",
        "keywords": (
            "binoculars",
            "microscope",
            "magnifying_glass",
            "filmstrip_projector",
            "multimeter",
            "seadogs_compass",
            "bunsen_burner",
        ),
        "extents_m": (0.18, 0.18, 0.22),
        "has_intrinsic_front": True,
        "referents": ("desk instrument", "tabletop instrument", "optical instrument"),
    },
    {
        "category_noun": "portable_drive",
        "keywords": (
            "wireless_router",
            "portable_drive",
            "backup_plus",
            "central_shared_storage",
            "tablet",
            "lenovo_yoga",
            "hair_dryer",
        ),
        "exclude_tokens": ("cable", "armband", "mount", "cover"),
        "extents_m": (0.16, 0.14, 0.06),
        "has_intrinsic_front": True,
        "referents": ("external hard drive", "desk device", "wireless router"),
    },
    {
        "category_noun": "produce",
        "keywords": (
            "food_apple",
            "food_avocado",
            "food_kiwi",
            "food_lime",
            "food_pears",
            "food_pomegranate",
            "lemon",
            "croissant",
            "sweet_potato",
            "yellow_onion",
        ),
        "exclude_tokens": ("squeezer", "iced_tea", "flavor", "flavored", "candy", "soda", "brisk"),
        "extents_m": (0.10, 0.10, 0.10),
        "has_intrinsic_front": False,
        "referents": ("fruit", "apple", "pear"),
    },
)

# 14 strictly disjoint clutter categories (ZERO overlap with HERO_CATEGORY_SPECS category_nouns!).
CLUTTER_CATEGORY_SPECS: tuple[dict[str, Any], ...] = (
    {
        "category_noun": "book",
        "keywords": ("book", "dictionary", "encyclopedia", "novel"),
        "extents_m": (0.18, 0.24, 0.045),
        "referents": ("hardcover book", "reference book", "reading book"),
    },
    {
        "category_noun": "notebook",
        "keywords": ("notebook", "notepad", "journal", "diary", "clipboard"),
        "extents_m": (0.16, 0.22, 0.025),
        "referents": ("desk notebook", "desk notepad", "pocket journal"),
    },
    {
        "category_noun": "candle",
        "keywords": ("pillar_candle", "jar_candle", "tealight", "candle"),
        "extents_m": (0.08, 0.08, 0.10),
        "referents": ("pillar candle", "tabletop candle", "table candle"),
    },
    {
        "category_noun": "tray",
        "keywords": ("tray", "platter", "dish", "saucer", "plant_saucer"),
        "extents_m": (0.28, 0.20, 0.04),
        "referents": ("tray", "saucer", "desk tray"),
    },
    {
        "category_noun": "vase",
        "keywords": ("vase", "urn", "amphora", "planter", "plant_container", "plant_pot"),
        "extents_m": (0.12, 0.12, 0.24),
        "referents": ("vase", "planter pot", "tabletop vase"),
    },
    {
        "category_noun": "picture_frame",
        "keywords": ("picture_frame", "photo_frame", "frame"),
        "extents_m": (0.18, 0.06, 0.22),
        "referents": ("picture frame", "photo frame", "portrait frame"),
    },
    {
        "category_noun": "jar",
        "keywords": ("jar", "canister", "tin", "mason_jar"),
        "extents_m": (0.10, 0.10, 0.15),
        "referents": ("storage jar", "pantry canister", "kitchen jar"),
    },
    {
        "category_noun": "basket",
        "keywords": ("basket", "hamper", "wicker", "crate"),
        "extents_m": (0.26, 0.20, 0.14),
        "referents": ("storage basket", "organizer basket", "utility basket"),
    },
    {
        "category_noun": "plate",
        "keywords": ("plate", "coaster", "chopping_board", "cutting_board"),
        "extents_m": (0.22, 0.22, 0.025),
        "referents": ("dinner plate", "cutting board", "tabletop plate"),
    },
    {
        "category_noun": "keyboard",
        "keywords": ("keyboard", "calculator", "computer_mouse", "gamepad", "remote"),
        "extents_m": (0.36, 0.14, 0.03),
        "referents": ("desk keyboard", "desktop accessory", "tabletop keypad"),
    },
    {
        "category_noun": "tape_dispenser",
        "keywords": ("tape", "scissors", "ruler", "pencil", "pen_holder", "eraser"),
        "extents_m": (0.13, 0.07, 0.08),
        "referents": ("tape dispenser", "desk organizer", "stationery prop"),
    },
    {
        "category_noun": "cardboard_box",
        "keywords": ("storage_box", "tissue_box", "wooden_box", "cardboard_box", "box"),
        "extents_m": (0.22, 0.16, 0.14),
        "referents": ("storage box", "tissue box", "desk box"),
    },
    {
        "category_noun": "cushion",
        "keywords": ("cushion", "pillow", "pouch", "wallet"),
        "exclude_tokens": ("screwdriver", "hammer", "wrench", "grip"),
        "extents_m": (0.24, 0.22, 0.09),
        "referents": ("seat cushion", "folded pouch", "tabletop cushion"),
    },
    {
        "category_noun": "hand_tool",
        "keywords": ("hammer", "wrench", "screwdriver", "mallet"),
        "extents_m": (0.24, 0.08, 0.05),
        "referents": ("hand tool",),
    },
)

HERO_CATEGORY_NOUNS: frozenset[str] = frozenset(spec["category_noun"] for spec in HERO_CATEGORY_SPECS)
CLUTTER_CATEGORY_NOUNS: frozenset[str] = frozenset(spec["category_noun"] for spec in CLUTTER_CATEGORY_SPECS)
assert not (HERO_CATEGORY_NOUNS & CLUTTER_CATEGORY_NOUNS), "Hero and clutter categories must be strictly disjoint"

_INDOOR_HDRI_TAGS = frozenset(
    {"indoor", "interior", "studio", "room", "office", "hall", "workshop", "cafe", "library", "kitchen", "garage"}
)
_OUTDOOR_HDRI_TAGS = frozenset(
    {"outdoor", "exterior", "urban", "street", "courtyard", "park", "plaza", "garden", "alley", "city"}
)
_EXCLUDE_HDRI_TAGS = frozenset({"night", "pure_sky", "skies", "underwater", "space"})


@dataclass(frozen=True)
class PBRMeshAsset:
    """Single curated CC0/CC-BY-4.0 textured PBR glTF/GLB mesh asset in the v5 manifest.

    `bbox_extents_m` specifies the canonical tabletop physical size envelope (x, y, z in meters) used by
    the Blender loader to normalize upstream meshes with heterogeneous scene units.
    """

    asset_id: str
    role: AssetRole
    partition: PartitionName
    referent: str
    category_noun: str
    has_intrinsic_front: bool
    local_forward_axis: tuple[float, float, float]
    bbox_extents_m: tuple[float, float, float]
    license: str
    attribution: str
    source: AssetSource
    source_slug: str
    source_url: str
    local_path: str
    sha256: str
    tri_count: int
    requires_decimation: bool = False
    supports_bundle_b_subject: bool = False
    companion_sha256: dict[str, str] = field(default_factory=dict)
    material_summary: dict[str, Any] = field(default_factory=dict)
    # Fail-closed (#141): assets MUST explicitly pass positive material decoding to earn `is_hidden_cert_safe=True`!
    is_hidden_cert_safe: bool = False
    hidden_cert_unsafe_reasons: tuple[str, ...] = ()
    source_dimensions_m: tuple[float, float, float] | None = None
    source_revision: str = ""
    scale_verified: bool = True
    family_id: str = ""

    def __post_init__(self) -> None:
        # The GSO product name describes a pan, but OVMM identifies this scanned mesh as a bowl.
        # https://huggingface.co/datasets/ai-habitat/OVMM_objects/blob/main/object_categories.csv
        if (
            self.source == "gso_hf"
            and self.source_slug == "Calphalon_Kitchen_Essentials_12_Cast_Iron_Fry_Pan_Black"
            and self.sha256 == "31264a8333f6c6ed4be591f65d0d04b51768154feab5a756f6d33855c195bc77"
        ):
            object.__setattr__(self, "referent", "bowl")
            object.__setattr__(self, "category_noun", "bowl")
            object.__setattr__(self, "has_intrinsic_front", False)
        elif (
            self.source == "gso_hf"
            and self.source_slug == "Cole_Hardware_School_Bell_Solid_Brass_38"
            and self.sha256 == "7d9c60480df660ade041c87ee16839e133bead75cfa58a8656d7a1e128dfe370"
        ):
            # Visually verified wooden-handled solid brass school handbell (not a countertop push desk bell; p4e #477).
            object.__setattr__(self, "referent", "brass handbell")
            object.__setattr__(self, "category_noun", "handbell")
        elif self.source == "gso_hf" and (self.source_slug, self.sha256) in {
            (
                "Olive_Kids_Game_On_Lunch_Box",
                "33df3c0a04a7cbc92d50ecd8e6946039dc7e3016d9d8b0dd83a34ec91d045f71",
            ),
            (
                "Paul_Frank_Dot_Lunch_Box",
                "30d59de0d66f69c268dfab45cec73981180c4720c3878ede360e08e6f4ac37c9",
            ),
        }:
            # Soft zippered lunch bags previously tagged 'storage box'/'cardboard_box' in cached train manifest (p4e #477).
            object.__setattr__(self, "referent", "lunch bag")
            object.__setattr__(self, "category_noun", "lunch_bag")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["hidden_cert_unsafe_reasons"] = list(self.hidden_cert_unsafe_reasons)
        if self.source_dimensions_m is not None:
            out["source_dimensions_m"] = list(self.source_dimensions_m)
        return out

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PBRMeshAsset:
        data = dict(payload)
        data["local_forward_axis"] = tuple(float(x) for x in data["local_forward_axis"])
        data["bbox_extents_m"] = tuple(float(x) for x in data["bbox_extents_m"])
        data["companion_sha256"] = {str(k): str(v) for k, v in (data.get("companion_sha256") or {}).items()}
        data["material_summary"] = dict(data.get("material_summary") or {})
        data["is_hidden_cert_safe"] = bool(data.get("is_hidden_cert_safe", False))
        data["hidden_cert_unsafe_reasons"] = tuple(str(x) for x in (data.get("hidden_cert_unsafe_reasons") or ()))
        sdim = data.get("source_dimensions_m")
        data["source_dimensions_m"] = tuple(float(x) for x in sdim) if sdim is not None else None
        data["source_revision"] = str(data.get("source_revision") or "")
        data["scale_verified"] = bool(data.get("scale_verified", True))
        data["family_id"] = str(data.get("family_id") or "")
        return cls(**data)


@dataclass(frozen=True)
class PBRSurfaceTexture:
    """Poly Haven CC0 2K PBR architectural/desk surface texture set (albedo sRGB + roughness + OpenGL normal)."""

    texture_id: str
    family_id: str
    surface_role: SurfaceTextureRole
    partition: PartitionName
    license: str
    source_slug: str
    source_url: str
    albedo_path: str
    albedo_sha256: str
    roughness_path: str
    roughness_sha256: str
    normal_gl_path: str
    normal_gl_sha256: str
    repeat_size_m: tuple[float, float] = (1.0, 1.0)
    resolution: str = "2k"
    roughness_channel: Literal["RGB", "G"] = "RGB"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["repeat_size_m"] = list(self.repeat_size_m)
        return out

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PBRSurfaceTexture:
        data = dict(payload)
        rep = data.get("repeat_size_m", (1.0, 1.0))
        data["repeat_size_m"] = (float(rep[0]), float(rep[1]))
        rch = str(data.get("roughness_channel") or "RGB").upper()
        data["roughness_channel"] = "G" if rch == "G" else "RGB"
        return cls(**data)


@dataclass(frozen=True)
class HDRIAsset:
    """Single Poly Haven CC0-1.0 2K HDRI photographic backplate & lighting environment."""

    hdri_id: str
    partition: PartitionName
    environment: EnvironmentKind
    license: str
    source_slug: str
    source_url: str
    local_path: str
    sha256: str
    resolution: str = "2k"
    file_format: Literal["hdr", "exr"] = "hdr"
    family_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HDRIAsset:
        data = dict(payload)
        data["family_id"] = str(data.get("family_id") or "")
        return cls(**data)


@dataclass(frozen=True)
class V5AssetManifest:
    """Complete frozen TRACE-Factory v5 70/15/15 PBR mesh & 2K HDRI manifest."""

    schema_version: str
    asset_root: str
    heroes: tuple[PBRMeshAsset, ...]
    clutter: tuple[PBRMeshAsset, ...]
    hdris: tuple[HDRIAsset, ...]
    surface_textures: tuple[PBRSurfaceTexture, ...] = ()
    allowlisted_shared_planes: tuple[str, ...] = ALLOWLISTED_SHARED_PLANES
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "asset_root": self.asset_root,
            "seed": self.seed,
            "allowlisted_shared_planes": list(self.allowlisted_shared_planes),
            "counts": {
                "heroes": len(self.heroes),
                "clutter": len(self.clutter),
                "hdris": len(self.hdris),
                "surface_textures": len(self.surface_textures),
                "heroes_by_partition": {p: sum(1 for a in self.heroes if a.partition == p) for p in PARTITIONS},
                "clutter_by_partition": {p: sum(1 for a in self.clutter if a.partition == p) for p in PARTITIONS},
                "hdris_by_partition": {p: sum(1 for h in self.hdris if h.partition == p) for p in PARTITIONS},
                "surface_textures_by_partition": {
                    p: sum(1 for t in self.surface_textures if t.partition == p) for p in PARTITIONS
                },
                "hdris_by_environment": {
                    env: sum(1 for h in self.hdris if h.environment == env) for env in ("indoor", "outdoor")
                },
                "distinct_hero_categories": len({a.category_noun for a in self.heroes}),
            },
            "heroes": [a.to_dict() for a in self.heroes],
            "clutter": [a.to_dict() for a in self.clutter],
            "hdris": [h.to_dict() for h in self.hdris],
            "surface_textures": [t.to_dict() for t in self.surface_textures],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> V5AssetManifest:
        return cls(
            schema_version=str(payload.get("schema_version", "v5.0")),
            asset_root=str(payload.get("asset_root", DEFAULT_V5_ASSET_ROOT)),
            seed=int(payload.get("seed", 42)),
            allowlisted_shared_planes=tuple(payload.get("allowlisted_shared_planes", ALLOWLISTED_SHARED_PLANES)),
            heroes=tuple(PBRMeshAsset.from_dict(x) for x in payload["heroes"]),
            clutter=tuple(PBRMeshAsset.from_dict(x) for x in payload["clutter"]),
            hdris=tuple(HDRIAsset.from_dict(x) for x in payload["hdris"]),
            surface_textures=tuple(PBRSurfaceTexture.from_dict(x) for x in (payload.get("surface_textures") or ())),
        )

    @classmethod
    def load(cls, path: Path) -> V5AssetManifest:
        m = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        manifest_dir = path.resolve().parent
        # Cross-cloud portability (#155/#156): rebase stale asset_root when tarball unpacked into manifest directory.
        if not Path(m.asset_root).exists() and (manifest_dir / "heroes").exists():
            return cls(
                schema_version=m.schema_version,
                asset_root=str(manifest_dir),
                heroes=m.heroes,
                clutter=m.clutter,
                hdris=m.hdris,
                surface_textures=m.surface_textures,
                allowlisted_shared_planes=m.allowlisted_shared_planes,
                seed=m.seed,
            )
        return m

    def by_partition(
        self,
        partition: PartitionName,
    ) -> tuple[tuple[PBRMeshAsset, ...], tuple[PBRMeshAsset, ...], tuple[HDRIAsset, ...]]:
        """Return (heroes, clutter, hdris) strictly scoped to a single partition."""
        return (
            tuple(a for a in self.heroes if a.partition == partition),
            tuple(a for a in self.clutter if a.partition == partition),
            tuple(h for h in self.hdris if h.partition == partition),
        )

    def surface_textures_by_partition(
        self,
        partition: PartitionName,
        *,
        role: SurfaceTextureRole | None = None,
    ) -> tuple[PBRSurfaceTexture, ...]:
        """Return split-scoped PBR surface texture sets (optionally filtered by architectural role)."""
        return tuple(
            t for t in self.surface_textures if t.partition == partition and (role is None or t.surface_role == role)
        )


def classify_polyhaven_hdri_environment(meta: dict[str, Any]) -> EnvironmentKind | None:
    """Classify a Poly Haven HDRI asset metadata dict into 'indoor', 'outdoor', or None (excluded)."""
    cats = {str(c).strip().lower() for c in meta.get("categories", [])}
    tags = {str(t).strip().lower() for t in meta.get("tags", [])}
    all_labels = cats | tags
    if "night" in all_labels or ("skies" in cats and len(cats) == 1) or "pure skies" in all_labels:
        return None
    if all_labels & _EXCLUDE_HDRI_TAGS and not (all_labels & (_INDOOR_HDRI_TAGS | _OUTDOOR_HDRI_TAGS)):
        return None
    if "indoor" in cats or "studio" in cats:
        return "indoor"
    if "outdoor" in cats and "indoor" not in cats:
        if "urban" in all_labels or "street" in all_labels or "courtyard" in all_labels or "park" in all_labels:
            return "outdoor"
        if "nature" in cats:
            return "outdoor"
    if all_labels & _INDOOR_HDRI_TAGS:
        return "indoor"
    if all_labels & _OUTDOOR_HDRI_TAGS:
        return "outdoor"
    return None


def gso_slug_from_rel_path(rel_path: str) -> str:
    """Extract a stable, unique filesystem-safe slug from flat or nested HF GSO `.glb` repo paths."""
    p = Path(rel_path)
    raw = p.stem
    if raw.lower() in _GENERIC_GSO_STEMS:
        for parent in reversed(p.parts[:-1]):
            if parent.lower() not in _GENERIC_GSO_DIRS:
                raw = parent
                break
    cleaned = _SLUG_SAFE_RE.sub("_", raw).strip("_")
    return cleaned or hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:12]


def _tokenize_meta(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if tok}


_CAMEL_BOUNDARY_RE = re.compile(r"([a-z])([A-Z])")
_GSO_TRAILING_HASH_RE = re.compile(r"_([A-Za-z0-9]{8,14})$")
_IN_VARIANT_CLAUSE_RE = re.compile(r"_in_.*$", re.IGNORECASE)
_COLOR_VARIANT_TOKENS: frozenset[str] = frozenset(
    {
        "red",
        "blue",
        "green",
        "yellow",
        "black",
        "white",
        "grey",
        "gray",
        "brown",
        "pink",
        "purple",
        "orange",
        "aqua",
        "teal",
        "turquoise",
        "turquiose",
        "coral",
        "navy",
        "silver",
        "gold",
        "bronze",
        "beige",
        "sand",
        "cream",
        "ivory",
        "avocado",
        "mocha",
        "charcoal",
        "gunmetal",
        "crimson",
        "cobalt",
        "emerald",
        "magenta",
        "cyan",
        "maroon",
        "olive",
        "tan",
        "khaki",
        "violet",
        "indigo",
        "amber",
        "copper",
        "rose",
        "mint",
        "peach",
        "lavender",
        "terracotta",
        "espresso",
        "walnut",
        "slate",
        "sage",
        "rust",
        "burgundy",
        "plum",
        "lilac",
        "ochre",
        "blush",
        "harbor",
        "turq",
        "mocca",
        "sandstone",
        "cinnamon",
        "taupe",
        "aubergine",
        "chartreuse",
        "vermilion",
        "cerulean",
    }
)
_FINISH_VARIANT_TOKENS: frozenset[str] = frozenset(
    {
        "1k",
        "2k",
        "4k",
        "matte",
        "glossy",
        "classic",
        "electric",
        "night",
        "vintage",
        "metal",
        "small",
        "medium",
        "large",
        "xl",
        "alt",
        "copy",
        "recolor",
    }
)
# P1 SKU firewall (#224): collapse Ecoforms/GSO model-size-edition codes (GP16A, QP6, S14, S17, S20, B4, etc.)
# and attached model+edition+color tokens (GP16AMOCHA, S14MOCHA, QP6SAND, S20AVOCADO) to ONE physical family!
_SIZE_EDITION_TOKEN_RE = re.compile(
    r"^(?:lod\d+|v\d+|variant\d*|(?:gp|qp|sq|s|m|l|xl|xs|sz|size|b|c|p)\d{1,3}[a-z]?)$",
    re.IGNORECASE,
)
_SIZE_COLOR_EDITION_RE = re.compile(r"^([a-z]{1,3}\d{1,3})([a-z]{3,16})$", re.IGNORECASE)
_HDRI_TRAILING_CAPTURE_RE = re.compile(
    r"_(?:2k|4k|8k|16k|hdr|exr|v\d+|\d+|day|night|sunset|sunrise|dawn|dusk|morning|evening|noon|afternoon|overcast|clear|cloudy|warm|cool|bright|dark|alt)$",
    re.IGNORECASE,
)
_COMMON_ENGLISH_BIGRAMS: frozenset[str] = frozenset(
    {
        "th",
        "he",
        "in",
        "er",
        "an",
        "re",
        "on",
        "at",
        "en",
        "nd",
        "ti",
        "es",
        "or",
        "te",
        "of",
        "ed",
        "is",
        "it",
        "al",
        "ar",
        "st",
        "to",
        "nt",
        "ng",
        "se",
        "ha",
        "as",
        "ou",
        "io",
        "le",
        "ve",
        "co",
        "me",
        "de",
        "hi",
        "ri",
        "ro",
        "ic",
        "ne",
        "ea",
        "ra",
        "ce",
        "li",
        "ch",
        "ll",
        "be",
        "ma",
        "si",
        "om",
        "ur",
        "ca",
        "el",
        "ta",
        "la",
        "ns",
        "di",
        "fo",
        "ho",
        "pe",
        "ec",
        "pr",
        "no",
        "ct",
        "us",
        "ac",
        "ot",
        "il",
        "tr",
        "ly",
        "nc",
        "et",
        "ut",
        "ss",
        "so",
        "rs",
        "un",
        "lo",
        "wa",
        "ge",
        "ie",
        "wh",
        "ee",
        "wi",
        "em",
        "ad",
        "ol",
        "rt",
        "po",
        "we",
        "na",
        "ul",
        "ni",
        "ts",
        "mo",
        "ow",
        "pa",
        "im",
        "mi",
        "ai",
        "sh",
        "ir",
        "su",
        "id",
        "os",
        "iv",
        "ia",
        "am",
        "fi",
        "ci",
        "vi",
        "pl",
        "ig",
        "tu",
        "ev",
        "ld",
        "ry",
        "mp",
        "fe",
        "bl",
        "ab",
        "gh",
        "ty",
        "op",
        "wo",
        "sa",
        "ay",
        "ex",
        "ke",
        "fr",
        "oo",
        "av",
        "ag",
        "if",
        "ap",
        "gr",
        "od",
        "bo",
        "sp",
        "cr",
        "br",
        "cl",
        "dr",
        "fl",
        "gl",
        "sk",
        "sl",
        "sm",
        "sn",
        "sw",
        "tw",
        "wr",
        "ph",
        "ck",
        "qu",
        "sc",
        "kn",
        "gu",
        "au",
        "bu",
        "cu",
        "du",
        "fu",
        "hu",
        "lu",
        "mu",
        "nu",
        "pu",
        "ru",
        "up",
        "ba",
        "da",
        "fa",
        "ga",
        "ka",
        "va",
        "ya",
        "bi",
        "gi",
        "ki",
        "pi",
        "do",
        "go",
        "jo",
        "ko",
        "yo",
        "ze",
        "by",
        "my",
        "py",
        "sy",
        "ey",
        "oy",
        "uy",
        "aw",
        "ew",
        "wn",
        "rm",
        "rn",
        "rd",
        "rk",
        "rl",
        "rp",
        "rv",
        "rz",
        "lf",
        "lk",
        "lm",
        "lp",
        "lt",
        "lv",
        "mb",
        "mn",
        "nk",
        "nx",
        "pt",
        "rb",
        "rc",
        "rf",
        "rg",
        "rh",
        "xt",
        "zz",
        "pp",
        "tt",
        "dd",
        "ff",
        "gg",
        "mm",
        "nn",
        "rr",
        "cc",
        "bb",
    }
)
_ENGLISH_WORD_SUFFIXES: tuple[str, ...] = (
    "phone",
    "phones",
    "brush",
    "stand",
    "board",
    "light",
    "maker",
    "holder",
    "driver",
    "meter",
    "puzzle",
    "bottle",
    "case",
    "pack",
    "book",
    "ball",
    "game",
    "tion",
    "ment",
    "ness",
    "able",
    "ible",
    "ings",
    "ers",
    "ing",
    "ies",
)
# Short tokens whose naive substring match would cause false positives (`heel` in `wheel`, `boot` in `booth`, `trainer` in `strainer`).
_TOKEN_ONLY_BANNED_WORDS: frozenset[str] = frozenset(
    {
        "boot",
        "bootie",
        "shoe",
        "heel",
        "clog",
        "trainer",
        "cleat",
        "sandal",
        "loafer",
        "moccasin",
        "oxford",
        "pump",
        "wedge",
        "ugg",
        "teva",
        "crocs",
        "birkenstock",
        "nike",
        "adidas",
        "reebok",
        "sperry",
        "timberland",
        "fg",
        "trx",
        "ink",
        "dvd",
        "doll",
        "lego",
    }
)
_COMPOUND_SUFFIX_BANNED_WORDS: frozenset[str] = frozenset(
    {"boot", "bootie", "shoe", "sneaker", "slipper", "sandal", "loafer", "footwear", "moccasin"}
)
# Brand-only & ambiguous tokens exempted when an explicit desk-item noun is present (e.g. Adidas_Pencil_Case, Soap_Pump_Bottle).
_FOOTWEAR_BRAND_OR_AMBIGUOUS_TOKENS: frozenset[str] = frozenset(
    {
        "nike",
        "adidas",
        "reebok",
        "sperry",
        "timberland",
        "ugg",
        "teva",
        "crocs",
        "birkenstock",
        "pump",
        "wedge",
        "oxford",
    }
)
_EXPLICIT_DESK_ITEM_NOUNS: frozenset[str] = frozenset(
    {
        "pencil_case",
        "case",
        "bag",
        "backpack",
        "bottle",
        "mug",
        "cup",
        "box",
        "notebook",
        "book",
        "dictionary",
        "headphones",
        "speaker",
        "clock",
        "lamp",
        "teapot",
        "kettle",
        "bowl",
        "plate",
        "jar",
        "vase",
        "camera",
        "stapler",
        "dispenser",
        "soap",
    }
)


def _is_gso_random_hash_token(tok: str) -> bool:
    """Return True iff an 8–14 char trailing token looks like a random GSO SKU hash (case-insensitive!)."""
    if not (8 <= len(tok) <= 14) or not tok.isalnum():
        return False
    has_digit = any(c.isdigit() for c in tok)
    has_alpha = any(c.isalpha() for c in tok)
    if has_digit and has_alpha:
        return True
    # Pure-alpha mixed-case random GSO hashes mix >= 3 uppercase letters with lowercase (never 2-word PascalCase).
    if sum(1 for c in tok if c.isupper()) >= 3 and any(c.islower() for c in tok):
        return True
    # Case-insensitive detection for already-lowercased 10–12 char pure-alpha GSO hashes (e.g. pllrpyniaeb, qktiyakonru)
    low = tok.lower()
    if 10 <= len(low) <= 12 and low.isalpha() and low == tok:
        if any(low.endswith(sfx) for sfx in _ENGLISH_WORD_SUFFIXES):
            return False
        if "q" in low and "qu" not in low:
            return True
        if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", low):
            return True
        bigrams = [low[i : i + 2] for i in range(len(low) - 1)]
        common_frac = sum(1 for bg in bigrams if bg in _COMMON_ENGLISH_BIGRAMS) / float(len(bigrams))
        if common_frac < 0.55:
            return True
    return False


def _is_compound_color_token(tok: str) -> bool:
    """Return True iff `tok` is a single color or concatenation of two color tokens (e.g. redblack, blueblack)."""
    if tok in _COLOR_VARIANT_TOKENS:
        return True
    return any(tok.startswith(c1) and tok[len(c1) :] in _COLOR_VARIANT_TOKENS for c1 in _COLOR_VARIANT_TOKENS)


def hdri_family_id(source_slug: str) -> str:
    """Derive canonical HDRI capture-site stem so multi-shot room captures (e.g. wooden_studio_13/15/16/18) never cross splits."""
    norm = _SLUG_SAFE_RE.sub("_", source_slug.strip().lower()).strip("_")
    cur = norm
    while True:
        nxt = _HDRI_TRAILING_CAPTURE_RE.sub("", cur).strip("_")
        if not nxt or nxt == cur:
            break
        cur = nxt
    return cur or norm


def asset_family_id(source_slug: str, raw_meta: dict[str, Any] | None = None) -> str:
    """Derive canonical physical-object family ID so recolors/LODs/GSO hashes/size-editions never cross splits."""
    if isinstance(raw_meta, dict):
        explicit = raw_meta.get("family_id") or raw_meta.get("sku_family") or raw_meta.get("asin_family")
        if isinstance(explicit, str) and explicit.strip():
            return _SLUG_SAFE_RE.sub("_", explicit.strip().lower()).strip("_")
    # 1. Strip trailing 8-14 char random GSO SKU hashes (both mixed-case and already-lowercased!) BEFORE CamelCase split
    cased = _SLUG_SAFE_RE.sub("_", source_slug.strip()).strip("_")
    while True:
        m_hash = _GSO_TRAILING_HASH_RE.search(cased)
        if m_hash is None or not _is_gso_random_hash_token(m_hash.group(1)):
            break
        cased = cased[: m_hash.start()].strip("_")
    # 2. Split CamelCase compound colorway/product boundaries (e.g. RedBlack_Nintendo_3DSXL -> Red_Black_Nintendo_3DSXL)
    split_camel = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", cased)
    norm = split_camel.lower()
    # 3. Strip `_in_<color/material>` GSO variant clauses, multi-word `gun_metal`, and separated `_lod_1` / `_v_2` suffixes
    no_in = _IN_VARIANT_CLAUSE_RE.sub("", norm).strip("_")
    no_in = re.sub(r"(?:^|_)gun_metal(?=_|$)", "", no_in).strip("_")
    no_in = re.sub(r"_(?:lod|v|var|variant)_\d+(?=_|$)", "", no_in).strip("_")
    # 4. Token-level stripping of leading/infix/trailing colors, compound colors, finishes, & model/colorway codes
    # (e.g., GP16AMOCHA + GP16A_Coral -> ecoforms_plant_container, S14MOCHA + S14_Coral -> ecoforms_plant_saucer)
    raw_tokens = [tok for tok in no_in.split("_") if tok]
    kept: list[str] = []
    norm_fallback: list[str] = []
    for tok in raw_tokens:
        m_sc = _SIZE_COLOR_EDITION_RE.match(tok)
        if m_sc is not None:
            tail = m_sc.group(2)
            if _is_compound_color_token(tail) or (len(tail) >= 4 and _is_compound_color_token(tail[1:])):
                norm_fallback.append(re.sub(r"\d+$", "", m_sc.group(1)) or m_sc.group(1))
                continue
        if _SIZE_EDITION_TOKEN_RE.match(tok):
            continue
        if _is_compound_color_token(tok) or tok in _FINISH_VARIANT_TOKENS:
            continue
        kept.append(tok)
        norm_fallback.append(tok)
    if kept:
        return "_".join(kept)
    if norm_fallback:
        return "_".join(norm_fallback)
    return no_in or norm


def is_banned_tabletop_asset(slug: str, meta_text: str = "") -> bool:
    """Return True if an asset matches a quarantined P0 scale outlier, footwear item, retail box, or benchmark SKU denylist."""
    raw = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", f"{slug} {meta_text}")
    norm = re.sub(r"[\s\-]+", "_", raw.lower())
    tokens = _tokenize_meta(norm)
    has_desk_noun = any(
        (dn in norm if "_" in dn else any(tok in (dn, f"{dn}s", f"{dn}es") for tok in tokens))
        for dn in _EXPLICIT_DESK_ITEM_NOUNS
    )
    for bad in (*BANNED_TABLETOP_TOKENS, *BENCHMARK_DENYLIST_TOKENS):
        if bad in _FOOTWEAR_BRAND_OR_AMBIGUOUS_TOKENS and has_desk_noun:
            continue
        if "_" in bad:
            if bad in norm:
                return True
        elif bad in _TOKEN_ONLY_BANNED_WORDS:
            if any(
                tok in (bad, f"{bad}s", f"{bad}es")
                or (
                    bad in _COMPOUND_SUFFIX_BANNED_WORDS
                    and len(tok) > len(bad)
                    and (tok.endswith(bad) or tok.endswith(f"{bad}s"))
                )
                for tok in tokens
            ):
                return True
        elif bad in tokens or bad in norm:
            return True
    return False


def validate_metric_tabletop_bounds(
    extents_m: tuple[float, float, float] | list[float] | None,
    *,
    role: AssetRole = "hero",
) -> tuple[bool, str]:
    """Validate that true metric dimensions fit the tabletop role without miniature shrinking."""
    if extents_m is None or len(extents_m) != 3:
        return False, "missing_metric_dimensions"
    vals = [float(v) for v in extents_m]
    if any(not math.isfinite(v) or v <= 0.0 for v in vals):
        return False, f"non_positive_metric_dimensions={vals}"
    max_allowed = MAX_TABLETOP_HERO_EXTENT_M if role == "hero" else MAX_TABLETOP_CLUTTER_EXTENT_M
    if max(vals) > max_allowed:
        return False, f"oversized_for_{role}:max={max(vals):.3f}m>{max_allowed:.2f}m"
    if max(vals) < MIN_TABLETOP_EXTENT_M:
        return False, f"undersized_for_{role}:max={max(vals):.3f}m<{MIN_TABLETOP_EXTENT_M:.3f}m"
    return True, "ok"


def _is_excluded_non_tabletop(slug: str, meta_text: str) -> bool:
    """Reject architectural, landscape, giant furniture, full-size vehicle, or banned scale-outlier models."""
    if is_banned_tabletop_asset(slug, meta_text):
        return True
    norm = f"{slug} {meta_text}".lower().replace("-", "_")
    tokens = _tokenize_meta(norm)
    # Allow explicit miniature toys ("toy_truck", "toy_car") while excluding full-size vehicles.
    is_toy = "toy" in tokens or "miniature" in tokens
    for bad in _EXCLUDED_TABLETOP_TOKENS:
        if is_toy and bad in {"car", "van", "bus", "tractor"}:
            continue
        if "_" in bad:
            if bad in norm:
                return True
        elif bad in tokens:
            return True
    return False


_LEAFY_PLANT_KEYWORDS: frozenset[str] = frozenset(
    {
        "houseplant",
        "succulent",
        "fern",
        "bonsai",
        "foliage",
        "potted_plant",
        "potted_tree",
        "potted_fern",
        "potted_cactus",
    }
)
_EMPTY_PLANTER_VESSEL_TOKENS: frozenset[str] = frozenset(
    {"plant_saucer", "plant_container", "plant_pot", "saucer", "planter"}
)
_PLANT_REFERENT_PHRASES: frozenset[str] = frozenset(
    {"potted plant", "tabletop houseplant", "potted succulent", "houseplant"}
)

# Ordered verified referent rules (slug/metadata matched -> exact natural visual noun; zero unverified material adjectives!).
_VERIFIED_REFERENT_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("plant_saucer", "saucer"), "saucer"),
    (("plant_container", "plant_pot", "planter"), "planter pot"),
    (
        ("houseplant", "succulent", "fern", "bonsai", "potted_plant", "potted_tree", "potted_cactus", "foliage"),
        "potted plant",
    ),
    (("scissors", "scissor", "shears"), "scissors"),
    (("tape_dispenser",), "tape dispenser"),
    (("vinyl_tape", "masking_tape", "duct_tape", "packing_tape", "tape"), "tape roll"),
    (("pencil_case", "pencil_pouch"), "pencil case"),
    (("pencil_holder", "pen_holder", "pen_cup"), "pen holder"),
    (("pencil",), "pencil"),
    (("ruler",), "ruler"),
    (("eraser",), "eraser"),
    (("screwdriver",), "screwdriver"),
    (("hammer",), "hammer"),
    (("wrench",), "wrench"),
    (("mallet",), "mallet"),
    (("chopping_board", "cutting_board"), "cutting board"),
    (("coaster",), "coaster"),
    (("plate",), "plate"),
    (("ramekin",), "ramekin"),
    (("bowl",), "bowl"),
    (("goblet", "goblets"), "goblet"),
    (("mug", "coffee_cup", "teacup"), "mug"),
    (("water_bottle", "thermos", "flask", "canteen", "bottle"), "bottle"),
    (("teapot", "tea_pot"), "teapot"),
    (("kettle",), "kettle"),
    (("vintage_lighter",), "lighter"),
    (
        ("flashlight", "signal_flashlight", "small_plastic_torch", "pastic_torch_6v", "portable_searchlight"),
        "flashlight",
    ),
    (("lantern", "oil_lamp"), "lantern"),
    (("desk_lamp", "table_lamp", "bankers_lamp", "lamp"), "desk lamp"),
    (("camera", "dslr", "polaroid", "webcam"), "camera"),
    (("pocket_watch",), "pocket watch"),
    (("wrist_watch",), "wristwatch"),
    (("alarm_clock",), "alarm clock"),
    (("clock",), "clock"),
    (("timer",), "timer"),
    (("gramophone",), "gramophone"),
    (("television_02",), "compact television"),
    (("radio",), "radio"),
    (("telephone", "rotary_phone", "phone"), "telephone"),
    (("megaphone",), "megaphone"),
    (("speaker", "soundbar"), "speaker"),
    (("backpack", "rucksack", "schoolbag", "satchel"), "backpack"),
    (("stapler",), "stapler"),
    (("hole_punch",), "hole punch"),
    (("toaster",), "toaster"),
    (("watering_can",), "watering can"),
    (("carafe",), "carafe"),
    (("pitcher",), "pitcher"),
    (("jug",), "jug"),
    (("headphone", "headphones", "earphone"), "headphones"),
    (("lunch_bag", "lunch_cooler"), "lunch bag"),
    (("lunchbox",), "lunchbox"),
    (("first_aid",), "first-aid kit"),
    (("toolbox", "tool_box"), "toolbox"),
    (("spray",), "spray bottle"),
    (("soap_pump", "dispenser"), "pump dispenser"),
    (("milk_frother", "frother"), "milk frother"),
    (("pressure_cooker",), "pressure cooker"),
    (("coffee_grinder", "grinder"), "coffee grinder"),
    (("coffee_maker", "coffeemaker", "espresso"), "coffee maker"),
    (("blender",), "blender"),
    (("mixer",), "mixer"),
    (("toy_truck",), "toy truck"),
    (("toy_car",), "toy car"),
    (("toy_bus",), "toy bus"),
    (("toy_train",), "toy train"),
    (("toy_tractor",), "toy tractor"),
    (("globe", "orrery", "armillary"), "globe"),
    (("fishermans_hat", "handmade_hat", "trends_hat"), "hat"),
    (("helmet", "hardhat", "hard_hat"), "helmet"),
    (("frying_pan", "fry_pan", "frypan", "skillet"), "frying pan"),
    (("cake_pan",), "baking pan"),
    (("saucepan",), "saucepan"),
    (("pot_enamel", "brass_pot", "ceramic_pot", "dutch_oven", "cooking_pot"), "cooking pot"),
    (("flower_pot", "orchid_pot", "garden_pot", "electric_pot", "ecoforms_pot"), "flower pot"),
    (("school_bell",), "brass handbell"),
    (("lambis_shell",), "seashell"),
    (("trophy",), "trophy"),
    (("bust",), "bust"),
    (("statuette", "statue", "figurine", "android_figure", "wooden_elephant"), "figurine"),
    (("chess",), "chess piece"),
    (("file_sorter",), "file sorter"),
    (("bookend",), "bookend"),
    (("utensil_holder",), "utensil holder"),
    (("drawer_store",), "desk organizer"),
    (("storage_bin", "fabric_cube"), "storage bin"),
    (("binoculars",), "binoculars"),
    (("microscope",), "microscope"),
    (("magnifying_glass",), "magnifying glass"),
    (("filmstrip_projector",), "film projector"),
    (("multimeter",), "multimeter"),
    (("seadogs_compass", "compass"), "compass"),
    (("bunsen_burner",), "lab burner"),
    (("wireless_router", "router"), "wireless router"),
    (("portable_drive", "backup_plus", "central_shared_storage"), "external hard drive"),
    (("lenovo_yoga",), "laptop"),
    (("hair_dryer",), "hair dryer"),
    (("tablet",), "tablet"),
    (("food_apple",), "apple"),
    (("food_avocado",), "avocado"),
    (("food_kiwi",), "kiwi"),
    (("food_lime",), "lime"),
    (("food_pears",), "pear"),
    (("food_pomegranate",), "pomegranate"),
    (("lemon",), "lemon"),
    (("croissant",), "croissant"),
    (("sweet_potato",), "sweet potato"),
    (("yellow_onion",), "onion"),
    (("dictionary", "encyclopedia", "novel", "book"), "book"),
    (("clipboard",), "clipboard"),
    (("notebook", "notepad", "journal", "diary"), "notebook"),
    (("candle", "tealight"), "candle"),
    (("tray", "platter"), "tray"),
    (("dish",), "dish"),
    (("vase", "urn", "amphora"), "vase"),
    (("picture_frame", "photo_frame", "frame"), "picture frame"),
    (("canister",), "canister"),
    (("jar",), "jar"),
    (("tin",), "tin"),
    (("basket", "hamper"), "basket"),
    (("crate",), "crate"),
    (("calculator",), "calculator"),
    (("computer_mouse",), "computer mouse"),
    (("gamepad",), "gamepad"),
    (("remote",), "remote control"),
    (("keyboard",), "keyboard"),
    (("tissue_box",), "tissue box"),
    (("cigarette_case",), "pocket case"),
    (("box", "carton", "cardboard", "package"), "storage box"),
    (("cushion", "pillow"), "cushion"),
    (("wallet",), "wallet"),
    (("pouch",), "pouch"),
)


def is_empty_planter_vessel(slug: str, meta_text: str = "") -> bool:
    """Return True iff `slug`/`meta_text` represents an empty planter pot or saucer rather than a leafy plant."""
    norm = re.sub(r"[\s\-]+", "_", _CAMEL_BOUNDARY_RE.sub(r"\1_\2", f"{slug} {meta_text}").lower())
    tokens = _tokenize_meta(norm)
    has_leafy = any((kw in norm if "_" in kw else kw in tokens) for kw in _LEAFY_PLANT_KEYWORDS)
    if has_leafy:
        return False
    return any((tok in norm if "_" in tok else tok in tokens) for tok in _EMPTY_PLANTER_VESSEL_TOKENS)


def resolve_verified_referent(
    slug: str,
    meta_text: str,
    fallback_referent: str,
) -> str:
    """Assign an exact slug-verified natural visual referent (NEVER rotate mismatched sibling category labels!)."""
    slug_norm = re.sub(r"[\s\-]+", "_", _CAMEL_BOUNDARY_RE.sub(r"\1_\2", slug).lower())
    hay_norm = re.sub(r"[\s\-]+", "_", _CAMEL_BOUNDARY_RE.sub(r"\1_\2", f"{slug} {meta_text}").lower())
    slug_tokens = _tokenize_meta(slug_norm)
    hay_tokens = _tokenize_meta(hay_norm)

    # First pass: match directly against slug (authoritative object identity)
    for patterns, referent in _VERIFIED_REFERENT_RULES:
        for pat in patterns:
            if ("_" in pat and pat in slug_norm) or ("_" not in pat and pat in slug_tokens):
                return referent
    # Second pass: match against full metadata text
    for patterns, referent in _VERIFIED_REFERENT_RULES:
        for pat in patterns:
            if ("_" in pat and pat in hay_norm) or ("_" not in pat and pat in hay_tokens):
                return referent
    return fallback_referent


def _match_candidate_score(
    slug: str,
    meta_text: str,
    keywords: tuple[str, ...],
    exclude_tokens: tuple[str, ...] = (),
) -> int:
    slug_norm = re.sub(r"[\s\-]+", "_", _CAMEL_BOUNDARY_RE.sub(r"\1_\2", slug).lower())
    hay_norm = re.sub(r"[\s\-]+", "_", _CAMEL_BOUNDARY_RE.sub(r"\1_\2", f"{slug} {meta_text}").lower())
    slug_tokens = _tokenize_meta(slug_norm)
    hay_tokens = _tokenize_meta(hay_norm)
    if exclude_tokens:
        for ex in exclude_tokens:
            if ("_" in ex and ex in hay_norm) or ("_" not in ex and ex in hay_tokens):
                return 0
    score = 0
    for kw in keywords:
        if "_" in kw:
            if kw in slug_norm:
                score += 6
            elif kw in hay_norm:
                score += 3
        elif kw in slug_tokens:
            score += 5
        elif kw in hay_tokens:
            score += 2
    return score


def _derive_truthful_descriptor(slug: str, raw_meta: dict[str, Any]) -> tuple[str, str]:
    """Derive a truthful natural English (category_noun, referent) directly from an asset's actual metadata."""
    raw_name = str(raw_meta.get("name") or slug)
    cleaned = re.sub(r"[_\-]+", " ", raw_name).strip()
    cleaned = re.sub(r"\b\d+\b", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    words = [w for w in re.findall(r"[a-z]+", cleaned) if len(w) >= 2]
    if not words:
        words = ["tabletop", "object"]
    # Strip leading generic prefixes like "ph" or "gso"
    if words[0] in {"ph", "gso", "model", "asset"} and len(words) > 1:
        words = words[1:]
    noun = words[-1]
    referent = " ".join(words[:4]) if len(words) >= 2 else f"tabletop {noun}"
    return noun, referent


def _assign_partitions_balanced(
    items: list[dict[str, Any]],
    quotas: dict[PartitionName, int],
    rng: random.Random,
    *,
    require_directional_per_split: bool = False,
    pinned_family_partitions: dict[str, PartitionName] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, PartitionName]]:
    """Assign exact partitions by physical `family_id` FIRST (zero cross-split family leakage) with category balance.

    When `pinned_family_partitions` is supplied (e.g. hero `family_id -> partition`), any clutter item sharing a
    physical `family_id` is locked strictly into that exact partition so cross-role families never leak across splits.
    """
    total_needed = sum(quotas.values())
    if len(items) != total_needed:
        raise ValueError(f"Expected {total_needed} items to partition, got {len(items)}")

    # Group items by canonical physical family_id so variants of the same object NEVER cross splits!
    family_groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        fid = str(item.get("family_id") or asset_family_id(str(item["source_slug"]), item.get("raw_meta")))
        family_groups.setdefault(fid, []).append({**item, "family_id": fid})

    pinned = pinned_family_partitions or {}
    pre_items: dict[PartitionName, list[dict[str, Any]]] = {"train": [], "val": [], "sealed_test": []}
    pre_fids: dict[PartitionName, list[str]] = {"train": [], "val": [], "sealed_test": []}
    remaining_fams: list[tuple[str, list[dict[str, Any]]]] = []
    for fid, grp in family_groups.items():
        if fid in pinned:
            target_part = pinned[fid]
            if len(pre_items[target_part]) + len(grp) > quotas[target_part]:
                raise ValueError(
                    f"Pinned physical family {fid!r} (size={len(grp)}) overflows partition {target_part!r} "
                    f"quota {quotas[target_part]}"
                )
            pre_items[target_part].extend(grp)
            pre_fids[target_part].append(fid)
        else:
            remaining_fams.append((fid, grp))

    rng.shuffle(remaining_fams)

    def _take_for_split(part_name: PartitionName, n_need: int, min_dir: int) -> tuple[list[dict[str, Any]], list[str]]:
        chosen: list[dict[str, Any]] = list(pre_items[part_name])
        chosen_fids: list[str] = list(pre_fids[part_name])
        used_cats: set[str] = {it["category_noun"] for it in chosen}
        dir_count = sum(1 for it in chosen if it.get("has_intrinsic_front"))
        # First guarantee minimum directional heroes if requested
        if min_dir > 0 and dir_count < min_dir:
            for fid, grp in list(remaining_fams):
                if dir_count >= min_dir or len(chosen) + len(grp) > n_need:
                    continue
                if any(it.get("has_intrinsic_front") for it in grp) and grp[0]["category_noun"] not in used_cats:
                    chosen.extend(grp)
                    chosen_fids.append(fid)
                    used_cats.update(it["category_noun"] for it in grp)
                    dir_count += sum(1 for it in grp if it.get("has_intrinsic_front"))
                    remaining_fams.remove((fid, grp))
        # Next fill preferring distinct categories & fitting exact family group sizes
        while len(chosen) < n_need:
            slack = n_need - len(chosen)
            fitting = [(fid, grp) for fid, grp in remaining_fams if len(grp) <= slack]
            if not fitting:
                raise ValueError(f"Cannot pack family groups into exact partition quota n_need={n_need}")
            cat_counts: dict[str, int] = {}
            for _fid, grp in remaining_fams:
                for it in grp:
                    cat_counts[it["category_noun"]] = cat_counts.get(it["category_noun"], 0) + 1
            candidates = [(fid, grp) for fid, grp in fitting if grp[0]["category_noun"] not in used_cats]
            if not candidates:
                candidates = fitting
            candidates.sort(key=lambda fg: (-int(cat_counts[fg[1][0]["category_noun"]] >= 2), len(fg[1]), fg[0]))
            pick_fid, pick_grp = candidates[0]
            chosen.extend(pick_grp)
            chosen_fids.append(pick_fid)
            used_cats.update(it["category_noun"] for it in pick_grp)
            remaining_fams.remove((pick_fid, pick_grp))
        return chosen, chosen_fids

    min_dir = 2 if require_directional_per_split else 0
    val_items, val_fids = _take_for_split("val", quotas["val"], min_dir=min_dir)
    test_items, test_fids = _take_for_split("sealed_test", quotas["sealed_test"], min_dir=min_dir)
    train_items = list(pre_items["train"]) + [it for _fid, grp in remaining_fams for it in grp]
    train_fids = list(pre_fids["train"]) + [fid for fid, _grp in remaining_fams]

    family_to_partition: dict[str, PartitionName] = {}
    for fid in train_fids:
        family_to_partition[fid] = "train"
    for fid in val_fids:
        family_to_partition[fid] = "val"
    for fid in test_fids:
        family_to_partition[fid] = "sealed_test"

    assigned: list[dict[str, Any]] = []
    for part_name, group in (("train", train_items), ("val", val_items), ("sealed_test", test_items)):
        for item in sorted(group, key=lambda x: (x["category_noun"], x["source_slug"])):
            assigned.append({**item, "partition": part_name})
    return assigned, family_to_partition


def plan_v5_asset_selections(
    polyhaven_models: dict[str, dict[str, Any]],
    gso_glb_paths: list[str],
    polyhaven_hdris: dict[str, dict[str, Any]],
    *,
    seed: int = ASSET_PARTITION_SEED,
    gso_size_map: dict[str, tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Deterministically select 60 hero meshes, 40 clutter props, 20 2K PBR surfaces, 40 2K HDRIs, plus split-locked backups.

    Uses canonical `ASSET_PARTITION_SEED = 42` by default (NEVER tied to render/shard seeds!). Every selected asset
    (including fallbacks and partition-locked backups) receives a truthful `category_noun` and natural `referent`
    matching the actual 3D model, with strict zero overlap between hero and clutter categories and exact 70/15/15
    physical-object `family_id` zero-overlap train/val/sealed_test splits.
    """
    rng = random.Random(seed)
    used_slugs: set[str] = set()
    size_lookup = gso_size_map or {}

    # Build unified tabletop candidate pool: (source, slug, meta_text, license, attribution, raw_meta)
    pool: list[tuple[AssetSource, str, str, str, str, dict[str, Any]]] = []
    seen_pool_slugs: set[str] = set()
    for slug in sorted(polyhaven_models):
        meta = polyhaven_models[slug]
        polycount = meta.get("polycount")
        if isinstance(polycount, (int, float)) and polycount > 18_000:
            continue
        cats = " ".join(str(c) for c in meta.get("categories", []))
        tags = " ".join(str(t) for t in meta.get("tags", []))
        name = str(meta.get("name", slug))
        meta_text = f"{name} {cats} {tags}"
        if _is_excluded_non_tabletop(slug, meta_text):
            continue
        meta_copy = dict(meta)
        dims_mm = meta.get("dimensions")
        if (
            isinstance(dims_mm, (list, tuple))
            and len(dims_mm) == 3
            and all(isinstance(d, (int, float)) and float(d) > 0.0 for d in dims_mm)
        ):
            meta_copy["size_metres"] = tuple(round(float(d) / 1000.0, 4) for d in dims_mm)
        if slug not in seen_pool_slugs:
            seen_pool_slugs.add(slug)
            pool.append(("polyhaven", slug, meta_text, "CC0-1.0", "", meta_copy))

    for rel_path in sorted(gso_glb_paths):
        if not rel_path.lower().endswith(".glb"):
            continue
        slug = gso_slug_from_rel_path(rel_path)
        if slug in seen_pool_slugs:
            slug = f"{slug}_{hashlib.sha1(rel_path.encode('utf-8')).hexdigest()[:6]}"
        nice_name = slug.replace("_", " ").replace("-", " ")
        if _is_excluded_non_tabletop(slug, nice_name):
            continue
        seen_pool_slugs.add(slug)
        rel_parent = Path(rel_path).parent.name
        raw_meta_gso: dict[str, Any] = {"repo_path": rel_path, "name": nice_name}
        sm_dims = (
            size_lookup.get(rel_path)
            or size_lookup.get(rel_parent)
            or size_lookup.get(slug)
            or size_lookup.get(Path(rel_path).stem)
        )
        if sm_dims is not None:
            raw_meta_gso["size_metres"] = tuple(float(x) for x in sm_dims)
        pool.append(
            (
                "gso_hf",
                slug,
                nice_name,
                "CC-BY-4.0",
                "Google Scanned Objects (CC-BY-4.0)",
                raw_meta_gso,
            )
        )

    def _select_by_specs(
        specs: tuple[dict[str, Any], ...],
        role: AssetRole,
        target_count: int,
        forbidden_nouns: set[str],
        opposite_specs: tuple[dict[str, Any], ...],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Match strictly on `score > 0`, preferring GSO `engine/` + verified metric bounds, then truthful backups."""
        selected: list[dict[str, Any]] = []
        cat_pick_counts: dict[str, int] = {}

        # Round-robin across curated specs (expanding up to 12/spec) so ALL 60 heroes + 40 clutter come from
        # real tabletop categories with slug-verified natural visual referents (NEVER random unmatched GSO junk!).
        for max_per_spec in (1, 2, 3, 4, 6, 8, 12):
            for spec in specs:
                if len(selected) >= target_count:
                    break
                cat = str(spec["category_noun"])
                if cat in forbidden_nouns or cat_pick_counts.get(cat, 0) >= max_per_spec:
                    continue
                kws = tuple(spec["keywords"])
                ex_toks = tuple(spec.get("exclude_tokens", ()))
                scored: list[tuple[int, int, str, tuple[AssetSource, str, str, str, str, dict[str, Any]]]] = []
                for entry in pool:
                    src, slug, mtxt, _, _, raw_meta_e = entry
                    if slug in used_slugs:
                        continue
                    raw_sm = raw_meta_e.get("size_metres")
                    if raw_sm is not None:
                        ok_sm, _ = validate_metric_tabletop_bounds(raw_sm, role=role)
                        if not ok_sm:
                            continue
                    sc = _match_candidate_score(slug, mtxt, kws, exclude_tokens=ex_toks)
                    if sc <= 0:
                        continue
                    # Ensure candidate is NOT a stronger match for an opposite-role category
                    opp_sc = max(
                        (
                            _match_candidate_score(
                                slug, mtxt, tuple(os["keywords"]), exclude_tokens=tuple(os.get("exclude_tokens", ()))
                            )
                            for os in opposite_specs
                        ),
                        default=0,
                    )
                    if opp_sc > sc:
                        continue
                    # Prefer clean moderate-poly GSO `engine/` scans over Poly Haven (#156)!
                    src_prio = 1 if src == "gso_hf" else 0
                    scored.append((sc, src_prio, slug, entry))
                scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
                if scored:
                    _, _, slug, entry = scored[0]
                    src, slug, mtxt, lic, attrib, raw_meta = entry
                    used_slugs.add(slug)
                    pick_idx = cat_pick_counts.get(cat, 0)
                    cat_pick_counts[cat] = pick_idx + 1
                    referent = resolve_verified_referent(slug, mtxt, str(spec["referents"][0]))
                    ext_use = (
                        tuple(float(x) for x in raw_meta["size_metres"])
                        if raw_meta.get("size_metres") is not None
                        else tuple(float(x) for x in spec["extents_m"])
                    )
                    selected.append(
                        {
                            "role": role,
                            "category_noun": cat,
                            "referent": referent,
                            "has_intrinsic_front": bool(spec.get("has_intrinsic_front", False)),
                            "extents_m": ext_use,
                            "source": src,
                            "source_slug": slug,
                            "license": lic,
                            "attribution": attrib,
                            "raw_meta": raw_meta,
                        }
                    )

        # Build truthful backups (and top up `selected` if matched specs < target_count) from remaining unused pool
        backups: list[dict[str, Any]] = []
        # First collect extra keyword-matched backups (GSO preferred), then truthful metadata-derived backups
        for spec in specs:
            cat = str(spec["category_noun"])
            if cat in forbidden_nouns:
                continue
            kws = tuple(spec["keywords"])
            ex_toks = tuple(spec.get("exclude_tokens", ()))
            kw_scored: list[tuple[int, int, str, tuple[AssetSource, str, str, str, str, dict[str, Any]]]] = []
            for entry in pool:
                src, slug, mtxt, _, _, raw_meta_e = entry
                if slug in used_slugs:
                    continue
                raw_sm = raw_meta_e.get("size_metres")
                if raw_sm is not None:
                    ok_sm, _ = validate_metric_tabletop_bounds(raw_sm, role=role)
                    if not ok_sm:
                        continue
                sc = _match_candidate_score(slug, mtxt, kws, exclude_tokens=ex_toks)
                if sc <= 0:
                    continue
                opp_sc = max(
                    (
                        _match_candidate_score(
                            slug, mtxt, tuple(os["keywords"]), exclude_tokens=tuple(os.get("exclude_tokens", ()))
                        )
                        for os in opposite_specs
                    ),
                    default=0,
                )
                if opp_sc > sc:
                    continue
                src_prio = 1 if src == "gso_hf" else 0
                kw_scored.append((sc, src_prio, slug, entry))
            kw_scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
            for _sc, _sp, slug, entry in kw_scored:
                if slug in used_slugs:
                    continue
                src, slug, mtxt, lic, attrib, raw_meta = entry
                used_slugs.add(slug)
                pick_idx = cat_pick_counts.get(cat, 0)
                cat_pick_counts[cat] = pick_idx + 1
                ext_use = (
                    tuple(float(x) for x in raw_meta["size_metres"])
                    if raw_meta.get("size_metres") is not None
                    else tuple(float(x) for x in spec["extents_m"])
                )
                item = {
                    "role": role,
                    "category_noun": cat,
                    "referent": resolve_verified_referent(slug, mtxt, str(spec["referents"][0])),
                    "has_intrinsic_front": bool(spec.get("has_intrinsic_front", False)),
                    "extents_m": ext_use,
                    "source": src,
                    "source_slug": slug,
                    "license": lic,
                    "attribution": attrib,
                    "raw_meta": raw_meta,
                }
                if len(selected) < target_count:
                    selected.append(item)
                else:
                    backups.append(item)

        # Truthful metadata-derived items ONLY when verified metric size_metres exists within tabletop bounds
        # (never admit scale-unknown backups with an arbitrary 16x16x18 cm miniature envelope!).
        leftovers = [e for e in pool if e[1] not in used_slugs]
        rng.shuffle(leftovers)
        for src, slug, mtxt, lic, attrib, raw_meta in leftovers:
            if len(selected) >= target_count and len(backups) >= 48:
                break
            if _is_excluded_non_tabletop(slug, mtxt):
                continue
            opp_sc = max(
                (
                    _match_candidate_score(
                        slug, mtxt, tuple(os["keywords"]), exclude_tokens=tuple(os.get("exclude_tokens", ()))
                    )
                    for os in opposite_specs
                ),
                default=0,
            )
            if opp_sc > 0:
                continue
            raw_size = raw_meta.get("size_metres")
            if raw_size is None:
                continue
            ok_scale, _ = validate_metric_tabletop_bounds(raw_size, role=role)
            if not ok_scale:
                continue
            noun, referent = _derive_truthful_descriptor(slug, raw_meta)
            if noun in forbidden_nouns:
                continue
            used_slugs.add(slug)
            item = {
                "role": role,
                "category_noun": noun,
                "referent": referent,
                "has_intrinsic_front": False,
                "extents_m": tuple(float(x) for x in raw_size),
                "source": src,
                "source_slug": slug,
                "license": lic,
                "attribution": attrib,
                "raw_meta": raw_meta,
                "is_curated_match": False,
            }
            # Never promote unmatched GSO leftovers into primary selected heroes/clutter (curated categories only!).
            backups.append(item)

        return selected, backups

    n_heroes = sum(HERO_PARTITION_QUOTAS.values())
    n_clutter = sum(CLUTTER_PARTITION_QUOTAS.values())

    heroes_raw, hero_backups = _select_by_specs(
        HERO_CATEGORY_SPECS,
        "hero",
        n_heroes,
        forbidden_nouns=set(CLUTTER_CATEGORY_NOUNS),
        opposite_specs=CLUTTER_CATEGORY_SPECS,
    )
    hero_used_nouns = {item["category_noun"] for item in (*heroes_raw, *hero_backups)} | set(HERO_CATEGORY_NOUNS)

    clutter_raw, clutter_backups = _select_by_specs(
        CLUTTER_CATEGORY_SPECS,
        "clutter",
        n_clutter,
        forbidden_nouns=hero_used_nouns,
        opposite_specs=HERO_CATEGORY_SPECS,
    )

    if len(heroes_raw) != n_heroes:
        raise ValueError(f"Expected {n_heroes} hero selections, got {len(heroes_raw)} (tabletop pool too small)")
    if len(clutter_raw) != n_clutter:
        raise ValueError(f"Expected {n_clutter} clutter selections, got {len(clutter_raw)} (tabletop pool too small)")

    heroes_assigned, hero_fam_map = _assign_partitions_balanced(
        heroes_raw,
        HERO_PARTITION_QUOTAS,
        rng,
        require_directional_per_split=True,
    )
    clutter_assigned, clutter_fam_map = _assign_partitions_balanced(
        clutter_raw,
        CLUTTER_PARTITION_QUOTAS,
        rng,
        require_directional_per_split=False,
        pinned_family_partitions=hero_fam_map,
    )
    global_fam_partition: dict[str, PartitionName] = {**hero_fam_map, **clutter_fam_map}

    def _partition_backups(
        backups_raw: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[PartitionName, list[dict[str, Any]]]]:
        """Bind every backup strictly to one partition by physical `family_id` (zero cross-split backup leaks!)."""
        by_part: dict[PartitionName, list[dict[str, Any]]] = {"train": [], "val": [], "sealed_test": []}
        flat: list[dict[str, Any]] = []
        cycle: tuple[PartitionName, ...] = ("train", "train", "train", "val", "sealed_test")
        dir_cycle: tuple[PartitionName, ...] = ("train", "train", "train", "val", "sealed_test")
        c_idx = 0
        d_idx = 0
        for b in backups_raw:
            fid = str(b.get("family_id") or asset_family_id(str(b["source_slug"]), b.get("raw_meta")))
            if fid in global_fam_partition:
                b_part = global_fam_partition[fid]
            elif b.get("has_intrinsic_front"):
                b_part = dir_cycle[d_idx % len(dir_cycle)]
                d_idx += 1
                global_fam_partition[fid] = b_part
            else:
                b_part = cycle[c_idx % len(cycle)]
                c_idx += 1
                global_fam_partition[fid] = b_part
            tagged = {**b, "family_id": fid, "partition": b_part}
            by_part[b_part].append(tagged)
            flat.append(tagged)
        return flat, by_part

    hero_backups_tagged, hero_backups_by_part = _partition_backups(hero_backups)
    clutter_backups_tagged, clutter_backups_by_part = _partition_backups(clutter_backups)

    # Select 40 Poly Haven CC0 2K HDRIs: 32 indoor (22/5/5) + 8 outdoor (6/1/1) partitioned STRICTLY by
    # capture-site stem (`hdri_family_id`, e.g. wooden_studio_13/15/16/18 -> wooden_studio) so multi-angle
    # captures of the same physical room NEVER cross train / val / sealed_test!
    indoor_hdris: list[str] = []
    outdoor_hdris: list[str] = []
    for slug in sorted(polyhaven_hdris):
        env = classify_polyhaven_hdri_environment(polyhaven_hdris[slug])
        if env == "indoor":
            indoor_hdris.append(slug)
        elif env == "outdoor":
            outdoor_hdris.append(slug)

    need_in = sum(HDRI_INDOOR_QUOTAS.values())
    need_out = sum(HDRI_OUTDOOR_QUOTAS.values())
    if len(indoor_hdris) < need_in or len(outdoor_hdris) < need_out:
        raise ValueError(
            f"Insufficient Poly Haven HDRIs: indoor={len(indoor_hdris)} (need {need_in}), "
            f"outdoor={len(outdoor_hdris)} (need {need_out})"
        )

    hdri_fam_partition: dict[str, PartitionName] = {}

    def _partition_hdri_pool(
        slugs: list[str],
        quotas: dict[PartitionName, int],
        env_kind: EnvironmentKind,
    ) -> tuple[list[dict[str, Any]], dict[PartitionName, list[str]], list[str]]:
        groups_map: dict[str, list[str]] = {}
        for slug in slugs:
            groups_map.setdefault(hdri_family_id(slug), []).append(slug)
        for fam_slugs in groups_map.values():
            rng.shuffle(fam_slugs)
        fam_list = list(groups_map.items())
        rng.shuffle(fam_list)

        # Assign each capture-site family atomically to one partition (preferring 1 shot per distinct capture site first!)
        part_chosen: dict[PartitionName, list[str]] = {"train": [], "val": [], "sealed_test": []}
        part_backups: dict[PartitionName, list[str]] = {"train": [], "val": [], "sealed_test": []}
        unassigned_fams: list[tuple[str, list[str]]] = []
        for fam, fam_slugs in fam_list:
            if fam in hdri_fam_partition:
                p_locked = hdri_fam_partition[fam]
                rem_cap = max(0, quotas[p_locked] - len(part_chosen[p_locked]))
                take = fam_slugs[:rem_cap]
                part_chosen[p_locked].extend(take)
                part_backups[p_locked].extend(fam_slugs[len(take) :])
            else:
                unassigned_fams.append((fam, fam_slugs))

        # Pass 1: allocate 1 representative shot from distinct capture-site families to val -> sealed_test -> train
        for part in ("val", "sealed_test", "train"):
            while len(part_chosen[part]) < quotas[part] and unassigned_fams:
                fam, fam_slugs = unassigned_fams.pop(0)
                hdri_fam_partition[fam] = part
                part_chosen[part].append(fam_slugs[0])
                if len(fam_slugs) > 1:
                    part_backups[part].extend(fam_slugs[1:])

        # Pass 2: if a partition still needs more shots than distinct families, promote same-partition extra shots
        for part in ("val", "sealed_test", "train"):
            while len(part_chosen[part]) < quotas[part] and part_backups[part]:
                part_chosen[part].append(part_backups[part].pop(0))
            if len(part_chosen[part]) < quotas[part]:
                raise ValueError(
                    f"Cannot pack {env_kind} HDRI capture-site families without cross-split leak for {part!r}: "
                    f"got {len(part_chosen[part])}/{quotas[part]}"
                )

        # Remaining unused families become split-free backups (assigned round-robin by family so backups stay clean too)
        extra_cycle: tuple[PartitionName, ...] = ("train", "train", "train", "val", "sealed_test")
        for idx_f, (fam, fam_slugs) in enumerate(unassigned_fams):
            b_part = extra_cycle[idx_f % len(extra_cycle)]
            hdri_fam_partition[fam] = b_part
            part_backups[b_part].extend(fam_slugs)

        assigned_rows: list[dict[str, Any]] = []
        for part in PARTITIONS:
            for slug in part_chosen[part]:
                assigned_rows.append(
                    {
                        "source_slug": slug,
                        "family_id": hdri_family_id(slug),
                        "partition": part,
                        "environment": env_kind,
                    }
                )
        flat_backups = [s for p in PARTITIONS for s in part_backups[p]]
        return assigned_rows, part_backups, flat_backups

    in_assigned, in_backups_by_part, in_backups_flat = _partition_hdri_pool(indoor_hdris, HDRI_INDOOR_QUOTAS, "indoor")
    out_assigned, out_backups_by_part, out_backups_flat = _partition_hdri_pool(
        outdoor_hdris, HDRI_OUTDOOR_QUOTAS, "outdoor"
    )
    hdris_assigned: list[dict[str, Any]] = []
    for part in PARTITIONS:
        hdris_assigned.extend(row for row in in_assigned if row["partition"] == part)
        hdris_assigned.extend(row for row in out_assigned if row["partition"] == part)

    return {
        "heroes": heroes_assigned,
        "clutter": clutter_assigned,
        "hdris": hdris_assigned,
        "hero_backups": hero_backups_tagged,
        "clutter_backups": clutter_backups_tagged,
        "hero_backups_by_partition": hero_backups_by_part,
        "clutter_backups_by_partition": clutter_backups_by_part,
        "hdri_backups": {
            "indoor": in_backups_flat,
            "outdoor": out_backups_flat,
        },
        "hdri_backups_by_partition": {
            "indoor": in_backups_by_part,
            "outdoor": out_backups_by_part,
        },
    }


def validate_v5_asset_manifest(manifest: V5AssetManifest | dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of a TRACE-Factory v5 70/15/15 asset & HDRI manifest.

    Enforces:
      - Exact partition quotas: 28/6/6 heroes (40), 16/4/4 clutter (24), 28/6/6 HDRIs (40).
      - >= 15 distinct hero `category_noun`s and >= 1 directional hero (`has_intrinsic_front=True`) per split.
      - Strict zero overlap between hero and clutter `category_noun`s.
      - Strict zero cross-partition overlap of `asset_id`, `hdri_id`, `source_slug`, `local_path`, and `sha256`.
      - 100% permissive non-SA licenses (`CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`) with CC-BY attribution.
      - Valid 64-hex SHA-256, non-zero unit-like `local_forward_axis`, and positive `bbox_extents_m`.
      - Triangle budget check (`tri_count <= 12,000` or `requires_decimation=True`).
      - Balanced indoor (~80%) / outdoor (~20%) HDRIs with both represented in every partition.
    """
    m = manifest if isinstance(manifest, V5AssetManifest) else V5AssetManifest.from_dict(manifest)

    # 1. Exact partition quotas
    for label, items, quotas in (
        ("heroes", m.heroes, HERO_PARTITION_QUOTAS),
        ("clutter", m.clutter, CLUTTER_PARTITION_QUOTAS),
        ("hdris", m.hdris, HDRI_PARTITION_QUOTAS),
    ):
        counts = {p: sum(1 for x in items if x.partition == p) for p in PARTITIONS}
        if counts != quotas:
            raise ValueError(f"v5 manifest {label} partition counts {counts} != required {quotas}")

    # 2. Hero category diversity, directional-hero coverage per split, & hero-vs-clutter disjointness
    hero_cats = {a.category_noun.strip().lower() for a in m.heroes}
    clutter_cats = {a.category_noun.strip().lower() for a in m.clutter}
    if len(hero_cats) < MIN_HERO_DISTINCT_CATEGORIES:
        raise ValueError(
            f"v5 manifest has only {len(hero_cats)} distinct hero categories; requires >= {MIN_HERO_DISTINCT_CATEGORIES}"
        )
    shared_cats = hero_cats & clutter_cats
    if shared_cats:
        raise ValueError(f"Hero and clutter category_nouns overlap (forbidden): {sorted(shared_cats)}")
    for part in PARTITIONS:
        n_dir = sum(1 for a in m.heroes if a.partition == part and a.has_intrinsic_front)
        if n_dir < 1:
            raise ValueError(f"Hero partition {part!r} has 0 directional (has_intrinsic_front=True) assets")

    # 3. Mesh asset provenance, geometry metadata, license, SHA-256, tri budget, family firewall, and global uniqueness
    seen_asset_ids: set[str] = set()
    seen_mesh_slugs: set[str] = set()
    seen_mesh_shas: set[str] = set()
    seen_paths: set[str] = set()
    seen_mesh_families_by_part: dict[str, PartitionName] = {}
    seen_companion_geo_shas_by_part: dict[str, tuple[PartitionName, str]] = {}
    for asset in (*m.heroes, *m.clutter):
        if asset.license not in PERMISSIVE_V5_LICENSES:
            raise ValueError(f"Disallowed license {asset.license!r} on asset {asset.asset_id!r}")
        if asset.license == "CC-BY-4.0" and not asset.attribution.strip():
            raise ValueError(f"Missing attribution for CC-BY-4.0 asset {asset.asset_id!r}")
        if not _SHA256_RE.match(asset.sha256):
            raise ValueError(f"Invalid 64-hex SHA-256 on asset {asset.asset_id!r}: {asset.sha256!r}")
        for comp_rel, comp_sha in asset.companion_sha256.items():
            if not _SHA256_RE.match(comp_sha):
                raise ValueError(
                    f"Invalid 64-hex companion SHA-256 on asset {asset.asset_id!r} ({comp_rel!r}): {comp_sha!r}"
                )
            if str(comp_rel).lower().endswith((".bin", ".glb", ".gltf")):
                prev_geo = seen_companion_geo_shas_by_part.get(comp_sha.lower())
                if prev_geo is not None and prev_geo[0] != asset.partition:
                    raise ValueError(
                        f"Cross-partition geometry companion SHA-256 leak on {asset.asset_id!r} ({comp_rel!r}): "
                        f"shared with {prev_geo[1]!r} in partition {prev_geo[0]!r}"
                    )
                seen_companion_geo_shas_by_part[comp_sha.lower()] = (asset.partition, asset.asset_id)
        if not asset.referent.strip() or not asset.source_url.strip() or not asset.local_path.strip():
            raise ValueError(f"Missing referent/source_url/local_path on asset {asset.asset_id!r}")
        if len(asset.bbox_extents_m) != 3 or any(v <= 0.0 for v in asset.bbox_extents_m):
            raise ValueError(f"Invalid bbox_extents_m on asset {asset.asset_id!r}: {asset.bbox_extents_m!r}")
        fwd_norm = math.sqrt(sum(v * v for v in asset.local_forward_axis))
        if len(asset.local_forward_axis) != 3 or fwd_norm < 1e-6:
            raise ValueError(f"Invalid local_forward_axis on asset {asset.asset_id!r}: {asset.local_forward_axis!r}")
        if asset.tri_count > MAX_HERO_TRI_COUNT and not asset.requires_decimation:
            raise ValueError(
                f"Asset {asset.asset_id!r} has tri_count={asset.tri_count} > {MAX_HERO_TRI_COUNT} "
                "without requires_decimation=True"
            )
        if is_banned_tabletop_asset(asset.source_slug, f"{asset.asset_id} {asset.referent} {asset.category_noun}"):
            raise ValueError(
                f"Quarantined P0 scale-outlier asset {asset.asset_id!r} (slug={asset.source_slug!r}) is banned"
            )
        if is_empty_planter_vessel(asset.source_slug) and (
            asset.category_noun.strip().lower() == "plant" or asset.referent.strip().lower() in _PLANT_REFERENT_PHRASES
        ):
            raise ValueError(
                f"Empty planter saucer/container {asset.asset_id!r} (slug={asset.source_slug!r}) "
                f"cannot be labeled as a leafy plant ({asset.referent!r})"
            )
        ok_bounds, bounds_reason = validate_metric_tabletop_bounds(asset.bbox_extents_m, role=asset.role)
        if not ok_bounds:
            raise ValueError(f"Asset {asset.asset_id!r} failed metric tabletop scale check: {bounds_reason}")
        # Enforce cross-split firewall on BOTH stored family_id AND freshly recomputed asset_family_id(source_slug)
        # so legacy manifests with stale family_ids can NEVER bypass the SKU firewall!
        fam_keys = {k for k in (asset.family_id.strip().lower(), asset_family_id(asset.source_slug)) if k}
        for mesh_fam in sorted(fam_keys):
            prev_mesh_part = seen_mesh_families_by_part.get(mesh_fam)
            if prev_mesh_part is not None and prev_mesh_part != asset.partition:
                raise ValueError(
                    f"Mesh physical family {mesh_fam!r} crosses partitions ({prev_mesh_part!r} vs {asset.partition!r})"
                )
        if asset.asset_id in seen_asset_ids:
            raise ValueError(f"Duplicate asset_id across manifest: {asset.asset_id!r}")
        if asset.source_slug in seen_mesh_slugs:
            raise ValueError(f"Duplicate mesh source_slug across manifest: {asset.source_slug!r}")
        if asset.sha256.lower() in seen_mesh_shas:
            raise ValueError(f"Duplicate mesh SHA-256 across manifest: {asset.sha256!r} ({asset.asset_id!r})")
        if asset.local_path in seen_paths:
            raise ValueError(f"Duplicate local_path across manifest: {asset.local_path!r}")
        seen_asset_ids.add(asset.asset_id)
        seen_mesh_slugs.add(asset.source_slug)
        seen_mesh_shas.add(asset.sha256.lower())
        seen_paths.add(asset.local_path)
        for mesh_fam in fam_keys:
            seen_mesh_families_by_part[mesh_fam] = asset.partition

    for part in PARTITIONS:
        n_safe_h = sum(1 for a in m.heroes if a.partition == part and a.is_hidden_cert_safe)
        n_safe_c = sum(1 for a in m.clutter if a.partition == part and a.is_hidden_cert_safe)
        if n_safe_h < 1:
            raise ValueError(f"Hero partition {part!r} has 0 hidden-cert-safe assets")
        if n_safe_c < 4:
            raise ValueError(f"Clutter partition {part!r} has only {n_safe_c} hidden-cert-safe assets (need >= 4)")

    # 4. HDRI provenance, license, SHA-256, capture-site family firewall, uniqueness, and indoor/outdoor split
    seen_hdri_ids: set[str] = set()
    seen_hdri_slugs: set[str] = set()
    seen_hdri_shas: set[str] = set()
    seen_hdri_families_by_part: dict[str, PartitionName] = {}
    for hdri in m.hdris:
        if hdri.license not in PERMISSIVE_V5_LICENSES:
            raise ValueError(f"Disallowed license {hdri.license!r} on HDRI {hdri.hdri_id!r}")
        if not _SHA256_RE.match(hdri.sha256):
            raise ValueError(f"Invalid 64-hex SHA-256 on HDRI {hdri.hdri_id!r}: {hdri.sha256!r}")
        if not hdri.source_url.strip() or not hdri.local_path.strip():
            raise ValueError(f"Missing source_url/local_path on HDRI {hdri.hdri_id!r}")
        hdri_fam_keys = {k for k in (hdri.family_id.strip().lower(), hdri_family_id(hdri.source_slug)) if k}
        for hfam in sorted(hdri_fam_keys):
            prev_hpart = seen_hdri_families_by_part.get(hfam)
            if prev_hpart is not None and prev_hpart != hdri.partition:
                raise ValueError(
                    f"HDRI capture-site family {hfam!r} crosses partitions ({prev_hpart!r} vs {hdri.partition!r})"
                )
        if hdri.hdri_id in seen_hdri_ids:
            raise ValueError(f"Duplicate hdri_id across manifest: {hdri.hdri_id!r}")
        if hdri.source_slug in seen_hdri_slugs:
            raise ValueError(f"Duplicate HDRI source_slug across manifest: {hdri.source_slug!r}")
        if hdri.sha256.lower() in seen_hdri_shas:
            raise ValueError(f"Duplicate HDRI SHA-256 across manifest: {hdri.sha256!r}")
        if hdri.local_path in seen_paths:
            raise ValueError(f"Duplicate local_path across manifest: {hdri.local_path!r}")
        seen_hdri_ids.add(hdri.hdri_id)
        seen_hdri_slugs.add(hdri.source_slug)
        seen_hdri_shas.add(hdri.sha256.lower())
        seen_paths.add(hdri.local_path)
        for hfam in hdri_fam_keys:
            seen_hdri_families_by_part[hfam] = hdri.partition

    for part in PARTITIONS:
        p_hdris = [h for h in m.hdris if h.partition == part]
        n_in = sum(1 for h in p_hdris if h.environment == "indoor")
        n_out = sum(1 for h in p_hdris if h.environment == "outdoor")
        if n_in == 0 or n_out == 0:
            raise ValueError(
                f"HDRI partition {part!r} must include both indoor and outdoor envs (in={n_in}, out={n_out})"
            )

    total_in = sum(1 for h in m.hdris if h.environment == "indoor")
    total_out = sum(1 for h in m.hdris if h.environment == "outdoor")
    if not (28 <= total_in <= 36 and 4 <= total_out <= 12):
        raise ValueError(f"HDRI indoor/outdoor mix out of ~80/20 band: indoor={total_in}, outdoor={total_out}")

    # 5. Split-disjoint Poly Haven CC0 2K PBR surface textures (strict 14/3/3 required; zero empty bypass!)
    tex_counts = {p: sum(1 for t in m.surface_textures if t.partition == p) for p in PARTITIONS}
    if tex_counts != SURFACE_TEXTURE_PARTITION_QUOTAS:
        raise ValueError(
            f"v5 manifest surface_textures partition counts {tex_counts} != required {SURFACE_TEXTURE_PARTITION_QUOTAS}"
        )
    seen_tex_ids: set[str] = set()
    seen_tex_slugs: set[str] = set()
    seen_tex_families_by_part: dict[str, PartitionName] = {}
    seen_tex_shas: set[str] = set()
    for tex in m.surface_textures:
        if tex.license not in PERMISSIVE_V5_LICENSES:
            raise ValueError(f"Disallowed license {tex.license!r} on surface texture {tex.texture_id!r}")
        for map_label, map_sha in (
            ("albedo", tex.albedo_sha256),
            ("roughness", tex.roughness_sha256),
            ("normal_gl", tex.normal_gl_sha256),
        ):
            if not _SHA256_RE.match(map_sha):
                raise ValueError(f"Invalid {map_label} SHA-256 on surface texture {tex.texture_id!r}: {map_sha!r}")
            if map_sha.lower() in seen_tex_shas:
                raise ValueError(
                    f"Duplicate surface texture SHA-256 across manifest: {map_sha!r} ({tex.texture_id!r})"
                )
            seen_tex_shas.add(map_sha.lower())
        if tex.texture_id in seen_tex_ids:
            raise ValueError(f"Duplicate texture_id across manifest: {tex.texture_id!r}")
        if tex.source_slug in seen_tex_slugs:
            raise ValueError(f"Duplicate surface texture source_slug across manifest: {tex.source_slug!r}")
        prev_part = seen_tex_families_by_part.get(tex.family_id)
        if prev_part is not None and prev_part != tex.partition:
            raise ValueError(
                f"Surface texture family {tex.family_id!r} crosses partitions ({prev_part!r} vs {tex.partition!r})"
            )
        seen_tex_ids.add(tex.texture_id)
        seen_tex_slugs.add(tex.source_slug)
        seen_tex_families_by_part[tex.family_id] = tex.partition

    return {
        "valid": True,
        "heroes": len(m.heroes),
        "clutter": len(m.clutter),
        "hdris": len(m.hdris),
        "surface_textures": len(m.surface_textures),
        "distinct_hero_categories": len(hero_cats),
        "distinct_clutter_categories": len(clutter_cats),
        "hdris_indoor": total_in,
        "hdris_outdoor": total_out,
        "hidden_cert_safe_heroes": sum(1 for a in m.heroes if a.is_hidden_cert_safe),
        "hidden_cert_safe_clutter": sum(1 for a in m.clutter if a.is_hidden_cert_safe),
    }


def build_synthetic_test_manifest(
    *,
    asset_root: str = DEFAULT_V5_ASSET_ROOT,
    seed: int = 42,
) -> V5AssetManifest:
    """Build a deterministic offline V5AssetManifest fixture (60/40/20 + 40 HDRIs) for CPU unit testing."""
    fake_models: dict[str, dict[str, Any]] = {}
    variant_tags = ("alpha", "bravo", "charlie", "delta")
    for spec in HERO_CATEGORY_SPECS:
        cat = str(spec["category_noun"])
        kw = str(spec["keywords"][0])
        for vtag in variant_tags[:3]:
            slug = f"ph_{kw}_{cat}_{vtag}"
            fake_models[slug] = {
                "name": f"{cat} {vtag}",
                "categories": [cat],
                "tags": list(spec["keywords"]),
                "family_id": f"fam_{cat}_{vtag}",
            }
    for spec in CLUTTER_CATEGORY_SPECS:
        cat = str(spec["category_noun"])
        kw = str(spec["keywords"][0])
        for vtag in variant_tags:
            slug = f"ph_{kw}_{cat}_{vtag}"
            fake_models[slug] = {
                "name": f"{cat} {vtag}",
                "categories": [cat],
                "tags": list(spec["keywords"]),
                "family_id": f"fam_{cat}_{vtag}",
            }

    fake_hdris: dict[str, dict[str, Any]] = {}
    for idx in range(36):
        site_tag = f"{chr(ord('a') + idx // 26)}{chr(ord('a') + idx % 26)}"
        fake_hdris[f"indoor_studio_{site_tag}_01"] = {"categories": ["indoor", "studio"], "tags": ["room", "office"]}
    for idx in range(12):
        site_tag = f"{chr(ord('a') + idx // 26)}{chr(ord('a') + idx % 26)}"
        fake_hdris[f"outdoor_courtyard_{site_tag}_01"] = {
            "categories": ["outdoor", "urban"],
            "tags": ["courtyard", "street"],
        }

    plan = plan_v5_asset_selections(fake_models, [], fake_hdris, seed=seed)

    def _sha(tag: str) -> str:
        return hashlib.sha256(f"v5-test-fixture:{tag}".encode()).hexdigest()

    heroes = tuple(
        PBRMeshAsset(
            asset_id=f"hero_{idx:02d}_{item['source_slug']}",
            role="hero",
            partition=item["partition"],
            referent=item["referent"],
            category_noun=item["category_noun"],
            has_intrinsic_front=item["has_intrinsic_front"],
            local_forward_axis=(0.0, 1.0, 0.0),
            bbox_extents_m=item["extents_m"],
            license=item["license"],
            attribution=item["attribution"],
            source=item["source"],
            source_slug=item["source_slug"],
            source_url=f"https://polyhaven.com/a/{item['source_slug']}",
            local_path=f"heroes/{item['partition']}/{item['source_slug']}/{item['source_slug']}.gltf",
            sha256=_sha(f"hero:{item['source_slug']}"),
            tri_count=2600,
            requires_decimation=False,
            supports_bundle_b_subject=False,
            is_hidden_cert_safe=True,
            family_id=str(item.get("family_id") or asset_family_id(item["source_slug"])),
        )
        for idx, item in enumerate(plan["heroes"])
    )

    clutter = tuple(
        PBRMeshAsset(
            asset_id=f"clutter_{idx:02d}_{item['source_slug']}",
            role="clutter",
            partition=item["partition"],
            referent=item["referent"],
            category_noun=item["category_noun"],
            has_intrinsic_front=False,
            local_forward_axis=(0.0, 1.0, 0.0),
            bbox_extents_m=item["extents_m"],
            license=item["license"],
            attribution=item["attribution"],
            source=item["source"],
            source_slug=item["source_slug"],
            source_url=f"https://polyhaven.com/a/{item['source_slug']}",
            local_path=f"clutter/{item['partition']}/{item['source_slug']}/{item['source_slug']}.gltf",
            sha256=_sha(f"clutter:{item['source_slug']}"),
            tri_count=900,
            requires_decimation=False,
            supports_bundle_b_subject=False,
            is_hidden_cert_safe=True,
            family_id=str(item.get("family_id") or asset_family_id(item["source_slug"])),
        )
        for idx, item in enumerate(plan["clutter"])
    )

    hdris = tuple(
        HDRIAsset(
            hdri_id=f"hdri_{idx:02d}_{item['source_slug']}",
            partition=item["partition"],
            environment=item["environment"],
            license="CC0-1.0",
            source_slug=item["source_slug"],
            source_url=f"https://polyhaven.com/a/{item['source_slug']}",
            local_path=f"hdris/{item['partition']}/{item['source_slug']}_2k.hdr",
            sha256=_sha(f"hdri:{item['source_slug']}"),
            resolution="2k",
            file_format="hdr",
            family_id=str(item.get("family_id") or hdri_family_id(item["source_slug"])),
        )
        for idx, item in enumerate(plan["hdris"])
    )

    surface_textures: list[PBRSurfaceTexture] = []
    tex_idx = 0
    for part in PARTITIONS:
        for role, entries in SURFACE_TEXTURE_SLUGS_BY_PARTITION[part].items():
            for slug, family_id, repeat_m in entries:
                surface_textures.append(
                    PBRSurfaceTexture(
                        texture_id=f"tex_{tex_idx:02d}_{slug}",
                        family_id=family_id,
                        surface_role=role,
                        partition=part,
                        license="CC0-1.0",
                        source_slug=slug,
                        source_url=f"https://polyhaven.com/a/{slug}",
                        albedo_path=f"textures/{part}/{slug}/{slug}_diff_2k.jpg",
                        albedo_sha256=_sha(f"tex:{slug}:albedo"),
                        roughness_path=f"textures/{part}/{slug}/{slug}_rough_2k.jpg",
                        roughness_sha256=_sha(f"tex:{slug}:rough"),
                        normal_gl_path=f"textures/{part}/{slug}/{slug}_nor_gl_2k.jpg",
                        normal_gl_sha256=_sha(f"tex:{slug}:nor_gl"),
                        repeat_size_m=repeat_m,
                        resolution="2k",
                    )
                )
                tex_idx += 1

    return V5AssetManifest(
        schema_version="v5.0",
        asset_root=asset_root,
        heroes=heroes,
        clutter=clutter,
        hdris=hdris,
        surface_textures=tuple(surface_textures),
        seed=seed,
    )
