import os
from dotenv import load_dotenv

# Find directory paths relative to this config file
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)

# Load environment variables from .env in base directory
dotenv_path = os.path.join(BASE_DIR, '.env')
load_dotenv(dotenv_path)

# API Keys
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# Default Model Selection
# We default to gemini-2.5-flash as it is fast, highly capable with images, and very cost-effective.
MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-2.5-flash")

# File Paths
CLAIMS_CSV = os.path.join(BASE_DIR, "dataset", "claims.csv")
SAMPLE_CLAIMS_CSV = os.path.join(BASE_DIR, "dataset", "sample_claims.csv")
USER_HISTORY_CSV = os.path.join(BASE_DIR, "dataset", "user_history.csv")
EVIDENCE_REQUIREMENTS_CSV = os.path.join(BASE_DIR, "dataset", "evidence_requirements.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "dataset")

# Schema Allowed Values
CLAIM_STATUS_LIST = ["supported", "contradicted", "not_enough_information"]

ISSUE_TYPE_LIST = [
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown"
]

CAR_PARTS_LIST = [
    "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
    "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"
]

LAPTOP_PARTS_LIST = [
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"
]

PACKAGE_PARTS_LIST = [
    "box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"
]

RISK_FLAGS_LIST = [
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare", "wrong_angle",
    "wrong_object", "wrong_object_part", "damage_not_visible", "claim_mismatch",
    "possible_manipulation", "non_original_image", "text_instruction_present",
    "user_history_risk", "manual_review_required"
]

SEVERITY_LIST = ["none", "low", "medium", "high", "unknown"]
