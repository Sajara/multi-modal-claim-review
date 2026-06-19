import os
import csv
import json
import hashlib
import time
import PIL.Image
from typing import Dict, Any, List, Tuple
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

import code.config as config

# Define expected JSON response schema using Pydantic
class ClaimReviewJSON(BaseModel):
    evidence_standard_met: bool = Field(description="Whether the image set is sufficient to evaluate the claim.")
    evidence_standard_met_reason: str = Field(description="Short reason for the evidence decision.")
    risk_flags: List[str] = Field(description="List of risk flags observed. If none, include only 'none'.")
    issue_type: str = Field(description="Visible issue type. Must be from the allowed issue_type list.")
    object_part: str = Field(description="Relevant object part. Must be from the allowed object_part list for this object type.")
    claim_status: str = Field(description="Final decision: supported, contradicted, or not_enough_information.")
    claim_status_justification: str = Field(description="Concise image-grounded explanation; mention relevant image IDs.")
    supporting_image_ids: List[str] = Field(description="Image IDs supporting the decision (e.g. ['img_1']). Use empty list if none.")
    valid_image: bool = Field(description="Whether the image set is usable for automated review.")
    severity: str = Field(description="Estimated severity: none, low, medium, high, or unknown.")

class ClaimReviewPipeline:
    def __init__(self, use_cache: bool = True, cache_path: str = "run_cache.json"):
        # Initialize Gemini Client
        if not config.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY environment variable is not set. Please set it in your .env file.")
        
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.use_cache = use_cache
        self.cache_path = os.path.join(config.BASE_DIR, cache_path)
        self.cache = self._load_cache()
        
        # Load user history and evidence requirements
        self.user_history = self._load_user_history()
        self.evidence_requirements = self._load_evidence_requirements()

    def _load_cache(self) -> Dict[str, Any]:
        if self.use_cache and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Failed to load cache: {e}. Starting fresh.")
        return {}

    def _save_cache(self):
        if self.use_cache:
            try:
                # Ensure parent dir exists
                os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
                with open(self.cache_path, "w", encoding="utf-8") as f:
                    json.dump(self.cache, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"Warning: Failed to save cache: {e}")

    def _get_cache_key(self, user_id: str, image_paths: str, user_claim: str, claim_object: str) -> str:
        # Generate a unique hash key for caching
        content = f"{user_id}||{image_paths}||{user_claim}||{claim_object}"
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    def _load_user_history(self) -> Dict[str, Dict[str, Any]]:
        history = {}
        if not os.path.exists(config.USER_HISTORY_CSV):
            print(f"Warning: user_history.csv not found at {config.USER_HISTORY_CSV}")
            return history
        
        with open(config.USER_HISTORY_CSV, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                history[row["user_id"]] = {
                    "past_claim_count": int(row["past_claim_count"]),
                    "accept_claim": int(row["accept_claim"]),
                    "manual_review_claim": int(row["manual_review_claim"]),
                    "rejected_claim": int(row["rejected_claim"]),
                    "last_90_days_claim_count": int(row["last_90_days_claim_count"]),
                    "history_flags": row["history_flags"],
                    "history_summary": row["history_summary"]
                }
        return history

    def _load_evidence_requirements(self) -> List[Dict[str, str]]:
        reqs = []
        if not os.path.exists(config.EVIDENCE_REQUIREMENTS_CSV):
            print(f"Warning: evidence_requirements.csv not found at {config.EVIDENCE_REQUIREMENTS_CSV}")
            return reqs
        
        with open(config.EVIDENCE_REQUIREMENTS_CSV, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                reqs.append({
                    "requirement_id": row["requirement_id"],
                    "claim_object": row["claim_object"],
                    "applies_to": row["applies_to"],
                    "minimum_image_evidence": row["minimum_image_evidence"]
                })
        return reqs

    def _get_user_history_context(self, user_id: str) -> Dict[str, Any]:
        # Return user history or a default for new/unknown users
        if user_id in self.user_history:
            return self.user_history[user_id]
        return {
            "past_claim_count": 0,
            "accept_claim": 0,
            "manual_review_claim": 0,
            "rejected_claim": 0,
            "last_90_days_claim_count": 0,
            "history_flags": "none",
            "history_summary": "New user with no prior claim history"
        }

    def _get_relevant_requirements(self, claim_object: str) -> List[Dict[str, str]]:
        # Filter requirements that apply to this object type or "all"
        relevant = []
        for req in self.evidence_requirements:
            if req["claim_object"] in (claim_object, "all"):
                relevant.append(req)
        return relevant

    def _validate_and_sanitize(self, data: Dict[str, Any], claim_object: str, user_history_flags: str) -> Dict[str, Any]:
        # Standardize evidence_standard_met and valid_image to string format "true" / "false"
        std_data = {}
        
        # 1. evidence_standard_met
        evidence_met = data.get("evidence_standard_met")
        if isinstance(evidence_met, str):
            evidence_met = evidence_met.lower() == "true"
        std_data["evidence_standard_met"] = "true" if bool(evidence_met) else "false"

        # 2. evidence_standard_met_reason
        std_data["evidence_standard_met_reason"] = str(data.get("evidence_standard_met_reason", "")).strip()

        # 3. claim_status
        status = str(data.get("claim_status", "not_enough_information")).strip().lower()
        if status not in config.CLAIM_STATUS_LIST:
            status = "not_enough_information"
        std_data["claim_status"] = status

        # 4. issue_type
        issue = str(data.get("issue_type", "unknown")).strip().lower()
        if issue not in config.ISSUE_TYPE_LIST:
            issue = "unknown"
        std_data["issue_type"] = issue

        # 5. object_part
        part = str(data.get("object_part", "unknown")).strip().lower()
        allowed_parts = []
        if claim_object == "car":
            allowed_parts = config.CAR_PARTS_LIST
        elif claim_object == "laptop":
            allowed_parts = config.LAPTOP_PARTS_LIST
        elif claim_object == "package":
            allowed_parts = config.PACKAGE_PARTS_LIST
        
        if part not in allowed_parts:
            part = "unknown"
        std_data["object_part"] = part

        # 6. claim_status_justification
        std_data["claim_status_justification"] = str(data.get("claim_status_justification", "")).strip()

        # 7. supporting_image_ids
        supp_images = data.get("supporting_image_ids", [])
        if isinstance(supp_images, str):
            # Split if string
            supp_images = [img.strip() for img in supp_images.replace(";", ",").split(",") if img.strip()]
        
        # Clean image IDs
        clean_supp_images = []
        for img in supp_images:
            img_clean = str(img).strip().split(".")[0]  # strip extension
            if img_clean:
                clean_supp_images.append(img_clean)
        
        if not clean_supp_images or status == "not_enough_information":
            std_data["supporting_image_ids"] = "none"
        else:
            std_data["supporting_image_ids"] = ";".join(clean_supp_images)

        # 8. valid_image
        valid = data.get("valid_image")
        if isinstance(valid, str):
            valid = valid.lower() == "true"
        std_data["valid_image"] = "true" if bool(valid) else "false"

        # 9. severity
        sev = str(data.get("severity", "unknown")).strip().lower()
        if sev not in config.SEVERITY_LIST:
            sev = "unknown"
        std_data["severity"] = sev

        # 10. risk_flags
        r_flags = data.get("risk_flags", [])
        if isinstance(r_flags, str):
            r_flags = [flag.strip() for flag in r_flags.replace(";", ",").split(",") if flag.strip()]
        
        # Standardize and filter risk flags
        clean_r_flags = []
        for flag in r_flags:
            flag_clean = str(flag).strip().lower()
            if flag_clean in config.RISK_FLAGS_LIST and flag_clean != "none":
                clean_r_flags.append(flag_clean)

        # Merge user history risk flags if present
        hist_flags_list = [f.strip().lower() for f in user_history_flags.split(";") if f.strip()]
        for h_flag in hist_flags_list:
            if h_flag in config.RISK_FLAGS_LIST and h_flag != "none" and h_flag not in clean_r_flags:
                clean_r_flags.append(h_flag)

        # Ensure that if evidence standards are NOT met or claim is contradicted, appropriate flags are listed
        if std_data["evidence_standard_met"] == "false" and "manual_review_required" not in clean_r_flags:
            clean_r_flags.append("manual_review_required")
            
        if not clean_r_flags:
            std_data["risk_flags"] = "none"
        else:
            std_data["risk_flags"] = ";".join(clean_r_flags)

        return std_data

    def evaluate_claim(self, user_id: str, image_paths: str, user_claim: str, claim_object: str, retries: int = 3) -> Dict[str, Any]:
        # Caching logic
        cache_key = self._get_cache_key(user_id, image_paths, user_claim, claim_object)
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        # Load user history and requirements
        user_history = self._get_user_history_context(user_id)
        requirements = self._get_relevant_requirements(claim_object)

        # Prepare images
        images = []
        image_ids = []
        
        # Parse image paths
        paths_list = [p.strip() for p in image_paths.split(";") if p.strip()]
        for p in paths_list:
            # Construct absolute path
            abs_path = os.path.join(config.BASE_DIR, p)
            img_id = os.path.basename(p).split(".")[0]
            image_ids.append(img_id)
            
            if os.path.exists(abs_path):
                try:
                    img = PIL.Image.open(abs_path)
                    images.append(img)
                except Exception as e:
                    print(f"Error opening image {abs_path}: {e}")
            else:
                # Try prepending 'dataset/' since CSV paths start with 'images/'
                alt_path = os.path.join(config.BASE_DIR, "dataset", p)
                if os.path.exists(alt_path):
                    try:
                        img = PIL.Image.open(alt_path)
                        images.append(img)
                    except Exception as e:
                        print(f"Error opening image {alt_path}: {e}")
                else:
                    print(f"Warning: Image file not found at {abs_path} or {alt_path}")

        # Format requirements for prompt
        req_text = ""
        for r in requirements:
            req_text += f"- [{r['requirement_id']}] Applies to: {r['applies_to']}. Rule: {r['minimum_image_evidence']}\n"

        # Format user history
        history_text = (
            f"User Summary: {user_history['history_summary']}\n"
            f"Prior Claims: {user_history['past_claim_count']} (Accepted: {user_history['accept_claim']}, "
            f"Manual Review: {user_history['manual_review_claim']}, Rejected: {user_history['rejected_claim']})\n"
            f"History Flags: {user_history['history_flags']}"
        )

        # Map allowed object parts
        parts_list = []
        if claim_object == "car":
            parts_list = config.CAR_PARTS_LIST
        elif claim_object == "laptop":
            parts_list = config.LAPTOP_PARTS_LIST
        elif claim_object == "package":
            parts_list = config.PACKAGE_PARTS_LIST

        # Construct Prompt
        prompt = f"""You are an expert multi-modal claim review agent.
Review the following damage claim details and inspect the attached image evidence.

=== CLAIM DETAILS ===
Claim Object Type: {claim_object}
User Claim Conversation:
{user_claim}

=== USER HISTORY ===
{history_text}

=== EVIDENCE REQUIREMENTS ===
{req_text}

=== ATTACHED IMAGES ===
We have attached {len(images)} image(s) for this claim.
The image IDs corresponding to the attached images in order are: {", ".join(image_ids)}.
Analyze the images and match their visual content against the claim and requirements.

=== ALLOWED VALUES REFERENCE ===
- issue_type MUST be one of: {config.ISSUE_TYPE_LIST}
- object_part MUST be one of: {parts_list}
- claim_status MUST be one of: {config.CLAIM_STATUS_LIST}
- severity MUST be one of: {config.SEVERITY_LIST}
- risk_flags MUST be subset of: {config.RISK_FLAGS_LIST}

=== TASKS ===
1. Extract the actual damage claim and object part described in the conversation.
2. Check if the submitted images show the relevant object and part clearly (evidence standard met).
3. Identify the visible issue type and object part in the images.
4. Verify if the visual evidence supports the user's claim, contradicts it (e.g. shows different part, different object, different damage type, or no damage at all), or lacks information.
5. Select the supporting image IDs (from {image_ids}) that justify your decision.
6. Identify image quality, mismatch, or authenticity risks (e.g., blurry_image, low_light_or_glare, wrong_object, wrong_object_part, claim_mismatch, text_instruction_present).
7. Estimate severity.
8. Write a clear, concise justification.

Output a structured JSON response matching the ClaimReviewJSON schema.
"""

        # Call Gemini API with Retries
        success = False
        parsed_result = {}
        
        # Throttle to respect free-tier rate limit (5 RPM = 1 request per 12s)
        INTER_REQUEST_DELAY = 13  # seconds between calls
        RATE_LIMIT_RETRY_DELAY = 35  # seconds to wait on 429

        for attempt in range(retries):
            try:
                # We call the Gemini API
                response = self.client.models.generate_content(
                    model=config.MODEL_NAME,
                    contents=[prompt, *images] if images else [prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ClaimReviewJSON,
                        temperature=0.1,
                    )
                )

                # Parse JSON
                parsed_result = json.loads(response.text)
                success = True
                # Throttle between successful calls
                time.sleep(INTER_REQUEST_DELAY)
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait = RATE_LIMIT_RETRY_DELAY
                    print(f"Rate limit hit on attempt {attempt+1}/{retries}. Waiting {wait}s before retry...")
                    time.sleep(wait)
                else:
                    print(f"Error calling VLM API on attempt {attempt+1}/{retries}: {e}")
                    time.sleep(2 ** attempt)

        # Handle failure fallback
        if not success:
            print(f"API failed after {retries} attempts for User {user_id}. Using fallback values.")
            parsed_result = {
                "evidence_standard_met": False,
                "evidence_standard_met_reason": "API execution failure or timeout.",
                "risk_flags": ["manual_review_required"],
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "API request failed. Requires manual review.",
                "supporting_image_ids": [],
                "valid_image": False,
                "severity": "unknown"
            }

        # Sanitize and validate against rules
        sanitized_result = self._validate_and_sanitize(parsed_result, claim_object, user_history["history_flags"])
        
        # Merge input fields as requested by output schema
        final_result = {
            "user_id": user_id,
            "image_paths": image_paths,
            "user_claim": user_claim,
            "claim_object": claim_object,
            **sanitized_result
        }

        # Cache result
        if success:
            self.cache[cache_key] = final_result
            self._save_cache()

        return final_result
