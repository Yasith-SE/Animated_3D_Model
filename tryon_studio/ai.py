"""The four AI operations, built on gemini.py. Each returns plain data for the browser.

1. analyze_person   photo -> avatar blueprint (JSON, validated against fixed enums)
2. make_portrait    blueprint (+ optional photo) -> cartoon portrait image
3. virtual_tryon    person photo + garment photo -> person wearing the garment
"""

import json
import re

import gemini
from gemini import GeminiError

# Fixed vocabularies. The 3D character only understands these values, so anything
# Gemini returns outside them is replaced with the default below.
ENUMS = {
    "gender_presentation": (["masculine", "feminine", "neutral"], "neutral"),
    "body_build": (["slim", "average", "athletic", "heavy"], "average"),
    "height_category": (["short", "average", "tall"], "average"),
    "hair_style": (["bald", "short", "medium", "long", "bun", "curly"], "short"),
    "top_type": (["t-shirt", "shirt", "hoodie", "jacket", "sweater"], "t-shirt"),
    "bottom_type": (["jeans", "trousers", "shorts"], "jeans"),
}
COLOR_FIELDS = {
    "skin_tone_hex": "#e0ac84",
    "hair_color_hex": "#3b2a1e",
    "top_color_hex": "#3c6eb4",
    "bottom_color_hex": "#3a3f4c",
}
HEX_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
MAX_TRYON_NOTE = 200


def _enum_schema(values):
    return {"type": "STRING", "enum": values}


BLUEPRINT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "gender_presentation": _enum_schema(ENUMS["gender_presentation"][0]),
        "body_build": _enum_schema(ENUMS["body_build"][0]),
        "height_category": _enum_schema(ENUMS["height_category"][0]),
        "skin_tone_hex": {"type": "STRING", "description": "Visible skin colour as #RRGGBB"},
        "hair_style": _enum_schema(ENUMS["hair_style"][0]),
        "hair_color_hex": {"type": "STRING", "description": "Hair colour as #RRGGBB"},
        "glasses": {"type": "BOOLEAN"},
        "top_type": _enum_schema(ENUMS["top_type"][0]),
        "top_color_hex": {"type": "STRING", "description": "Top colour as #RRGGBB"},
        "bottom_type": _enum_schema(ENUMS["bottom_type"][0]),
        "bottom_color_hex": {"type": "STRING", "description": "Bottom colour as #RRGGBB"},
        "summary": {"type": "STRING", "description": "One short sentence describing the visible look"},
    },
    "required": [
        "gender_presentation", "body_build", "height_category", "skin_tone_hex",
        "hair_style", "hair_color_hex", "glasses", "top_type", "top_color_hex",
        "bottom_type", "bottom_color_hex", "summary",
    ],
}

ANALYZE_PROMPT = """You are building a stylised 3D avatar for a clothing shop's try-on app.
Describe the visible appearance of the person in this photo using only the allowed values.
Use the photo for appearance only. Do not try to identify who the person is.
Body build and height are rough estimates; if the photo is cropped, make a best guess.
Colours must be hex #RRGGBB. skin_tone_hex is the visible skin tone, hair_color_hex the hair,
top_color_hex and bottom_color_hex the clothing. Set glasses to true only if glasses are clearly visible.
Return JSON only."""


def normalize_blueprint(raw):
    """Force a model answer into the fixed vocabulary. Never trust raw model output."""
    if not isinstance(raw, dict):
        raise GeminiError("The AI answer was not a JSON object.", 502)

    clean = {}
    for key, (allowed, default) in ENUMS.items():
        value = str(raw.get(key, "")).strip().lower()
        clean[key] = value if value in allowed else default

    for key, default in COLOR_FIELDS.items():
        value = str(raw.get(key, "")).strip()
        clean[key] = value.lower() if HEX_PATTERN.match(value) else default

    clean["glasses"] = raw.get("glasses") is True
    clean["summary"] = str(raw.get("summary", ""))[:200]
    return clean


def analyze_person(photo_bytes, mime):
    parts = [gemini.inline_image_part(photo_bytes, mime), {"text": ANALYZE_PROMPT}]
    config = {
        "responseMimeType": "application/json",
        "responseSchema": BLUEPRINT_SCHEMA,
        "temperature": 0.2,
    }
    data = gemini.generate(gemini.ANALYZE_MODEL, parts, config)
    text = gemini.first_text(data)
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raise GeminiError("The AI answer could not be read. Please try again.", 502) from None
    return normalize_blueprint(raw)


def _describe(bp):
    return (
        f"{bp['gender_presentation']} presentation, {bp['body_build']} build, {bp['height_category']} height. "
        f"Skin {bp['skin_tone_hex']}. Hair: {bp['hair_style']}, colour {bp['hair_color_hex']}"
        f"{', wearing glasses' if bp['glasses'] else ''}. "
        f"Wearing a {bp['top_type']} in {bp['top_color_hex']} and {bp['bottom_type']} in {bp['bottom_color_hex']}."
    )


def make_portrait(blueprint, photo=None):
    """Generate a cartoon portrait. A reference photo is optional and keeps the likeness closer."""
    bp = normalize_blueprint(blueprint)
    prompt = (
        "Create one stylised cartoon avatar of a person, in the style of a modern messaging-app "
        "Bitmoji: smooth flat shading, clean outlines, expressive eyes, full body, standing front-facing "
        "in a relaxed pose, plain soft light-grey background, no text, no logo. "
        f"Appearance: {_describe(bp)} {bp.get('summary', '')}"
    )
    parts = []
    if photo:
        photo_bytes, mime = photo
        parts.append(gemini.inline_image_part(photo_bytes, mime))
        prompt += " Keep the likeness to the reference photo: hair, face shape and build."
    parts.append({"text": prompt})
    config = {"responseModalities": ["TEXT", "IMAGE"]}
    return _image_result(gemini.generate(gemini.IMAGE_MODEL, parts, config), "The portrait")


def virtual_tryon(person, garment, garment_type, note=""):
    """Put the garment on the person in the photo. Both args are (bytes, mime) tuples."""
    person_bytes, person_mime = person
    garment_bytes, garment_mime = garment
    note = (note or "").strip()[:MAX_TRYON_NOTE]
    prompt = (
        "The first image is a photo of a person. The second image is a clothing item "
        f"({garment_type}). Edit the first image so the person is wearing this item. "
        "Keep the same person, face, hair, pose, body and background. Fit the garment naturally, "
        "with realistic folds, shadows and lighting. Output only the edited image."
    )
    if note:
        prompt += f" Extra instruction from the shopper: {note}"
    parts = [
        gemini.inline_image_part(person_bytes, person_mime),
        gemini.inline_image_part(garment_bytes, garment_mime),
        {"text": prompt},
    ]
    config = {"responseModalities": ["TEXT", "IMAGE"]}
    return _image_result(gemini.generate(gemini.IMAGE_MODEL, parts, config), "The try-on")


def _image_result(data, what):
    image = gemini.first_image(data)
    if image is None:
        text = gemini.first_text(data) if data.get("candidates") else ""
        detail = f" Model said: {text[:200]}" if text else ""
        raise GeminiError(f"{what} did not produce an image.{detail}", 422)
    mime, b64_data = image
    return {"image": f"data:{mime};base64,{b64_data}"}
