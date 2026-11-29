# Try-On Studio

A browser app for a clothing shop. A shopper can:

1. **Make a 3D character from a photo.** Gemini reads build, height, skin tone, hair and outfit colours and turns them into a character.
2. **Customise the character** Bitmoji-style: skin, hair colour and style, build, height, glasses.
3. **Try clothes on the animated 3D character** from the wardrobe, or print their own design on the top or bottom. The character has poses: idle, wave, walk, hands on hips, T-pose and turn.
4. **Generate a cartoon portrait** (generative AI image) and **try a real garment photo on their own photo** (AI virtual try-on).

The 3D character is a stylised model built from primitives, so it is a preview, not a photorealistic fit. The AI try-on is the photo-realistic option.

## Setup (Windows PowerShell)

No `pip install` is needed. The server uses only the Python standard library. Python 3.9 or newer is required.

```powershell
cd C:\Users\Acer\Documents\testAnimatedPy\tryon_studio
$env:GEMINI_API_KEY = "paste-your-key-here"
python server.py
```

Open `http://127.0.0.1:8001` in Chrome or Edge.

The key is read from the `GEMINI_API_KEY` environment variable. It is only set in the window where you ran the command. Do not put it in the code or in a file that goes into version control.

**Your key is currently written in plain text in `google_key.md` and `.env`.** Because it has been shown in files and chats, consider creating a new key in Google AI Studio, deleting the old one, and keeping the new key only in the environment variable.

## Models

| Use | Default model | Override |
|---|---|---|
| Photo to character (JSON) | `gemini-3.5-flash` | `GEMINI_ANALYZE_MODEL` |
| Cartoon portrait and try-on (images) | `gemini-2.5-flash-image` | `GEMINI_IMAGE_MODEL` |

Google retires models over time. If one stops working, set the matching variable to a current model name from the AI Studio model list.

**Image generation needs quota.** On the key tested while building this, every image model returned `429 exceeded your current quota`. Photo-to-character works. Portrait and try-on will work once your AI Studio project has image-generation quota or billing enabled.

## Privacy

- Photos are sent to Google's Gemini API to be analysed or edited. Tell shoppers this before they upload.
- The server does not save photos. It keeps them in memory only while handling a request.
- The server listens on `127.0.0.1` only. Do not expose it to the internet as it is. The API key is never sent to the browser.

## Body models and scanning

- **Male** (top right of the preview): Ready Player Me avatar. Idle, walk, run, rest and turn are procedural (no animation clips). Its outfit colour follows the Wardrobe colour or the AI reading.
- **Female**: Michelle. T-pose and dance use her own clips; idle, walk, run and turn are procedural.
- **Stylised**: the customisable primitive body (skin, hair, glasses, full clothing swaps).
- **Scan with webcam** (Photo tab): captures one frame and sends it to Gemini. Gemini sets gender, build, height and colours for the character.

Gemini does not create 3D meshes. A real-person 3D model from a photo needs a separate photo-to-3D service (see the project notes).

## Webcam scan: how the character is built

1. **Capture.** Scan with webcam (or choose a photo). Stand facing the camera, full body in view, arms slightly away from the body, no mask or glasses.
2. **Measure** (`static/body_measure.js`, MediaPipe Pose, in the browser). Proportions are measured in stature units: torso, shoulders, hips, upper arm, forearm, thigh and shin. The head box comes from the ear span.
3. **Describe** (Gemini, on the server). Gender, build, height, skin, hair and outfit colours.
4. **Reshape** (`static/reshape.js`). Bone lengths of the GLB change to the measured proportions. The skin moves with the bones using the same weighted skinning maths as the renderer, so there are no gaps at the joints. Each change restarts from the original model, and the factors are clamped to 0.85 to 1.2.
5. **Face.** The head is shown with the photo's face projected from the front, inside an oval mask. It is shader-only, so it is not in the exported file.
6. **Export.** Download character (.glb) writes a glTF 2.0 binary with the reshaped skeleton, skin and outfit colours. The face photo is not included.

Tested with a real full-body photo (not shipped) through measurement, reshaping and face projection. Limits:
- A photo measures lengths in 2D. Arms held out or turned change the arm lengths.
- A shin measured 20% shorter than the base model is clamped to 0.85, so the result is not an exact match.
- Likeness is limited to the face. The hair, beard and hat come from the base model.
- Ready Player Me is not used: its domains did not resolve from this machine, and it appears to be shut down.

## Body models (earlier notes)

The **Look** tab has a Body selector:

- **Stylised (customisable)**: the original primitive body with skin, hair, glasses and clothing controls.

Licences of the model files: see `static/models/LICENSE_NOTE.md`. They are Mixamo characters, so check the terms before a commercial launch.

## Files

```
server.py          HTTP server: serves the app, validates uploads, calls the AI
gemini.py          Gemini REST client (standard library)
ai.py              the 3 AI operations, fixed JSON schema, output validation
static/index.html  page layout and import map (three.js from jsDelivr)
static/styles.css  styles, dark mode, phone layout
static/app.js      3D scene, controls, wardrobe, AI calls
static/avatar3d.js stylised 3D character rig, hair styles, sleeves, poses, animation
static/glb_character.js realistic GLB bodies: loading, scaling, outfit colours
static/procedural.js   procedural walk, idle and breathing for rigged bodies
static/models/         realistic GLB models and licence note
static/catalog.js  wardrobe items and procedural fabric textures
tests/test_server.py  offline tests (mocked Gemini, no key needed)
```

## Tests

```powershell
python tests\test_server.py
```

These check validation, the HTTP routes, security headers, path traversal and the request format sent to Gemini. They do not call the real API.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/status` | | `{configured, analyzeModel, imageModel}` |
| POST | `/api/character` | `{image}` | `{blueprint}` |
| POST | `/api/portrait` | `{blueprint, photo?}` | `{image}` (data URL) |
| POST | `/api/tryon` | `{person, garment, garmentType, note?}` | `{image}` (data URL) |

Images are data URLs in JPEG, PNG or WebP format, at most 8 MB each. `garmentType` is `top`, `bottom` or `outfit`.

## Known limits

- The 3D body is made of simple shapes. Clothes are flat textures and do not drape over the body.
- AI output is an estimate. Colours and body shape can be wrong, so the shopper should check and adjust them in the Look tab.
- Gemini is billed per request. Each photo-to-character call and each image generation costs money on your account.
