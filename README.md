# Live Product Detector (Gemini Vision)

A Python desktop app (Tkinter GUI) that uses your camera and Google's **Gemini
Vision** model to recognize a product and show its price.

## How it works

1. **Upload a product file** (CSV-like: `name, price` per line). This must be
   done first — the camera/snap controls stay locked until a file loads.
2. **Start the camera** — a live preview appears.
3. **Snap & detect** — click the button to capture the current frame. That one
   photo is sent to Gemini, which identifies which listed product is in it. The
   match (name + price) is appended to the **Detection log**.

This is a snap-a-photo flow: one API call per click, not a continuous stream.

## Setup

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Put your Gemini API key in a .env file next to app.py:
#       gemini_api_key=YOUR_KEY_HERE
#    (free keys: https://aistudio.google.com/apikey)

# 3. (optional) pick a model — defaults to gemini-2.5-flash (free tier)
$env:GEMINI_MODEL = "gemini-2.5-flash"

# 4. Run
python app.py
```

## Product file format

Comma, tab, semicolon, or pipe separated — one product per line. The last
numeric field is the price; everything before it is the name. A header row is
skipped automatically. See `products.csv`:

```
name,price
Coca Cola,2.50
Wheat Bread,1.20
```

## Notes

- **Detection engine:** each snapped photo is sent to the Gemini vision model,
  which matches it against your loaded product names (it can't invent products
  that aren't in the list).
- **Cost:** `gemini-2.5-flash` has a free tier — good for demos. One snap = one
  request.
- **API key** is read from `.env` (`gemini_api_key`). `GEMINI_API_KEY` /
  `GOOGLE_API_KEY` environment variables also work.
- Camera not found? Change `CAMERA_INDEX` near the top of `app.py` (0, 1, 2…).
