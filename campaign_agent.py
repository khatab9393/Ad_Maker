"""
Local ad campaign agent. Runs entirely on this computer with Ollama + a small image model.

photo -> product brief -> strategy -> 4 ads -> simulated audience -> forecast -> lessons -> 4 finished posters

Usage:
    python server.py                                          (the app)
    python campaign_agent.py --image photo.jpg --notes "price 25 USD"
"""
import argparse
import json
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import ollama

import creative

ROOT = Path(__file__).resolve().parent
VISION_LLM = os.getenv("VISION_LLM", "qwen3.5:2b")  # reads the photo
LLM = os.getenv("LLM", "gemma3:latest")             # strategy, copy, audience, lessons
AUDIENCE_LLM = os.getenv("AUDIENCE_LLM", "qwen3.5:2b")  # judges the ads; a different model from the writer
OUT_DIR = ROOT / "runs"
PLAYBOOK_FILE = ROOT / "playbook.json"

# Rough planning numbers for the forecast: cost per 1000 views (USD), and click rate for a weak / strong ad (%).
CHANNELS = {
    "Instagram": {"cpm": 9.0, "ctr": (0.5, 1.8), "angle": "desire: how it looks and how it makes you feel",
                  "body": "Describe how it looks, using one visible detail."},
    "TikTok": {"cpm": 7.0, "ctr": (0.6, 2.0), "angle": "humour: a cheeky, relatable truth about daily life",
               "body": "Make a small joke about the customer's day. Do not describe the product's looks."},
    "Facebook": {"cpm": 8.0, "ctr": (0.6, 1.9), "angle": "relief: a small everyday annoyance this product ends",
                 "body": "Name the annoyance, then say how the owner's main selling point fixes it. Do not describe looks."},
    "YouTube": {"cpm": 10.0, "ctr": (0.4, 1.3), "angle": "ambition: a bold challenge to the viewer",
                "body": "Dare the viewer to do one specific thing this week. Do not describe the product's looks."},
}
AD_BUDGET = 100.0  # per ad, for the 7 simulated days
UNIT_COST_SHARE = 0.4  # assumed cost of making one unit, as a share of its price
CONVERSION = (0.8, 2.6)  # % of clicks that buy, weak / strong ad

BANNED = re.compile(
    r"revolutionary|game.?changer|cutting.edge|elevate|unleash|ultimate|unmatched|pure comfort|seamless|innovative|next.level|step up your|"
    r"like never before|sunshine|will thank you|pain|cramp|fatigue|blister|injur|\bach(e|es|ing)\b|% off|discount|free shipping|limited time|guarantee|best.selling|award", re.I)
# Headlines small models fall back on: lists of fragments, filler openers.
LAZY = re.compile(r"cloud|[.…:;]\s*\S|^(just|finally|seriously|simply|feel|your feet)\b", re.I)
PEOPLE = re.compile(r"\b(people|person|man|woman|men|women|runner|user|hand|hands|child|kids|crowd|wearing|holding)s?\b", re.I)
FALLBACK_PLACES = ["wet asphalt street at dawn, soft pink light", "bare concrete floor and painted wall, hard sun",
                   "wooden table by a window, morning sun", "rooftop at dusk, city lights far away"]
# Old lessons that push the model to invent reviews, or that are not about writing at all.
USELESS_LESSON = re.compile(r"testimonial|review|influencer|user-generated|social proof|A/B|analytics|quiz|poll|mobile", re.I)


# ---------------------------------------------------------------- Ollama
def obj(**props):
    return {"type": "object", "properties": props, "required": list(props)}


def arr(items, n=None):
    return {"type": "array", "items": items, **({"minItems": n, "maxItems": n} if n else {})}


def text(limit):
    return {"type": "string", "maxLength": limit}


STR, INT, NUM = text(220), {"type": "integer"}, {"type": "number"}


def ask(prompt, schema, system="", model=None, temperature=0.7, images=None, tokens=700):
    """Ask a local model for JSON that must match the schema. Retries if the answer is cut off."""
    model = model or LLM
    msg = {"role": "user", "content": prompt}
    if images:
        msg["images"] = [str(i) for i in images]
    extra = {"think": False} if model.startswith("qwen3") else {}
    err = None
    for attempt in range(3):
        try:
            r = ollama.chat(
                model=model, messages=([{"role": "system", "content": system}] if system else []) + [msg],
                format=schema, options={"temperature": temperature, "num_predict": tokens, "num_ctx": 4096}, **extra)
            data = json.loads(r["message"]["content"])
            missing = [k for k in schema["required"] if k not in data]
            if not missing:
                return data
            err = f"missing {missing}"
        except (json.JSONDecodeError, ollama.ResponseError) as e:
            err = e
            if getattr(e, "status_code", None) == 404:
                raise RuntimeError(f"Ollama does not have the model {model}. Run: ollama pull {model}") from e
        except ConnectionError as e:
            raise RuntimeError("Ollama is not running. Open the Ollama app, then try again.") from e
    raise RuntimeError(f"{model} gave no usable answer after 3 tries ({err})")


def unload(*models):
    """Give the memory back before the next model loads."""
    for m in set(models):
        try:
            ollama.generate(model=m, prompt="", keep_alive=0)
        except Exception:
            pass


def repeats(text, earlier, n=3):
    """True if text shares a run of n words with any earlier ad."""
    def runs(t):
        w = re.findall(r"[a-z']+", t.lower())
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return any(runs(text) & runs(e) for e in earlier)


def clean(s):
    s = re.sub(r"<[^>]*>|\*", "", str(s)).replace("’", "'").replace("‘", "'")
    s = re.sub(r'["“”]', "", s) if len(re.findall(r'["“”]', s)) % 2 else s
    s = s.replace("—", ", ").replace("–", "-").replace(" ,", ",")
    s = re.sub(r"\bseriously,\s*|,?\s*\bseriously\b\.?", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).replace("..", ".").replace("?,", "?").replace("!,", "!").strip().strip('"').strip()


# ---------------------------------------------------------------- playbook (what earlier campaigns taught it)
def load_playbook():
    if PLAYBOOK_FILE.exists():
        return json.loads(PLAYBOOK_FILE.read_text(encoding="utf-8"))
    return {"lessons": [], "runs": []}


def save_playbook(pb):
    PLAYBOOK_FILE.write_text(json.dumps(pb, indent=2), encoding="utf-8")


def useful_lessons(pb):
    return [l for l in pb["lessons"] if not USELESS_LESSON.search(l)][-6:]


# ---------------------------------------------------------------- the steps
def read_photo(path, notes):
    d = ask(
        "Describe the product in this photo for an advertising team.\n"
        "name: what it is, 2-4 words. brand: only if a logo or the owner's notes identify it, otherwise empty.\n"
        "look: one sentence on shape, material and colours you can see. Do not invent specs or technology.\n"
        + (f"The owner's notes (trust these over the photo): {notes}" if notes else ""),
        obj(name=STR, brand=STR, category=STR, look=STR), model=VISION_LLM, images=[path], temperature=0.1, tokens=300)
    return {k: clean(v) for k, v in d.items()}


def read_text(notes):
    d = ask(f"Summarise this product for an advertising team. Add nothing that is not there; leave brand empty if none is given.\n\n{notes}",
            obj(name=STR, brand=STR, category=STR, look=STR), temperature=0.1, tokens=300)
    return {k: clean(v) for k, v in d.items()}


def facts(product, notes):
    return (f"Product: {product['name']}\nBrand: {product['brand'] or 'unknown'}\nLooks like: {product['look']}\n"
            f"Owner's notes: {notes or 'none'}")


def stated_price(notes):
    m = re.search(r"(?:\$|usd|€|£)\s*(\d+(?:[.,]\d{1,2})?)|(\d+(?:[.,]\d{1,2})?)\s*(?:\$|usd|dol+[ae]rs?|€|£|euros?)", notes or "", re.I)
    return float((m.group(1) or m.group(2)).replace(",", ".")) if m else None


def plan(product, notes, pb):
    lessons = "\n".join(f"- {l}" for l in useful_lessons(pb)) or "- none yet"
    for attempt in range(3):
        d = ask(
            f"{facts(product, notes)}\n\nLessons from earlier campaigns:\n{lessons}\n\n"
            "Plan a small ad campaign. audience: one specific kind of person, under 14 words. "
            "promise: the one thing the campaign says, one complete plain sentence under 9 words that starts with a verb, not a list of fragments. tone: 3 words. "
            "price: a realistic retail price in USD. "
            "places: 4 different real places this product would be used, each under 10 words: place, surface, light. "
            "Example: wooden cafe table by a window, morning sun. Places are empty: no people, no product.",
            obj(audience=STR, promise=STR, tone=STR, price=NUM, places=arr(STR, 4)),
            system="You are a senior ad strategist. You are concrete and brief.", temperature=0.5, tokens=300)
        if not BANNED.search(d["promise"]):
            break
    d["promise"] = clean(d["promise"])
    price = stated_price(notes)
    d["price_stated"] = price is not None
    d["price"] = price or max(float(d["price"]), 1.0)
    d["unit_cost"] = round(d["price"] * UNIT_COST_SHARE, 2)
    d["places"] = [FALLBACK_PLACES[i] if PEOPLE.search(p) else clean(p) for i, p in enumerate(d["places"])]
    return d


GOOD = """Examples of the standard, for other products:
Umbrella: Rain is someone else's problem
Coffee: Be nice by 8 a.m.
Backpack: Carry on, carry everything
Headphones: Your neighbour bought a drum kit"""


def write_ad(product, notes, strategy, channel, written, pb):
    """Two passes: brainstorm headlines, then judge them cold and write the ad for the winner."""
    brief = (f"{facts(product, notes)}\nAudience: {strategy['audience']}\nPromise: {strategy['promise']}\n"
             f"This is a {channel} ad. Angle: {CHANNELS[channel]['angle']}.")
    system = "You are a copywriter known for short, witty, honest ads. You use plain spoken words."
    used = {a["headline"].lower() for a in written}
    pool = []
    for attempt in range(2):
        d = ask(f"{brief}\n\nWrite 6 very different headlines of 2 to 6 words. Each must make sense on its own to a stranger, "
                f"be specific to a moment in the customer's life, and avoid cliches. One flowing phrase each, never a list of fragments. "
                f"Do not name colours, materials, the price or the brand. No health promises, no invented facts.\n\n{GOOD}\n\n"
                f"Already used: {', '.join(used) or 'nothing'}. Do not repeat their words.",
                obj(headlines=arr(text(45), 6)), system=system, temperature=0.95, tokens=200)
        pool += [h for h in (clean(x).rstrip(".!") for x in d["headlines"])
                 if 2 <= len(h.split()) <= 7 and len(h) < 45 and not BANNED.search(h) and not LAZY.search(h) and h.lower() not in used]
        if len(pool) >= 3:
            break
    pool = list(dict.fromkeys(pool)) or [strategy["promise"].rstrip(".")]
    numbered = "\n".join(f"{i}. {h}" for i, h in enumerate(pool, 1))
    said = " / ".join(f"{a['body']} {a['cta']}" for a in written) or "nothing"
    best = None
    for attempt in range(4):
        d = ask(f"{brief}\n\nCandidate headlines:\n{numbered}\n\n"
                "pick: the number of the one a stranger would repeat to a friend: funny, vivid or surprising, not a slogan.\n"
                'body: 1 or 2 short sentences, under 22 words, that carry on from that headline without repeating it, and talk to "you". '
                f"{CHANNELS[channel]['body']} "
                "Never invent specs, discounts, reviews or results.\n"
                f"Already said in other ads, so say something else: {said}\n"
                "cta: 2 or 3 words, starting with a verb.",
                obj(pick=INT, body=text(170), cta=text(24)), system=system, temperature=0.6 + 0.15 * attempt, tokens=200)
        i = min(max(int(d["pick"]), 1), len(pool)) - 1
        ad = {"headline": pool[i], "body": clean(d["body"]), "cta": clean(d["cta"]).rstrip(".!"),
              "options": pool[:i] + pool[i + 1:]}
        if ad["body"].lower().startswith(ad["headline"].lower()):
            ad["body"] = ad["body"][len(ad["headline"]):].lstrip(" .,!?-") or ad["body"]
        ad["body"] = ad["body"][:1].upper() + ad["body"][1:]
        # if every try breaks a rule, keep the one that at least makes no banned claim
        if best is None or (BANNED.search(best["body"]) and not BANNED.search(ad["body"])):
            best = ad
        if (len(ad["body"].split()) <= 28 and len(ad["cta"].split()) <= 4 and not BANNED.search(ad["body"])
                and not repeats(ad["body"], [a["body"] for a in written])
                and ad["cta"].lower() not in {a["cta"].lower() for a in written}):
            best = ad
            break
    if BANNED.search(best["body"]):
        best["body"] = strategy["promise"].rstrip(".") + "."
    return {"channel": channel, "scene": strategy["places"][len(written)], **best}


def audience(product, strategy, ads):
    """A simulated viewer reacts to each ad. The model only judges the writing; the money is worked out below."""
    listing = "\n".join(f"{i}. [{a['channel']}] {a['headline']} | {a['body']} | {a['cta']}" for i, a in enumerate(ads, 1))
    d = ask(
        f"You are: {strategy['audience']}. You are scrolling and see these ads for {product['name']}:\n{listing}\n\n"
        "Score each ad from 0 to 100 for how likely you are to stop and click. Be picky and use the whole range: "
        "vague or cliched ads score under 45, clear and surprising ones over 75. No two scores the same. "
        "reaction: what you honestly think, first person, under 14 words.\n"
        "Then give 2 lessons for writing better ads for OTHER products, each under 16 words, "
        "based on the difference between the best and worst ad here.",
        obj(ads=arr(obj(score=INT, reaction=text(110)), len(ads)), lessons=arr(text(130), 2)), model=AUDIENCE_LLM, temperature=0.6, tokens=600)
    for a, r in zip(ads, d["ads"]):
        a["score"] = min(max(int(r["score"]), 0), 100)
        a["reaction"] = clean(r["reaction"])
    return [clean(l) for l in d["lessons"]]


def forecast(strategy, ads):
    """Plain arithmetic from the scores and the planning numbers at the top of this file."""
    total = {"spend": 0.0, "views": 0, "clicks": 0, "orders": 0.0, "revenue": 0.0, "profit": 0.0}
    for a in ads:
        ch, s = CHANNELS[a["channel"]], a["score"] / 100
        views = AD_BUDGET / ch["cpm"] * 1000
        ctr = ch["ctr"][0] + (ch["ctr"][1] - ch["ctr"][0]) * s
        clicks = views * ctr / 100
        orders = clicks * (CONVERSION[0] + (CONVERSION[1] - CONVERSION[0]) * s) / 100
        revenue = orders * strategy["price"]
        a["result"] = {"views": round(views), "ctr": round(ctr, 2), "clicks": round(clicks), "orders": round(orders, 1),
                       "revenue": round(revenue, 2)}
        for k, v in (("spend", AD_BUDGET), ("views", views), ("clicks", clicks), ("orders", orders), ("revenue", revenue),
                     ("profit", revenue - orders * strategy["unit_cost"] - AD_BUDGET)):
            total[k] += v
    total["return"] = total["revenue"] / total["spend"]
    return {k: round(v, 2) for k, v in total.items()}


# ---------------------------------------------------------------- run everything
def run_campaign(notes="", photo=None, run_id=None, emit=None):
    """Runs one campaign. emit(kind, **data) is called as each piece is ready."""
    run_id = run_id or uuid.uuid4().hex[:8]
    outdir = OUT_DIR / f"web_{run_id}"
    outdir.mkdir(parents=True, exist_ok=True)
    log = []

    def send(kind, **data):
        log.append({"type": kind, **data})
        if emit:
            emit(kind, **data)

    def url(p):
        return "/files/" + Path(p).resolve().relative_to(ROOT).as_posix()

    pb = load_playbook()
    cut, colors, photo_copy = None, ["#3B5BDB", "#F08C4A"], None

    if photo:
        photo_copy = Path(shutil.copy(photo, outdir / f"product_photo{Path(photo).suffix}"))
        send("photo", url=url(photo_copy))
        cut = creative.cut_out(photo_copy)
        colors = creative.palette(cut or creative.Image.open(photo_copy))
        if cut:
            cut.save(outdir / "cutout.png")
        send("colors", colors=colors, cutout=url(outdir / "cutout.png") if cut else None)
        send("step", step="read")
        product = read_photo(photo_copy, notes)
        unload(VISION_LLM)
    else:
        send("colors", colors=colors, cutout=None)
        send("step", step="read")
        product = read_text(notes)
    send("product", **product)

    send("step", step="plan")
    strategy = plan(product, notes, pb)
    send("strategy", lessons_used=len(useful_lessons(pb)), **strategy)

    ads = []
    for i, channel in enumerate(CHANNELS):
        send("step", step="write", n=i + 1)
        ads.append(write_ad(product, notes, strategy, channel, ads, pb))
        send("ad", i=i, **ads[-1])

    send("step", step="test")
    unload(LLM)
    lessons = audience(product, strategy, ads)
    total = forecast(strategy, ads)
    for i, a in enumerate(ads):
        send("score", i=i, score=a["score"], reaction=a["reaction"], result=a["result"])
    send("forecast", **total)
    send("lessons", lessons=lessons)
    unload(AUDIENCE_LLM)

    painter = None
    for i, a in enumerate(ads):
        send("step", step="paint", n=i + 1)
        scene = None
        if cut or not photo_copy:
            painter = painter or creative.Backdrops()
            scene = painter.paint(a["scene"], seed=int(run_id[:6], 16) + i if re.fullmatch(r"[0-9a-f]+", run_id) else i)
            scene.save(outdir / f"scene_{i + 1}.png")
        if photo_copy:
            img = creative.poster(a, i, cut, photo_copy, scene, colors, product["brand"])
        else:  # no photo to show: let the scene carry the ad
            img = creative.poster(a, i, None, outdir / f"scene_{i + 1}.png", scene, colors, product["brand"])
        path = outdir / f"ad_{i + 1}_{a['channel'].lower()}.png"
        img.save(path)
        a["poster"] = url(path)
        send("poster", i=i, url=a["poster"])
    if painter:
        painter.close()

    pb["lessons"] = list(dict.fromkeys(pb["lessons"] + lessons))[-20:]
    avg = round(sum(a["score"] for a in ads) / len(ads), 1)
    pb["runs"].append({"product": product["name"], "avg_score": avg, "forecast_revenue": total["revenue"]})
    save_playbook(pb)
    log.append({"type": "done", "id": run_id})
    (outdir / "campaign.json").write_text(json.dumps({
        "id": run_id, "created": datetime.now().isoformat(timespec="seconds"), "models": [VISION_LLM, LLM, AUDIENCE_LLM, creative.IMAGE_MODEL],
        "product": product, "notes": notes, "strategy": strategy, "ads": ads, "forecast": total, "lessons": lessons, "events": log,
    }, indent=2), encoding="utf-8")
    if emit:
        emit("done", id=run_id)
    return outdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="path to a product photo")
    ap.add_argument("--notes", default="", help="what the photo can't show: name, price, features")
    args = ap.parse_args()
    if not args.image and not args.notes:
        ap.error("give --image, --notes, or both")
    out = run_campaign(args.notes, args.image, emit=lambda kind, **d: print(kind, d, flush=True))
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
