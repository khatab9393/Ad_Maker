# Ad maker

Drop in one product photo and get four finished ads, for Instagram, TikTok, Facebook and YouTube. Everything runs on your own computer through Ollama and a small image model.

![Four posters made from one photo of a running shoe](docs/posters.jpg)

[Watch the 31-second video](docs/ad-maker-video.mp4) (the voice is AI-generated).

## How it works

1. `qwen3.5:2b` looks at the photo and describes the product.
2. `gemma3` plans the campaign and writes the headlines and text.
3. `qwen3.5:2b` plays a customer and scores each ad. The scores feed a simple sales forecast.
4. `sd-turbo` paints an empty background for each ad.
5. The app cuts the real product out of your photo, stands it in the scene and sets the headline.

The page takes its colors from the product.

![The campaign page after a run](docs/campaign.jpg)

## Run it

You need Python 3.12 or newer and [Ollama](https://ollama.com).

```
ollama pull qwen3.5:2b
ollama pull gemma3
pip install -r requirements.txt
python server.py
```

Then open http://127.0.0.1:8000. On Windows you can double-click `Start ad maker.bat`. The image model (about 2.5 GB) downloads the first time you make an ad.

A full run took 4 to 6 minutes on a laptop with 16 GB of memory and an RTX 3050 (4 GB), with the image model running on the CPU.

To try other models, set `VISION_LLM`, `LLM`, `AUDIENCE_LLM` or `IMAGE_MODEL` before starting.

## Good to know

- Photos on a plain background work best. If the background is busy, the app uses the whole photo.
- The audience scores and the sales forecast are simulated. The assumptions are at the top of `campaign_agent.py`.
- The poster font is Bahnschrift, which comes with Windows. Other systems get a plain fallback font.
- The sample ads are a personal demo and are not affiliated with Puma.
