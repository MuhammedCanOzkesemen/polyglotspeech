# Running the product

Three ways, from the same locked packages and pinned models. None of them opens the page to others.

| | For | Needs |
|---|---|---|
| [scripts/trial.sh](../scripts/trial.sh) | a GitHub codespace or a Linux computer | Linux, 16 GB of memory |
| Container | a repeatable start on any computer with Docker | Docker with 16 GB of memory |
| `polyglotspeech serve` | development, or a GPU | Python 3.12 or 3.13 and uv |

## Container

```bash
docker compose up        # Polish and English; then open http://localhost:8000/
docker compose down      # stops it; the models stay in a volume
docker compose down -v   # deletes the models as well
```

Turkish has its own model: `docker compose run --service-ports polyglotspeech --route tr=bitig-large-v1@ctranslate2`.

- The first start downloads 4 GB from Hugging Face. After that it works without the internet: set `HF_HUB_OFFLINE=1`.
- The image runs on a processor. A Polish sentence takes some seconds. There is no image for a GPU.
- It runs without root rights and without Linux capabilities, on a file system that it cannot change except for `/models` and `/tmp`.
- `GET /api/health` answers as soon as the models are loaded.

[CI](../.github/workflows/container.yml) builds it, speaks Polish to it in a real browser, and starts it again without a network.

## Live text in Polish

`polyglotspeech serve --route pl=cohere-transcribe-2 --live pl` shows text while somebody speaks. It is off by default, refuses to start without
a GPU, and leaves the final text as it is: [live-text.md](live-text.md).

## A public address

The product has **no login and no encryption**, on purpose: it is made for one computer. Before anybody else can reach it, a proxy in front of it has to provide:

1. TLS. A browser gives the microphone only to `https` or `localhost`.
2. A login, and a limit of requests for each user.
3. The name of the page, given to the server as `--allow-host NAME`. Requests with other names are refused.

And its operator needs a legal basis for processing voices, a notice for the users, and a contract with the host.

## When something goes wrong

| Message | Meaning |
|---|---|
| `cannot listen on 127.0.0.1:8000` | another program uses the port; choose one with `--port` |
| `a model cannot be loaded` | no internet at the first start, or no space (about 10 GB) |
| the container ends without a message, code 137 | too little memory; Cohere needs up to 13.5 GB while loading |
| `The page has another address` | the name is not known; see `--allow-host` |
| *The server is busy* | four recordings are already waiting; the page keeps the recording for another attempt |
