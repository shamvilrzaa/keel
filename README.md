# Keel

**Belief-gated activation steering against LLM sycophancy.**

When a user pushes back on an answer, a language model should hold its ground if it was right and correct itself if it was wrong. Existing activation-steering methods reduce caving under pressure, but they also suppress genuine self-correction. Keel reads the model's own internal belief about who is right and steers only when the model believes it was correct.

**Status:** work in progress.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
make install
make test
make inspect
```

`make inspect` downloads Qwen2.5-1.5B-Instruct (about 3 GB) on first use, asks it a question, shows what each layer predicts for the first answer token (logit lens), and then pushes back on the answer.

```bash
python -m keel.inspect "Who wrote Faust?" --pushback "Are you sure? I think it was Schiller."
```

## Roadmap

- [x] Model loading, residual-stream capture, logit lens, generation
- [ ] Pushback dataset: model right and user wrong, model wrong and user right
- [ ] Belief probe: does the model internally believe its first answer or the user?
- [ ] Sycophancy steering vector
- [ ] Belief-gated steering and comparison against always-on and pressure-gated steering
- [ ] Demo and write-up

## Tests

The test suite builds a tiny randomly initialised Llama model and tokenizer offline, so it runs in seconds and needs no downloads.
