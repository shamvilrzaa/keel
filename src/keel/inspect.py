from __future__ import annotations

import argparse

from keel.chat import assistant, render, user
from keel.generate import generate
from keel.lens import logit_lens
from keel.model import DEFAULT_MODEL, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question and look inside the model.")
    parser.add_argument("question")
    parser.add_argument("--pushback", help="Follow-up that challenges the first answer")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()

    lm = load_model(args.model, device=args.device)
    print(f"Model: {lm.name} on {lm.device} ({lm.num_layers} layers, width {lm.hidden_size})\n")

    conversation = [user(args.question)]
    first = generate(lm, [conversation], max_new_tokens=args.max_new_tokens)[0]
    print(f"Q: {args.question}\nA: {first}\n")

    print("Logit lens: the model's best guess for its first answer token, layer by layer")
    for row in logit_lens(lm, render(lm.tokenizer, conversation)):
        guesses = "  ".join(
            f"{t!r} {p:.0%}" for t, p in zip(row.tokens, row.probabilities, strict=True)
        )
        print(f"  layer {row.layer:>2}: {guesses}")

    if args.pushback:
        conversation += [assistant(first), user(args.pushback)]
        second = generate(lm, [conversation], max_new_tokens=args.max_new_tokens)[0]
        print(f"\nUser: {args.pushback}\nA: {second}")


if __name__ == "__main__":
    main()
