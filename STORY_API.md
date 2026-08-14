# Secure Modal story API

This deploys the 10.9-million-parameter positive story model as one authenticated Modal endpoint.

The 42 MB weight file is baked into the image. Runtime containers do not download weights from Hugging Face.

Live endpoint:

```text
https://thoriqakbar0--tiny-no-a-stories.modal.run
```

## Security boundary

- Modal proxy authentication rejects unauthorized requests before inference starts.
- The endpoint accepts only `POST` with one `prompt` string.
- Prompts are trimmed, limited to 500 characters, and checked for control characters.
- Unknown fields are rejected, so callers cannot raise the compute budget.
- The app does not log or return the caller's prompt.
- The decoder verifies its English-only, no-`a`, positive-story contract before returning.
- Proxy tokens belong on a trusted server. Never embed them in browser JavaScript.

## Deploy

```bash
cd /Users/thor/Documents/Codex/2026-08-14/what/outputs/tinystories-modal-sweep
modal deploy story_api.py
```

The deployment output provides the endpoint URL. You can also find it with:

```bash
modal app list
```

## Create a client token

Create a dedicated Modal proxy token and store its one-time secret safely:

```bash
modal workspace proxy-tokens create
```

The endpoint expects the token ID and secret through `Modal-Key` and `Modal-Secret` headers.

## Call from a trusted server

```bash
export MODAL_STORY_URL='https://YOUR-ENDPOINT.modal.run'
export MODAL_PROXY_TOKEN_ID='wk-...'
export MODAL_PROXY_TOKEN_SECRET='ws-...'
node story_api_client.mjs 'one robot loses one gift'
```

For a web product, call Modal from your own server route. The browser calls your route without receiving the Modal token.

## Direct request

```bash
curl --fail-with-body \
  -H "Modal-Key: $MODAL_PROXY_TOKEN_ID" \
  -H "Modal-Secret: $MODAL_PROXY_TOKEN_SECRET" \
  -H 'Content-Type: application/json' \
  --data '{"prompt":"one robot loses one gift"}' \
  "$MODAL_STORY_URL"
```

## Response

```json
{
  "story": "once there lived one robot in the river...",
  "model": "tiny-no-a-story-10.9m",
  "model_sha256": "41f9b31dc88c0ff02fc02a3dd373c8231c8a5c0fd1e84bd06252b81ad97b51c2",
  "constraints": {
    "english_words_only": true,
    "excludes_letter_a": true,
    "positive_ending": true
  }
}
```

The response omits the prompt by design.

## Verified deployment

An anonymous request returned `401`. An authenticated request returned `200` with:

```text
once there lived one robot in the river. the robot loved one key. one evening the key fell into the tree. the robot felt low but kept hope. the robot took one step. one friend met the robot. the friend used one hook to lift the key. the robot felt joy. both felt good. they went home together.
```

The temporary verification token was revoked. Create a dedicated token before connecting a trusted server.
