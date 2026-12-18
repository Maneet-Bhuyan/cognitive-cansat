---
title: Cognitive CanSat Mission Control
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: CanSat telemetry ground station with live ML analytics
---

# Cognitive CanSat on Hugging Face Spaces

This file is the Space's `README.md` (the YAML block above configures the Space).
The app runs from the repository's root `Dockerfile` on port 7860.

## Deploy

```bash
# 1. Create a Docker Space at https://huggingface.co/new-space (SDK: Docker)
# 2. Push the repo, using this file as the Space README:
git clone https://github.com/Maneet-Bhuyan/cognitive-cansat && cd cognitive-cansat
cp deploy/huggingface/README.md ./README.md        # Space copy only - do not commit to GitHub
git remote add space https://huggingface.co/spaces/<user>/cognitive-cansat
git push space main
```

Heavy model weights are optional. To bake them in, set the build arg
`FETCH_ASSETS=1` (Space settings -> Variables and secrets) after uploading the
`assets-v1` GitHub Release; without them the backend uses its physics/rule-based
fallbacks.

Local container test:

```bash
docker build -t cognitive-cansat .
docker run -p 7860:7860 cognitive-cansat      # http://localhost:7860
```
