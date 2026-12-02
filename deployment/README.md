# GitHub-connected static deployment

Import this GitHub repository into Vercel and set the root directory to `deployment`. Use the checked-in build and output settings. Set `MODEL_ASSET_BASE_URL` to the HTTPS directory containing the browser ONNX assets from the trained checkpoint. Each asset name and SHA-256 is pinned in `assets.json`. The build copies and verifies those assets before publishing the frontend. Share the browser inference assets only with the team's approval.

The frontend runs DistilBERT in the browser and displays the winning stance and its model score. The grading CSV workflow remains in [evaluation](../evaluation/README.md).
