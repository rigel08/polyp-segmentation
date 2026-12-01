# Putting this demo on Hugging Face Spaces (you do this yourself)

1. Make sure this folder is complete: `python -m src.build_space` from the project folder
   creates `model.onnx` (about 98 MB) and `model_config.json`.
2. Run it locally first, from this folder: `python app.py`.
3. Check the licences, including whether the Kvasir-SEG terms allow you to publish trained weights.
   The model learned from Kvasir-SEG, which is for research and education only.
   Keep the demo non-commercial and keep the citation.
4. On huggingface.co, create a new Space with the Gradio SDK (this needs your own account).
5. Upload everything in this folder. `.gitattributes` sends `*.onnx` through Git LFS. This file
   (`DEPLOY.md`) is optional.
6. Wait for the build, open the Space and try all three examples.

Not tested here: the build on Hugging Face's own servers. The app has been run only locally. If the
build fails, read the Space's build log; the usual cause is a version in `requirements.txt` or
`sdk_version` that their image does not offer.
