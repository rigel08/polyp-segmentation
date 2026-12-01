# Decisions

| Choice | Decision | Why |
|---|---|---|
| Headline finding | The cross-dataset drop, shown first | It is the most informative result, and weaker than the home score. |
| Name | PolypShift | "Shift" is the problem studied: a change of data source. |
| Primary outside set | ETIS-Larib | Different source and resolution; shares no images with the others. |
| CVC-300 | Reported, not counted as extra evidence | All 60 images are pixel-identical to ColonDB images. |
| Outside data source | PraNet test folder | The official pages offered no download without extra steps; it holds only 62 ClinicDB images. |
| Shipped model | ResNet34 U-Net + flips | Highest validation Dice, by a very small margin over no flips. Test data chose nothing. |
| Exploratory fixes | Not shipped | Neither showed a clear gain, and both followed a look at the outside scores. |
| Training length | 30 epochs | Keeps runs near 30 minutes on an 8 GB M2; the strong-augmentation run took 44. |
| Input size | 256 × 256 | Fits the machine; probably costs detail on small polyps (not tested). |
| Demo | Gradio, local, plus a CPU folder for Hugging Face | One command locally; nothing is uploaded by the project. |
| Screenshot and examples | Openly licensed photos only | Dataset images are for research use. |
| Weights in git | Not stored | Large files, trained on research-only data. A fresh clone must train first. |
| Dataset images in figures and notebook | Kept, flagged | Kvasir-SEG allows research and education use with citation; check its terms if the repository is public. |
