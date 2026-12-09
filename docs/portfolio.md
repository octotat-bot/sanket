# Sanket

## Resume

- Built a browser-based recognizer for 50 isolated Indian Sign Language words using MediaPipe Holistic and a PyTorch Transformer. Achieved 97.9% top-1 accuracy on 192 official INCLUDE-50 test clips.
- Exported a 0.80 MB int8 ONNX classifier that matched the fp32 model on all 192 test predictions. Measured 3.74 ms p95 classifier latency with WebAssembly in Chrome on an Apple M3 Pro.

## Portfolio description

Sanket recognizes a word after the signer finishes it. The browser tracks the hands and upper body, detects the start and end of a sign, and runs the classifier locally. The preview is mirrored for the signer. The model sees the original camera orientation, matching the training videos.

I compared a bidirectional GRU and a Transformer using the same data and preprocessing. Both classified all 77 validation clips correctly. The Transformer had lower validation loss, so I chose it before evaluating the test split. I checked the browser preprocessing against Python fixtures and replayed the official test keypoints through the exact ONNX files served by the app.

The live pipeline processed 22.8 frames per second on a MacBook Pro with an Apple M3 Pro in Chrome while replaying a held-out Bird clip through a virtual camera. Accuracy on people signing at their own webcams remains unmeasured.

[Generated results](../reports/latest.md) · [Model and runtime decisions](decisions/009-live-spotting-rejection-runtime.md) · [Throughput measurement](decisions/010-live-throughput.md)

## Demo and interview preparation

[Live app](https://sanket-isl-psi.vercel.app) · [Captioned walkthrough](media/walkthrough.mp4) · [Engineering write-up](writeup.md)

Be ready to trace one Bird prediction from camera frame to displayed word. Explain what would break if the browser mirrored the model input, why equal validation accuracy still allowed a model choice, and why a perfect fp32–int8 agreement score tells you little about a new signer. Use the real-webcam report when describing participant results.
