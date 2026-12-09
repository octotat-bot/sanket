# Sanket INCLUDE-50 model card

## Intended use

Recognise one of the INCLUDE-50 Indian Sign Language words, performed by one person facing a camera. Live displays a word after detecting the end of a movement. Practice uses the same classifier and acceptance rule. Results are unsuitable for interpreting conversations or making decisions about a person's fluency. [Interactive model card](https://sanket-isl-psi.vercel.app/model-card)

## Data and training

The official INCLUDE-50 split contains 192 test clips. The project split the remaining videos into 689 training clips and 77 validation clips. Training sequence lengths informed the input window. Validation determined the checkpoint and model choice. The Transformer and bidirectional GRU reached the same validation accuracy. The Transformer's lower validation loss broke the tie under a rule fixed before test evaluation. The training configuration, seed, hardware and source revision are saved with each run. [Data report](../reports/data.md) · [Training configuration](../ml/configs/transformer_include50.yaml) · [Run metadata](../reports/runs/transformer_include50/)

## Inputs and outputs

The classifier takes 84 timestamp-resampled frames of 193 features, including shoulder-relative pose and hands, wrist-relative hand shape and presence flags. It returns one logit per vocabulary entry. The browser applies softmax with temperature 1, requires a leading probability of 0.45 and a margin of 0.15, then displays the accepted word or “Not sure”. The validation data had no errors and the temperature fit reached the search boundary, so the exported scores are uncalibrated. Model input dimensions and label order travel with both ONNX files. [Shared spec](../spec/keypoints.json) · [Export metadata](../web/public/models/include50.labels.json)

## Evaluation and limitations

The shipped Transformer recognised 188 of 192 official test clips. Its fp32 and dynamic-int8 versions agreed on every test prediction. The real-webcam evaluation uses consented, fixed-duration recordings with a frozen model and thresholds. The current collection status and any pooled metrics are in the separate report. The official split has no verified signer identities. Session-independent and inferred signer-independent accuracy remain unmeasured. [Generated measurements and intervals](../reports/latest.md) · [Real-webcam evaluation](../reports/real_world.md)

Truncated signs, motion blur, hand occlusion, unexpected camera angles and two signs performed together can change the input to the classifier. The pipeline also depends on the spotter detecting a complete movement. Live replay of a held-out word exercises those components together. Accuracy across new people requires separate testing.

## Privacy and credit

The deployed app performs tracking and classification on the user's device. The practice streak is stored locally. Public references are 2D renderings of training-split landmarks derived from INCLUDE by Sridhar, Ganesan, Kumar and Khapra (AI4Bharat / IIT Madras), licensed CC BY 4.0. Raw participant and dataset videos are absent from the public app. [Dataset record](https://zenodo.org/records/4010759)
