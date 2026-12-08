# Real-webcam evaluation

Real-webcam accuracy is unmeasured pending consented sessions.

The primary result pools original, fixed-duration clips and uses the shipped fp32 model with frozen thresholds. It measures word classification on prompted webcam clips. Live spotting adds a separate source of errors. Recordings stay private and are used solely for evaluation. Repeated saves of the same clip count once. No fine-tuning is performed.

Reproduce locally with `make real-world-report` after saving session JSON files in `data/realworld/inbox/`. Only aggregate results may be published.
