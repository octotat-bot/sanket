# Getting the same sign from Python to the browser

The easiest version of Sanket to test starts with a trimmed clip and ends with a predicted word. The version a person actually uses starts before their hands enter the frame. Between those two tasks sit a camera, a decoder, two implementations of a landmark tracker, two implementations of preprocessing and a decision about when the sign ended. A correct ONNX export covers only the last part. The most revealing debugging question was whether the Python training code and the browser would even agree about what happened in a single frame.

## Start with the pixels

INCLUDE contains landscape videos recorded under controlled conditions. A webcam can deliver a different aspect ratio, resolution or frame rate from what the application requested. Even a file with known dimensions can arrive differently through a browser decoder. In one Chrome run on macOS, a 1080-row recording arrived with 1088 rows. The extra rows were padding. MediaPipe expresses a landmark as a fraction of the image it processed. A change in either dimension therefore changes the interpretation of that fraction.

Sanket now carries the processed width and height with every sequence. Before measuring a shoulder distance or hand movement, the feature code puts horizontal and vertical displacements into compatible units. It can then use the shoulder midpoint as an origin and shoulder width as a scale. A synthetic test places the same body in frames with different dimensions, including a padded frame. It checks that the resulting features agree. Changing the dimension passed into that test exposes the error without a camera or a trained model. [Normalisation tests](../ml/tests/test_normalize.py)

## Compare one decision at a time

A cold GPU and a high-resolution input made early extractor timings difficult to interpret. We separated startup from sustained frame processing and compared the tracker on the same replayed images. At native resolution the runtimes agreed closely. Processing fewer rows offered a way to reduce work, but it introduced another variable. Resizing can blur small hands just enough to change whether the detector reports them at all.

The offline pipeline uses OpenCV area resampling. We compared browser resize methods against those pixels and then compared the tracker outputs. The browser uses a high-quality ImageBitmap resize, preserves aspect ratio and applies a shared even-width rounding rule. Both sides cap input height at 480 rows. On the test fixture, the two sides agreed on hand presence about 96.4% of the time at that resolution. The median hand-coordinate distance was below 0.001 in normalised image units. The checked-in report also records a small signed offset. One clip is too little evidence for a correction to apply across the vocabulary. [Resolution decision and residuals](decisions/007-offline-extraction-resolution.md)

## Make missing data explicit

A hand can leave the frame during a valid sign. If the right hand disappears, a stream of zeroes looks like a jump to the corner of the image unless the model knows those values are missing. The stored representation therefore records a presence flag for each hand. Feature generation fills short, bounded internal gaps in time and keeps longer gaps masked. The gap rule uses milliseconds because three frames at a low webcam frame rate cover a different amount of movement from three frames in the dataset.

Body-relative coordinates describe where a hand moved. Wrist-centred coordinates describe how the fingers were arranged. The model receives both. We chose the fixed sequence length from the training distribution, then resampled using timestamps. Python and TypeScript share golden fixtures covering missing observations and aspect ratios. A failed feature test can be investigated with a few small arrays, before involving MediaPipe, ONNX or the UI. [Feature decision](decisions/008-features-v1.md)

## Test the boundary the user experiences

The classifier expects one movement. On the Live page a motion-based spotter accumulates a little pre-roll, starts a segment when a raised hand moves, and ends it after lowering or stillness. A debugging panel shows which condition fired. This matters when someone reports that a sign failed. If there is no completed segment, changing the classifier's confidence threshold cannot recover it. If the segment exists but several words have similar scores, the UI can ask for another attempt.

A held-out Bird video exercises that path through Chromium's virtual camera. The page warms both models, detects movement, closes a segment and recognises the word using the shipped files. That test caught a deployment-relevant difference between graphics environments. A browser can expose WebGL while implementing its operations in software. On the development machine headless Chromium reported SwiftShader, while foreground Chrome used the Apple GPU. The app now tries the CPU tracker first when the renderer explicitly identifies itself as software. The replay uses the same model and recognition thresholds in both environments. [Runtime decision](decisions/009-live-spotting-rejection-runtime.md)

## Keep each result attached to its question

The official test score answers how often the classifier selects the right word on supplied clips. The worker benchmark answers how long one classification takes after warm-up. The live benchmark counts frames while the whole pipeline runs and requires completed predictions. Its report names the device and camera source. Practice scores are similarly limited: they describe the model's preference among the words it knows.

The remaining question is the one a person at their webcam cares about most. To measure it, the local recorder collects keypoints with consent, and the evaluation uses the unmodified recordings and frozen model. That measurement will give the project a more informative failure analysis than another decimal place on the official split. [Generated results](../reports/latest.md) · [Real-world protocol](../reports/real_world.md)
