# ADR 011. Reference animations and practice feedback

## Context

Learners need to see the timing and handedness of a sign while the source footage stays out of the public app.

## Options

Serve video, animate arbitrary poses, or replay real training landmarks with their original relative timestamps.

## Decision

Ship one two-dimensional skeleton per word. Among training examples only, select the highest hand-presence rate, then the length closest to the class median, then path order. Preserve the source path for attribution. Fit the whole sequence to a square once so hand travel remains visible. Mirror the reference by default, mark each hand by colour and provide a pause control. Respect reduced-motion preferences.

Practice uses the Live classifier and its existing acceptance rule. A streak counts consecutive accepted matches. The browser stores only the count. A learner can compare their movement against the reference after a missed attempt.

## Tradeoff

One sample represents one performance of a sign. The confidence score measures the classifier's preference within its vocabulary. It cannot assess grammatical correctness or replace feedback from a fluent ISL signer.
