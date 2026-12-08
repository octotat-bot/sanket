import { expect, test } from "vitest";
import { softwareRenderer } from "../../src/lib/mediapipe/renderer";

test.each([
  ["ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (LLVM 10.0.0)), SwiftShader driver)", true],
  ["llvmpipe (LLVM 18.1.3, 256 bits)", true],
  ["ANGLE (Apple, ANGLE Metal Renderer: Apple M3 Pro, Unspecified Version)", false],
  ["ANGLE (Intel, Mesa Intel UHD Graphics)", false],
  [null, false],
] as const)("software renderer detection for %s", (renderer, expected) => {
  expect(softwareRenderer(renderer)).toBe(expected);
});
