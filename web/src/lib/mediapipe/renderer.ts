// Renderer information may be hidden by browser privacy settings. Keep GPU-first selection
// for unknown devices. Only bypass GPU-first when WebGL explicitly names a software driver.
export function softwareRenderer(renderer: string | null): boolean {
  return /swiftshader|llvmpipe|softpipe|software rasterizer/i.test(renderer ?? "");
}

export function webglRenderer(): string | null {
  let gl: WebGL2RenderingContext | null = null;
  try {
    gl = document.createElement("canvas").getContext("webgl2");
    const info = gl?.getExtension("WEBGL_debug_renderer_info");
    return gl && info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : null;
  } catch {
    return null;
  } finally {
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
  }
}
