#version 330 core
uniform sampler2D noiseTex;
uniform sampler2D depthTex;
in vec2 uv;
flat in vec4 info;
flat in float eyeDepth;
out float optical;
void main() {
    float gap = texelFetch(depthTex, ivec2(gl_FragCoord.xy), 0).r - eyeDepth;
    if (gap <= 0. || dot(uv, uv) >= 1.) discard;
    vec2 coord = uv * .43 + info.zw;
    float n = texture(noiseTex, coord).r;
    float fine = texture(noiseTex, coord * 2.3 + .37).r;
    vec2 warped = uv + .38 * (vec2(n, fine) - .5);
    float envelope = exp(-3.4 * dot(warped, warped)) * (1.-smoothstep(.54, 1., dot(uv, uv)));
    float softness = smoothstep(0., .0035, gap);
    optical = info.x * envelope * softness * max(.05, 2.5*n + .95*fine - .72);
}
