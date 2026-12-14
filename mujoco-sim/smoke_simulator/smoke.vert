#version 330 core
// One instanced camera-facing quad per parcel. center.xy and radius in pixels.
layout(location = 0) in vec4 center;
layout(location = 1) in vec4 appearance;
uniform vec2 viewport;
out vec2 uv;
flat out vec4 info;
flat out float eyeDepth;
void main() {
    uv = vec2((gl_VertexID & 1) * 2 - 1, (gl_VertexID >> 1) * 2 - 1);
    float a = appearance.y;
    vec2 stretched = uv * vec2(1.18, .86);
    vec2 corner = mat2(cos(a), sin(a), -sin(a), cos(a)) * stretched;
    gl_Position = vec4(2. * (center.xy + center.w * corner) / viewport - 1., 0., 1.);
    eyeDepth = center.z;
    info = appearance;
}
